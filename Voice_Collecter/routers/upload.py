from fastapi import APIRouter, File, UploadFile, Form, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
import os
import shutil
import re
from Voice_Collecter.database import get_db
from Voice_Collecter.models import AudioMetadata, ServiceVoice
from Voice_Collecter.services.cache import anchor_cache

router = APIRouter()

# 경로 설정
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))
WAV_DIR = os.path.join(PROJECT_ROOT, 'data', 'raw')          # 연구용 데이터
SERVICE_WAV_DIR = os.path.join(PROJECT_ROOT, 'data', 'service')  # 서비스용 기준 음성

# 검증 상수
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
SPEAKER_ID_PATTERN = re.compile(r'^[a-zA-Z0-9]{1,10}$')

@router.get("/check-id")
def check_id(
    speaker_id: str,
    state: str,
    source: str = "data",
    db: Session = Depends(get_db)
):
    if not SPEAKER_ID_PATTERN.match(speaker_id):
        return JSONResponse(
            content={'error': 'speaker_id는 영문/숫자 조합 1~10자만 가능합니다.'},
            status_code=400
        )

    # 서비스용 테이블에서 조회
    if source == 'service':
        exists = db.query(ServiceVoice).filter(
            ServiceVoice.speaker_id == speaker_id
        ).first() is not None
        if state == 'sober':
            return JSONResponse(content={'exists': exists})
        else:
            return JSONResponse(content={'has_sober': exists})

    # 연구용 테이블에서 조회 (기존 데이터 기여 모드)
    if state == 'sober':
        exists = db.query(AudioMetadata).filter(
            AudioMetadata.speaker_id == speaker_id,
            AudioMetadata.state_label == 0
        ).first() is not None
        return JSONResponse(content={'exists': exists})
    else:
        has_sober = db.query(AudioMetadata).filter(
            AudioMetadata.speaker_id == speaker_id,
            AudioMetadata.state_label == 0
        ).first() is not None
        return JSONResponse(content={'has_sober': has_sober})

@router.post("/upload")
def upload(
    audio: UploadFile = File(...),
    speaker_id: str = Form("unknown"),
    state: str = Form("sober"),
    sentence_id: str = Form("s0"),
    rep_count: int = Form(1),
    gender: str = Form(""),
    age: str = Form("0"),
    db: Session = Depends(get_db)
):
    # 1. speaker_id 검증 (Path Traversal 방어)
    if not SPEAKER_ID_PATTERN.match(speaker_id):
        return JSONResponse(
            content={'error': 'speaker_id는 영문/숫자 조합 1~10자만 가능합니다.'},
            status_code=400
        )

    # 2. 파일 크기 검증
    contents = audio.file.read()
    if len(contents) > MAX_FILE_SIZE:
        return JSONResponse(
            content={'error': f'파일 크기가 10MB를 초과합니다. ({len(contents)} bytes)'},
            status_code=400
        )

    state_label = 0 if state == 'sober' else 1

    speaker_dir = os.path.join(WAV_DIR, speaker_id)
    if not os.path.exists(speaker_dir):
        os.makedirs(speaker_dir, exist_ok=True)

    filename = f"{speaker_id}_{state}_{sentence_id}_{rep_count}.wav"
    file_full_path = os.path.join(speaker_dir, filename)

    try:
        with open(file_full_path, "wb") as buffer:
            buffer.write(contents)
    except Exception as e:
        return JSONResponse(content={'error': f'파일 저장 실패: {str(e)}'}, status_code=500)

    db_file_path = f"data/raw/{speaker_id}/{filename}"

    try:
        # 음주 후(state_label=1)인 경우, 기존 정상(state_label=0) 데이터에서 성별과 나이를 매핑해 옴
        if state_label == 1:
            sober_record = db.query(AudioMetadata).filter(
                AudioMetadata.speaker_id == speaker_id,
                AudioMetadata.state_label == 0
            ).first()
            if sober_record:
                gender = sober_record.gender
                age = str(sober_record.age) if sober_record.age is not None else age

        # 동일한 조건(화자 ID, 상태, 문장 ID, 반복 횟수)의 기존 레코드가 있는지 조회
        existing_audio = db.query(AudioMetadata).filter(
            AudioMetadata.speaker_id == speaker_id,
            AudioMetadata.state_label == state_label,
            AudioMetadata.sentence_id == sentence_id,
            AudioMetadata.rep_count == rep_count
        ).first()

        if existing_audio:
            # 기존 레코드가 있으면 메타데이터 업데이트 (덮어쓰기 효과)
            existing_audio.file_path = db_file_path
            existing_audio.gender = gender
            existing_audio.age = int(age) if age and age.isdigit() else None
        else:
            # 새로운 레코드 추가
            new_audio = AudioMetadata(
                file_path=db_file_path,
                speaker_id=speaker_id,
                state_label=state_label,
                sentence_id=sentence_id,
                rep_count=rep_count,
                gender=gender,
                age=int(age) if age and age.isdigit() else None
            )
            db.add(new_audio)
            
        # 정상(state_label=0) 데이터를 등록할 때, 혹시라도 음주 후 데이터가 먼저 등록되어 있었다면 성별과 나이를 자동으로 동기화 (업데이트)
        if state_label == 0:
            db.query(AudioMetadata).filter(
                AudioMetadata.speaker_id == speaker_id,
                AudioMetadata.state_label == 1
            ).update({
                "gender": gender,
                "age": int(age) if age and age.isdigit() else None
            })
            
        db.commit()
    except Exception as e:
        db.rollback()
        return JSONResponse(content={'error': f'DB 저장 실패: {str(e)}'}, status_code=500)

    return JSONResponse(content={'message': '성공'}, status_code=200)


@router.post("/upload/service")
def upload_service(
    request: Request,
    audio: UploadFile = File(...),
    speaker_id: str = Form("unknown"),
    sentence_id: str = Form("ref1"),
    rep_count: int = Form(1),
    db: Session = Depends(get_db)
):
    """서비스용 기준 음성 업로드 (별도 테이블 + 별도 폴더)"""
    # 1. speaker_id 검증
    if not SPEAKER_ID_PATTERN.match(speaker_id):
        return JSONResponse(
            content={'error': 'speaker_id는 영문/숫자 조합 1~10자만 가능합니다.'},
            status_code=400
        )

    # 2. 파일 크기 검증
    contents = audio.file.read()
    if len(contents) > MAX_FILE_SIZE:
        return JSONResponse(
            content={'error': f'파일 크기가 10MB를 초과합니다.'},
            status_code=400
        )

    # 3. 파일 저장 (data/service/{speaker_id}/ 폴더)
    speaker_dir = os.path.join(SERVICE_WAV_DIR, speaker_id)
    os.makedirs(speaker_dir, exist_ok=True)

    filename = f"{speaker_id}_sober_{sentence_id}_{rep_count}.wav"
    file_full_path = os.path.join(speaker_dir, filename)

    try:
        with open(file_full_path, "wb") as buffer:
            buffer.write(contents)
    except Exception as e:
        return JSONResponse(content={'error': f'파일 저장 실패: {str(e)}'}, status_code=500)

    db_file_path = f"data/service/{speaker_id}/{filename}"

    # 4. DB 저장 (ServiceVoice 테이블)
    try:
        existing = db.query(ServiceVoice).filter(
            ServiceVoice.speaker_id == speaker_id,
            ServiceVoice.sentence_id == sentence_id,
            ServiceVoice.rep_count == rep_count
        ).first()

        if existing:
            existing.file_path = db_file_path
        else:
            new_voice = ServiceVoice(
                file_path=db_file_path,
                speaker_id=speaker_id,
                sentence_id=sentence_id,
                rep_count=rep_count
            )
            db.add(new_voice)

        db.commit()

    except Exception as e:
        db.rollback()
        return JSONResponse(content={'error': f'DB 저장 실패: {str(e)}'}, status_code=500)

    # 기준 음성이 갱신됐으므로 해당 화자의 앵커 캐시 무효화
    if speaker_id in anchor_cache:
        del anchor_cache[speaker_id]

    return JSONResponse(content={'message': '성공'}, status_code=200)
