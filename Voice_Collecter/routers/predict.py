"""
음주 여부 판별 API 라우터.

POST /api/predict:
  - 오디오 파일 + speaker_id를 받아 음주 여부 판별 결과를 JSON으로 반환
  - 해당 화자의 정상(sober) 녹음을 DB에서 조회하여 기준점(Anchor) 생성
"""

import os
import tempfile
import logging

from fastapi import APIRouter, File, UploadFile, Form, Depends, Request
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from Voice_Collecter.database import get_db
from Voice_Collecter.models import ServiceVoice
from Voice_Collecter.services.cache import anchor_cache

logger = logging.getLogger("uvicorn")

router = APIRouter()

# 프로젝트 루트 경로
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, "..", ".."))


@router.post("/api/predict")
async def predict(
    request: Request,
    audio: UploadFile = File(...),
    speaker_id: str = Form(...),
    sentence_id: str = Form(...),
    db: Session = Depends(get_db),
):
    """
    음주 여부 판별 API.

    1. speaker_id로 DB에서 정상(sober) 녹음 파일 경로 조회
    2. 정상 음성들의 Fusion 임베딩 기준점 생성
    3. 업로드된 테스트 음성과 기준점의 코사인 유사도 퓨전 비교
    4. 판별 결과 JSON 반환
    """
    # 0. AlcoholDetector 인스턴스 가져오기 (main.py에서 startup 시 생성)
    detector = request.app.state.detector
    if detector is None:
        return JSONResponse(
            content={"error": "모델이 아직 로드되지 않았습니다. 서버를 재시작해주세요."},
            status_code=503,
        )

    # 1. 해당 화자의 서비스용 기준(sober) 녹음 파일 조회 (ServiceVoice 테이블)
    sober_records = (
        db.query(ServiceVoice)
        .filter(ServiceVoice.speaker_id == speaker_id)
        .all()
    )

    if not sober_records:
        return JSONResponse(
            content={
                "error": f"화자 '{speaker_id}'의 기준 음성이 등록되어 있지 않습니다. "
                "먼저 '정상 음성 등록'을 완료해주세요."
            },
            status_code=400,
        )

    # DB의 file_path는 상대경로 (예: "data/raw/user1/user1_sober_s0_1.wav")
    sober_audio_paths = []
    for record in sober_records:
        abs_path = os.path.join(PROJECT_ROOT, record.file_path)
        if os.path.exists(abs_path):
            sober_audio_paths.append(abs_path)
        else:
            logger.warning(f"⚠️ Sober 파일 없음: {abs_path}")

    if not sober_audio_paths:
        return JSONResponse(
            content={
                "error": "등록된 정상 음성 파일들을 디스크에서 찾을 수 없습니다. "
                "파일이 삭제되었을 수 있습니다."
            },
            status_code=404,
        )

    # 2. 업로드된 테스트 오디오를 임시 파일로 저장
    try:
        contents = await audio.read()

        # 임시 파일에 저장 (시스템 temp 폴더 사용 — 연구 데이터 폴더와 분리)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        logger.info(
            f"🎤 판별 요청: speaker_id={speaker_id}, sentence_id={sentence_id}, "
            f"sober 파일 {len(sober_audio_paths)}개, "
            f"테스트 파일 크기 {len(contents)} bytes"
        )

        # 3. 기준점(Sober Anchors Dict) 계산 — 캐시 히트 시 재계산 생략
        if speaker_id not in anchor_cache:
            logger.info(f"💾 Anchor 캐시 미스 — {speaker_id} 앵커 계산 중...")
            anchor_cache[speaker_id] = detector.compute_sober_anchors(sober_audio_paths)
        else:
            logger.info(f"⚡ Anchor 캐시 히트 — {speaker_id}")
        sober_anchors_dict = anchor_cache[speaker_id]

        # 4. 판별 수행 (Fusion 반영)
        result = detector.predict(tmp_path, sober_anchors_dict, sentence_id)

        return JSONResponse(content=result, status_code=200)

    except ValueError as e:
        return JSONResponse(content={"error": str(e)}, status_code=400)

    except Exception as e:
        logger.error(f"❌ 판별 중 오류 발생: {e}", exc_info=True)
        return JSONResponse(
            content={"error": f"판별 처리 중 오류가 발생했습니다: {str(e)}"},
            status_code=500,
        )

    finally:
        # 임시 파일 정리
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.delete("/api/anchor-cache/{speaker_id}")
async def invalidate_anchor_cache(speaker_id: str):
    """
    특정 화자의 Sober Anchor 캐시를 무효화합니다.
    기준 음성을 새로 등록한 후 호출하면 다음 요청부터 앵커가 재계산됩니다.
    """
    if speaker_id in anchor_cache:
        del anchor_cache[speaker_id]
        logger.info(f"🗑️ {speaker_id} 앵커 캐시 삭제")
        return JSONResponse(content={"message": f"{speaker_id} 캐시가 초기화되었습니다."})
    return JSONResponse(content={"message": "캐시에 해당 화자가 없습니다."}, status_code=404)
