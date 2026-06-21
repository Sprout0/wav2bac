import os
import glob
import pandas as pd
import librosa
from tqdm import tqdm

# ==========================================
# ⚙️ 설정 (사용자 경로에 맞게 수정해주세요)
# ==========================================

# 1. 독일어(BAS ALC) 원본 CSV 파일 로컬 경로
BAS_ALC_CSV_PATH = r"C:\Users\Moon\Desktop\DL_Project\data\bas_alc_metadata_0.03.csv"

# 2. 한국어 오디오 폴더 로컬 경로 (최상위 폴더)
KOREAN_AUDIO_DIR = r"C:\Users\Moon\Desktop\DL_Project\data\001.자유대화(일반남여)\01.데이터\1.Training\2.원천데이터_0913_add\2.음성수집도구\2.음성수집도구_5_자유대화(일반남여)_TRAINING"

# 3. (선택) 로컬에 저장된 독일어 오디오 폴더 경로
# 만약 로컬에 독일어 오디오가 없다면 None으로 두세요. (독일어 VAD 생략됨)
GERMAN_AUDIO_DIR = r"C:\Users\Moon\Desktop\DL_Project\data\BAS_ALC"

# 4. 최종 완성될 메타데이터 파일 저장 경로
OUTPUT_CSV_PATH = r"C:\Users\Moon\Desktop\DL_Project\mixed_metadata_0.03_local.csv"

# ==========================================

print("🚀 1. 로컬 환경에서 전처리 스크립트를 시작합니다...")

# 1. 독일어 데이터 로드
if os.path.exists(BAS_ALC_CSV_PATH):
    df_ger = pd.read_csv(BAS_ALC_CSV_PATH)
    if 'speaker_id' in df_ger.columns:
        df_ger = df_ger.drop(columns=['speaker_id'])
else:
    print(f"⚠️ [경고] {BAS_ALC_CSV_PATH} 파일을 찾을 수 없습니다.")
    df_ger = pd.DataFrame()

# 독일어 오디오의 로컬 실제 경로를 매핑하는 로직
if GERMAN_AUDIO_DIR and os.path.exists(GERMAN_AUDIO_DIR):
    all_german_wavs = glob.glob(os.path.join(GERMAN_AUDIO_DIR, "**", "*.wav"), recursive=True)
    ger_path_dict = {os.path.basename(p): p for p in all_german_wavs}
    
    # df_ger의 file_path는 코랩 경로(/content/data/German/...)이므로 파일명만 추출해서 매핑
    def map_local_ger(colab_path):
        fname = os.path.basename(colab_path)
        return ger_path_dict.get(fname, None)
        
    df_ger['local_path'] = df_ger['file_path'].apply(map_local_ger)
else:
    if not df_ger.empty:
        df_ger['local_path'] = None # 로컬 파일이 없으면 VAD 불가

# 2. 한국어 데이터 파싱
print("🚀 2. 한국어 데이터를 파싱합니다...")
all_korean_wavs = []
if os.path.exists(KOREAN_AUDIO_DIR):
    all_korean_wavs = glob.glob(os.path.join(KOREAN_AUDIO_DIR, "**", "*.wav"), recursive=True)

korean_data_list = []
for wav_path in all_korean_wavs:
    basename = os.path.basename(wav_path).replace(".wav", "")
    parts = basename.split("_")
    if len(parts) >= 5:
        gender, age = parts[2], parts[4]
        try: age = float(age)
        except ValueError: age = 0.0
        
        # 콜랩(학습)에서 인식할 전용 경로로 변환해서 저장!
        colab_path = f"/content/data/Korean/{basename}.wav"
        korean_data_list.append({
            'file_path': colab_path, 
            'label': 0, 
            'bak': 0.0, 
            'gender': gender, 
            'age': age,
            'local_path': wav_path # VAD 추출을 위한 윈도우 실제 경로 (저장 전 삭제)
        })

df_kor = pd.DataFrame(korean_data_list)

# 한국어 데이터 조각 부족을 막기 위해 30,000개로 대폭 상향 샘플링
if len(df_kor) > 30000:
    print(f"   - 너무 많은 한국어 파일 감지. 조각(Chunk) 밸런싱을 위해 30000개를 샘플링합니다. (현재: {len(df_kor)}개)")
    df_kor = df_kor.sample(n=30000, random_state=42).reset_index(drop=True)
else:
    print(f"   - 한국어 파일 {len(df_kor)}개를 전부 사용합니다.")

# 3. 데이터 병합
df_mixed = pd.concat([df_ger, df_kor], ignore_index=True)
df_mixed = df_mixed.sample(frac=1.0, random_state=42).reset_index(drop=True)

# 4. VAD 타임스탬프 추출 (CPU 100% 활용)
print("🚀 3. 무음 제거(VAD) 타임스탬프를 추출합니다. (top_db=35)")
start_secs = []
end_secs = []

for idx, row in tqdm(df_mixed.iterrows(), total=len(df_mixed)):
    local_p = row.get('local_path', None)
    
    if pd.isna(local_p) or local_p is None or not os.path.exists(local_p):
        # 로컬 경로에 파일이 없다면 VAD를 수행할 수 없으므로 0.0으로 처리
        start_secs.append(0.0)
        end_secs.append(0.0)
        continue
        
    try:
        y, sr = librosa.load(local_p, sr=None)
        _, index = librosa.effects.trim(y, top_db=35)
        start_secs.append(index[0] / sr)
        end_secs.append(index[1] / sr)
    except Exception as e:
        start_secs.append(0.0)
        end_secs.append(0.0)

df_mixed['start_sec'] = start_secs
df_mixed['end_sec'] = end_secs

# 콜랩에 올릴 CSV이므로 윈도우 로컬 경로 컬럼은 깔끔하게 삭제
if 'local_path' in df_mixed.columns:
    df_mixed = df_mixed.drop(columns=['local_path'])

# 5. 최종 저장
df_mixed.to_csv(OUTPUT_CSV_PATH, index=False)
print(f"✅ 완벽하게 성공했습니다! 결과물 파일: {OUTPUT_CSV_PATH}")
print(f"👉 이 CSV 파일을 구글 드라이브(DL_Project_wav2bac)에 업로드해 주세요.")
