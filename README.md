# WAV2BAC 🎙️

> **WavLM 기반 음성 분석을 통한 실시간 음주 상태 예측 시스템**

5초 분량의 음성 녹음만으로 화자의 음주 상태를 예측하는 비접촉식 웹 서비스입니다.  
스마트폰 또는 PC의 내장 마이크를 활용하며, 별도의 하드웨어 측정기가 필요 없습니다.

---

## 데모

<img src="docs/figures/demo.gif" alt="정상 음성 등록부터 음주 판독 결과까지의 시연 (6배속)" width="270" />

기준 음성 등록 → 5초 녹음 → 판독 결과까지의 실제 화면입니다 (6배속). 원본은 [시연 영상 (1분 34초)](시연_영상.mp4)에서 볼 수 있습니다.

> 서비스(`https://moon8.cloud`)는 상시 운영하지 않고, 필요할 때만 서버를 켜서 공개합니다.

<img width="411" height="814" alt="image" src="https://github.com/user-attachments/assets/2582460f-3736-4162-9454-743e34a1def8" />

| 음주 측정 화면 | 유사도 대시보드 |
|:-:|:-:|
| <img width="300" alt="음주 측정 화면" src="https://github.com/user-attachments/assets/66b6ff1f-81d2-45bf-b522-5bf640d37b7b" /> | <img width="300" alt="유사도 대시보드" src="https://github.com/user-attachments/assets/bef13964-6772-4ed7-ac21-db321ddf1967" /> |

---

## 시스템 개요

```
음성 녹음 (5초)
    │
    ▼
전처리 파이프라인
  · VAD 무음 제거 (top_db=35)
  · 16kHz 모노 변환
  · Z-score 정규화
  · 5초 청킹 (4초 hop)
    │
    ▼
WavLM Base (microsoft/wavlm-base)
  · 13개 레이어 학습가능 가중합
  · Attentive Statistics Pooling (ASP)
  · Projection Head → 128차원 L2 임베딩
    │
    ▼
Fusion 유사도
  0.3 × cos(test, global_mean)   ← 전체 음색 비교
+ 0.7 × cos(test, same_sentence) ← 동일 문장 발음 비교
    │
    ▼
임계값 비교 (τ = 0.9676)
  · 유사도 < 0.9676 → 음주 🔴
  · 유사도 ≥ 0.9676 → 정상 🟢
```

---

## 학습 방법론

### Phase 1 — 이진 분류기
- **데이터**: 독일어 BAS ALC 코퍼스 + AI Hub 한국어 정상 음성 30,000개
- **손실 함수**: Focal Loss (γ=2.0, α=0.5) — 클래스 불균형 대응
- **미세조정**: WavLM 상위 3개 레이어(L9~L11) 동결 해제
- **결과**: 정확도 79%, F1-Score 0.79

### Phase 2 — 대조학습 (Contrastive Learning)
- **데이터**: 6명 한국어 화자 음주 전/후 쌍(Pair) 데이터
- **평가**: LOSO (Leave-One-Speaker-Out) 교차 검증
- **임계값 도출**: LOSO 6개 Fold 최적 임계값 평균 → τ = 0.9676
- **재검증 (누수 제거 후)**: 정확도 0.65, EER 35.3% (95% CI: 20.7~50.1%)

---

## 프로젝트 구조

```
WAV2BAC/
├── Voice_Collecter/            # 서비스 서버
│   ├── main.py                 # FastAPI 앱 (lifespan 컨텍스트)
│   ├── database.py             # SQLAlchemy 엔진
│   ├── models.py               # DB 스키마
│   ├── routers/
│   │   ├── upload.py           # 음성 업로드 API
│   │   └── predict.py          # 음주 판별 API
│   ├── services/
│   │   ├── model_def.py        # WavLMContrastive 아키텍처
│   │   ├── inference.py        # AlcoholDetector 추론 엔진
│   │   ├── preprocess.py       # 오디오 전처리 파이프라인
│   │   └── cache.py            # Sober Anchor 공유 캐시
│   └── templates/
│       └── index.html          # 프론트엔드 UI
├── code/
│   ├── Phase_1_Training/       # Phase 1 학습 노트북
│   └── Phase_2_Training/       # Phase 2 학습 노트북
├── docs/                       # 보고서 및 발표자료
├── .env.example                # 환경변수 템플릿
├── requirements.txt
└── run_server.bat              # 서버 실행 스크립트 (Windows)
```

---

## 설치 및 실행

### 1. 환경 설정

```bash
# Conda 환경 생성
conda create -n wav2bac python=3.10
conda activate wav2bac

# 패키지 설치
pip install -r requirements.txt
```

### 2. 환경변수 설정

```bash
cp .env.example .env
# .env 파일을 열어 DB 정보 입력
```

### 3. 모델 가중치 다운로드

모델 가중치(381MB)는 용량 문제로 별도 제공됩니다.

```bash
# Google Drive에서 다운로드 후 weights/ 디렉토리에 배치
mkdir weights
# wavlm_phase2_contrastive_best_final.pth → weights/
```

> 다운로드 링크: [Google Drive](https://drive.google.com/file/d/1ZtRAKPsFtl2CorsqjR7sxxQcxV4-lsIE/view?usp=sharing)

### 4. 서버 실행

```bash
# Windows
run_server.bat

# Linux / Mac
conda activate wav2bac
uvicorn Voice_Collecter.main:app --host 0.0.0.0 --port 5000 --reload
```

### 5. 서비스 접속

브라우저에서 `http://localhost:5000` 접속

---

## API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/` | 메인 웹 UI |
| `GET` | `/check-id` | 화자 ID 확인 |
| `POST` | `/upload` | 연구용 음성 데이터 업로드 |
| `POST` | `/upload/service` | 서비스용 기준(정상) 음성 등록 |
| `POST` | `/api/predict` | 음주 판별 요청 |

### `/api/predict` 응답 예시

```json
{
  "prediction": "sober",
  "prediction_kr": "정상",
  "similarity": 0.9821,
  "sim_avg_raw": 0.9834,
  "sim_same_raw": 0.9815,
  "threshold": 0.9676,
  "is_intoxicated": false,
  "is_personalized": false
}
```

---

## 성능

| 단계 | 지표 | 값 |
|------|------|----|
| Phase 1 | 정확도 | 79.0% |
| Phase 1 | F1-Score | 0.79 |
| Phase 2 (재검증) | 정확도 | 64.6% |
| Phase 2 (재검증) | EER | 35.3% (95% CI: 20.7~50.1%) |

> ⚠️ 본 시스템은 **비접촉 자가점검 보조 도구**입니다. 공식 음주측정기를 대체하지 않습니다.

---

## 기술 스택

| 분류 | 기술 |
|------|------|
| 백엔드 | FastAPI, Uvicorn, SQLAlchemy |
| 데이터베이스 | MySQL |
| AI 모델 | WavLM (microsoft/wavlm-base), PyTorch |
| 음성 처리 | librosa, torchaudio |
| 프론트엔드 | HTML/CSS/JS, Web Audio API, Chart.js |

---

## 참고문헌

- Chen, S. et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing*. IEEE JSTSP.
- BAS ALC Corpus: Bavarian Archive for Speech Signals
- AI Hub 자유대화(일반남녀) 데이터셋

---

## 라이선스

본 저장소의 코드는 MIT License를 따릅니다.  
학습에 사용된 데이터셋(BAS ALC, AI Hub)은 각 기관의 라이선스를 따르며 본 저장소에 포함되지 않습니다.

---

*개인 프로젝트 · 인공지능학과 정문필*
