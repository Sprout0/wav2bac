"""
추론(Inference) 전용 오디오 전처리 모듈.

Phase 1/2 학습 노트북에서 사용한 전처리 파이프라인을 그대로 재현합니다.
- 16kHz 리샘플링, 모노 변환
- VAD (Voice Activity Detection) 무음 제거
- Z-score 정규화
- 5초(80000 samples) 단위 청킹
"""

import torch
import librosa
import numpy as np

# ==========================================
# 상수 (학습 시 사용한 값과 동일하게 유지)
# ==========================================
SAMPLE_RATE = 16000       # 학습 시 사용한 샘플레이트
CHUNK_DURATION = 5        # 청크 길이 (초)
HOP_DURATION = 4          # 청크 hop (초)
CHUNK_LEN = SAMPLE_RATE * CHUNK_DURATION  # 80000 samples
HOP_LEN = SAMPLE_RATE * HOP_DURATION     # 64000 samples
VAD_TOP_DB = 35           # 무음 제거 기준 (학습 시 동일)


def load_audio(file_path: str) -> tuple:
    """
    오디오 파일을 로드하여 16kHz 모노 웨이브폼으로 반환합니다.
    librosa가 리샘플링과 모노 변환을 자동으로 처리합니다.

    Args:
        file_path: 오디오 파일 경로 (.wav)

    Returns:
        (waveform, sample_rate): 1D numpy 배열과 샘플레이트
    """
    # librosa.load: sr=16000으로 자동 리샘플링, mono=True로 자동 모노 변환
    audio, sr = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
    return audio, sr


def apply_vad(audio: np.ndarray, sr: int) -> np.ndarray:
    """
    Voice Activity Detection(VAD)을 적용하여 무음 구간을 제거합니다.
    학습 전처리(local_preprocess.py)에서 사용한 librosa.effects.trim과 동일합니다.

    Args:
        audio: 1D numpy 오디오 배열
        sr: 샘플레이트

    Returns:
        무음이 제거된 오디오 배열
    """
    trimmed, _ = librosa.effects.trim(audio, top_db=VAD_TOP_DB)
    return trimmed


def create_chunks(audio: np.ndarray) -> list:
    """
    오디오를 5초 단위 청크로 나눕니다.
    학습 시 BASDataset의 청킹 로직과 동일합니다.
    - 5초보다 짧으면 → zero-padding하여 1개 청크
    - 5초 이상이면 → 4초 hop으로 슬라이딩 윈도우

    Args:
        audio: 1D numpy 오디오 배열 (16kHz)

    Returns:
        청크 리스트 (각각 80000 samples의 numpy 배열)
    """
    total_samples = len(audio)
    chunks = []

    if total_samples <= CHUNK_LEN:
        # 짧은 오디오: zero-padding
        padded = np.zeros(CHUNK_LEN, dtype=np.float32)
        padded[:total_samples] = audio
        chunks.append(padded)
    else:
        # 긴 오디오: 4초 hop으로 5초 청크 생성
        for start in range(0, total_samples - CHUNK_LEN + 1, HOP_LEN):
            chunk = audio[start:start + CHUNK_LEN]
            chunks.append(chunk)

        # 마지막 남은 부분도 포함 (padding 처리)
        # 마지막으로 생성된 청크의 실제 끝 위치 = 마지막 start + CHUNK_LEN
        last_chunk_end = (len(chunks) - 1) * HOP_LEN + CHUNK_LEN if chunks else 0
        if last_chunk_end < total_samples and total_samples - last_chunk_end > SAMPLE_RATE:
            # 1초 이상 남은 부분이 있으면 패딩하여 추가
            remaining = audio[last_chunk_end:]
            padded = np.zeros(CHUNK_LEN, dtype=np.float32)
            padded[:len(remaining)] = remaining
            chunks.append(padded)

    return chunks


def normalize_chunk(chunk: np.ndarray) -> torch.Tensor:
    """
    Z-score 정규화를 적용합니다.
    학습 시 Dataset.__getitem__()에서 사용한 정규화와 동일합니다.

    Args:
        chunk: 80000 samples의 numpy 배열

    Returns:
        정규화된 PyTorch 텐서
    """
    tensor = torch.from_numpy(chunk).float()
    tensor = (tensor - tensor.mean()) / (tensor.std() + 1e-7)
    return tensor


def preprocess_audio(file_path: str) -> list:
    """
    오디오 파일 하나를 전처리하여 모델 입력용 텐서 리스트로 반환합니다.

    전체 파이프라인:
    1. 오디오 로드 (16kHz, 모노)
    2. VAD (무음 제거)
    3. 5초 청킹 (4초 hop)
    4. Z-score 정규화

    Args:
        file_path: 오디오 파일 경로 (.wav)

    Returns:
        List[torch.Tensor]: 각 텐서는 shape (80000,)의 정규화된 청크
    """
    # 1. 로드
    audio, sr = load_audio(file_path)

    # 2. VAD
    audio = apply_vad(audio, sr)

    # 3. 청킹
    chunks = create_chunks(audio)

    # 4. 정규화
    tensors = [normalize_chunk(chunk) for chunk in chunks]

    return tensors
