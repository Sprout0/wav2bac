"""
음주 여부 판별 추론 엔진.

서버 시작 시 모델을 1회 로드하고, 요청마다 추론을 수행합니다.

추론 방식 (Contrastive Learning 기반):
  1. 화자의 정상(sober) 음성들 → 평균 임베딩 = "기준점(Sober Anchor)"
  2. 테스트 음성 → 임베딩 추출
  3. 코사인 유사도(Cosine Similarity) 비교
  4. 유사도가 임계값 이하 → "음주 상태"로 판별
"""

import os
import logging
import numpy as np
import torch
from sklearn.metrics.pairwise import cosine_similarity

from Voice_Collecter.services.model_def import WavLMContrastive
from Voice_Collecter.services.preprocess import preprocess_audio

logger = logging.getLogger("uvicorn")

# 기본 임계값 (학습 노트북 평가의 F-Score 기반 최적 임계값 반영)
# 유사도가 이 값보다 낮으면 "음주 상태"로 판별합니다.
DEFAULT_THRESHOLD = 0.9676


class AlcoholDetector:
    """
    WavLM Contrastive 모델 기반 음주 여부 판별기.

    사용법:
        detector = AlcoholDetector("weights/model.pth")
        anchor = detector.compute_sober_anchor(["sober1.wav", "sober2.wav"])
        result = detector.predict("test.wav", anchor)
    """

    def __init__(self, weight_path: str, threshold: float = DEFAULT_THRESHOLD):
        """
        모델을 로드하고 추론 준비를 합니다.

        Args:
            weight_path: .pth 가중치 파일 경로
            threshold: 유사도 임계값 (기본 0.9793, LOSO 검증 기반)
        """
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"🧠 AlcoholDetector 초기화 중... (device: {self.device})")
        logger.info(f"📦 모델 가중치 로드: {weight_path}")

        # 모델 초기화 및 가중치 로드
        self.model = WavLMContrastive()
        state_dict = torch.load(weight_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()  # 추론 모드 (매우 중요!)

        logger.info("✅ AlcoholDetector 초기화 완료!")

    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """
        오디오 파일 하나에서 평균 임베딩(128-dim)을 추출합니다.

        여러 청크의 임베딩을 평균내어 하나의 대표 임베딩을 만듭니다.
        이는 학습 시 Standalone Evaluation에서 사용한 방식과 동일합니다.

        Args:
            audio_path: 오디오 파일 경로 (.wav)

        Returns:
            128차원 numpy 임베딩 벡터
        """
        # 1. 전처리: 오디오 → 청크 텐서 리스트
        chunks = preprocess_audio(audio_path)

        if not chunks:
            logger.warning(f"⚠️ 전처리 후 유효한 청크가 없습니다: {audio_path}")
            return np.zeros(128)

        # 2. 각 청크를 모델에 통과 → 128-dim 임베딩
        embeddings = []
        with torch.no_grad():
            for chunk in chunks:
                # (80000,) → (1, 80000) 배치 차원 추가
                input_tensor = chunk.unsqueeze(0).to(self.device)
                emb = self.model(input_tensor)  # (1, 128)
                embeddings.append(emb.cpu().numpy().squeeze())

        # 3. 모든 청크 임베딩의 평균 반환
        mean_embedding = np.mean(embeddings, axis=0)
        return mean_embedding

    def compute_sober_anchors(self, sober_audio_paths: list) -> dict:
        """
        정상(sober) 상태 음성들의 임베딩을 추출하고, 문장별 앵커 및 전체 평균 앵커를 딕셔너리로 반환합니다.

        Args:
            sober_audio_paths: 정상 상태 음성 파일 경로 리스트

        Returns:
            dict: { "global": 전체 평균 임베딩, "ref1": ref1 임베딩, "ref2": ref2 임베딩, ... }
        """
        import re
        if not sober_audio_paths:
            raise ValueError("정상(sober) 음성 파일이 없습니다. 먼저 정상 음성을 등록해주세요.")

        embeddings = []
        sentence_map = {}
        
        for path in sober_audio_paths:
            if os.path.exists(path):
                emb = self.extract_embedding(path)
                embeddings.append(emb)
                
                # 파일명에서 sentence_id 추출 (예: moon_sober_s2_1.wav -> s2)
                match = re.search(r'_sober_(s[2-4])_', path)
                if match:
                    sid = match.group(1)
                    sentence_map[sid] = emb.reshape(1, -1)
            else:
                logger.warning(f"⚠️ 파일을 찾을 수 없습니다: {path}")

        if not embeddings:
            raise ValueError("유효한 정상(sober) 음성 파일이 없습니다.")

        # 모든 sober 임베딩의 평균 = 글로벌 기준점
        anchor = np.mean(embeddings, axis=0).reshape(1, -1)
        sentence_map["global"] = anchor
        return sentence_map


    def predict(self, test_audio_path: str, sober_anchors_dict: dict, sentence_id: str) -> dict:
        """
        테스트 음성과 기준점(Sober Anchor)의 코사인 유사도를 Fusion 방식으로 비교하여 음주 여부를 판별합니다.

        Args:
            test_audio_path: 테스트 오디오 파일 경로
            sober_anchors_dict: compute_sober_anchors()로 생성한 기준점 딕셔너리
            sentence_id: 현재 테스트 중인 문장 ID (예: s2)

        Returns:
            dict: 결과 JSON 형태의 판별 딕셔너리
        """
        # 1. 테스트 음성 임베딩 추출
        test_embedding = self.extract_embedding(test_audio_path).reshape(1, -1)

        global_anchor = sober_anchors_dict.get("global")
        if global_anchor is None:
            raise ValueError("Global Anchor가 존재하지 않습니다.")

        # 2. 평균 앵커와의 유사도 계산 (W1)
        sim_avg = float(cosine_similarity(test_embedding, global_anchor).flatten()[0])

        # 3. 동일 문장 앵커와의 유사도 계산 (W2)
        if sentence_id in sober_anchors_dict:
            sim_same = float(cosine_similarity(test_embedding, sober_anchors_dict[sentence_id]).flatten()[0])
        else:
            logger.warning(f"⚠️ 동일 문장 앵커({sentence_id})를 찾을 수 없어 평균 앵커 유사도로 대체합니다.")
            sim_same = sim_avg

        # 4. Fusion 가중치 적용
        fused_sim = (0.3 * sim_avg) + (0.7 * sim_same)

        # 5. 임계값 기준 판별
        applied_threshold = self.threshold
        is_intoxicated = fused_sim < applied_threshold

        result = {
            "prediction": "intoxicated" if is_intoxicated else "sober",
            "prediction_kr": "음주" if is_intoxicated else "정상",
            "similarity": round(fused_sim, 4),
            "sim_avg_raw": round(sim_avg, 4),
            "sim_same_raw": round(sim_same, 4),
            "threshold": applied_threshold,
            "is_intoxicated": is_intoxicated,
            "is_personalized": False
        }

        logger.info(
            f"🔍 판별 결과: {result['prediction_kr']} "
            f"[Fusion: {fused_sim:.4f} (Avg: {sim_avg:.4f}, Same: {sim_same:.4f})] "
            f"적용 임계값: {applied_threshold:.4f}"
        )

        return result
