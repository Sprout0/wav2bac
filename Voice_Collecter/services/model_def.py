"""
WavLM Contrastive 모델 아키텍처 정의.

Phase 2 Contrastive Training 노트북의 모델 클래스를 그대로 가져왔습니다.
학습 관련 코드(레이어 동결 등)는 제거하고, 순수 아키텍처만 유지합니다.

아키텍처:
  WavLM (microsoft/wavlm-base) - 13개 레이어 가중합
  → AttentiveStatisticsPooling (768-dim → 1536-dim)
  → Projection Head (1536 → 512 → 128)
  → L2 정규화
  → 128-dim 임베딩 출력
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import WavLMModel


class AttentiveStatisticsPooling(nn.Module):
    """
    Attentive Statistics Pooling.
    시퀀스의 각 프레임에 어텐션 가중치를 적용하여
    가중 평균(mean)과 가중 표준편차(std)를 계산합니다.

    Input:  (batch, seq_len, 768)
    Output: (batch, 1536)  ← mean(768) + std(768) concat
    """

    def __init__(self, in_dim: int = 768):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.Tanh(),
            nn.Linear(128, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.softmax(self.attention(x), dim=1)
        mean = torch.sum(alpha * x, dim=1)
        residuals = x - mean.unsqueeze(1)
        var = torch.sum(alpha * (residuals ** 2), dim=1)
        std = torch.sqrt(var.clamp(min=1e-5))
        return torch.cat([mean, std], dim=1)


class WavLMContrastive(nn.Module):
    """
    WavLM 기반 Contrastive Learning 모델.

    13개 hidden layer의 가중합 → Attentive Pooling → Projection Head
    → 128차원 L2 정규화 임베딩을 출력합니다.

    이 모델은 분류 헤드(Classification Head)가 없습니다.
    추론은 출력 임베딩 간의 코사인 유사도(Cosine Similarity)로 수행합니다.
    """

    def __init__(self):
        super().__init__()
        # WavLM Backbone (microsoft/wavlm-base)
        self.wavlm = WavLMModel.from_pretrained("microsoft/wavlm-base")

        # 13개 레이어(stem + 12 transformer layers)의 가중합을 위한 학습 가능한 파라미터
        self.layer_weights = nn.Parameter(torch.ones(13))

        # Attentive Statistics Pooling
        self.pooling = AttentiveStatisticsPooling(in_dim=768)

        # Projection Head: 1536-dim → 128-dim 임베딩
        self.projection_head = nn.Sequential(
            nn.Linear(1536, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 128),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, 80000) 오디오 웨이브폼 텐서

        Returns:
            (batch, 128) L2 정규화된 임베딩
        """
        # WavLM의 모든 hidden state 추출
        outputs = self.wavlm(x, output_hidden_states=True)
        hidden_states = outputs.hidden_states  # tuple of 13 tensors

        # 13개 레이어의 가중합 (learnable weighted sum)
        stacked_states = torch.stack(hidden_states, dim=0)  # (13, batch, seq, 768)
        weights = F.softmax(self.layer_weights, dim=-1)
        weighted_features = (stacked_states * weights.view(-1, 1, 1, 1)).sum(dim=0)

        # Attentive Statistics Pooling
        pooled_features = self.pooling(weighted_features)  # (batch, 1536)

        # Projection Head → 128-dim
        embeddings = self.projection_head(pooled_features)

        # L2 정규화
        embeddings = F.normalize(embeddings, p=2, dim=1)

        return embeddings
