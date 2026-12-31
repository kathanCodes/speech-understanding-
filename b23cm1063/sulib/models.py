"""Dual-branch GRU speaker encoder used in Q2 (state-dict compatible with the checkpoint)."""

from __future__ import annotations

import torch
from torch import nn


class DisentangledSpeakerNet(nn.Module):
    def __init__(self, n_mfcc: int = 40, num_speakers: int = 300, hidden_dim: int = 128, embedding_dim: int = 64):
        super().__init__()
        self.rnn = nn.GRU(n_mfcc, hidden_dim, batch_first=True)
        self.speaker_encoder = nn.Linear(hidden_dim, embedding_dim)
        self.env_encoder = nn.Linear(hidden_dim, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_speakers)

    def forward(self, x: torch.Tensor):
        # NOTE: x is zero-padded and not packed, so h is the state after the padding
        # frames; an utterance's embedding depends on the longest item in its batch
        # (docs/REPORT.md, issue Q2-3).
        _, h = self.rnn(x)
        h = h.squeeze(0)
        s_emb = torch.relu(self.speaker_encoder(h))
        e_emb = torch.relu(self.env_encoder(h))
        return s_emb, e_emb, self.classifier(s_emb)


def orthogonality_loss(s_emb: torch.Tensor, e_emb: torch.Tensor) -> torch.Tensor:
    """Mean squared cosine similarity between paired speaker and environment embeddings."""
    s_norm = s_emb / (s_emb.norm(dim=1, keepdim=True) + 1e-8)
    e_norm = e_emb / (e_emb.norm(dim=1, keepdim=True) + 1e-8)
    return torch.mean((s_norm * e_norm).sum(dim=1) ** 2)
