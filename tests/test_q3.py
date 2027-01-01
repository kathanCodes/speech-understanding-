import numpy as np
import pytest
import torch

from audit import ILLUSTRATIVE_WER, measured_sex_counts
from privacymodule import PrivacyTransformer
from sulib.fairness import fairness_loss
from sulib.metrics import frechet_distance


def test_fairness_loss_equals_ce_when_groups_are_equal():
    preds = torch.tensor([[2.0, 0.0], [2.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    targets = torch.tensor([0, 0, 1, 1])
    groups = torch.tensor([0, 1, 0, 1])
    total, per_sample = fairness_loss(preds, targets, groups)
    assert total.item() == pytest.approx(per_sample.mean().item())


def test_fairness_loss_penalises_disparity():
    preds = torch.tensor([[3.0, 0.0], [0.0, 0.0]])
    targets = torch.tensor([0, 0])
    groups = torch.tensor([0, 1])
    total, per_sample = fairness_loss(preds, targets, groups, lambda_fair=0.5)
    gap = (per_sample[1] - per_sample[0]).item()
    assert gap > 0
    assert total.item() == pytest.approx(per_sample.mean().item() + 0.5 * gap)


def test_frechet_distance():
    mu, cov = np.zeros(3), np.eye(3)
    assert frechet_distance(mu, cov, mu, cov) == pytest.approx(0.0, abs=1e-9)
    # 1-D closed form: (m1-m2)^2 + (s1 - s2)^2
    assert frechet_distance([0.0], [[4.0]], [1.0], [[1.0]]) == pytest.approx(1.0 + 1.0)
    # matrix sqrt differs from the element-wise sqrt the submission used
    s1 = np.array([[2.0, 1.0], [1.0, 2.0]])
    s2 = np.eye(2)
    elementwise = np.trace(s1 + s2 - 2 * np.sqrt(s1 @ s2))
    assert frechet_distance(np.zeros(2), s1, np.zeros(2), s2) != pytest.approx(elementwise)


def test_privacy_transformer_preserves_shape():
    wav = torch.randn(1, 8000)
    out = PrivacyTransformer(16000).obfuscate(wav, n_steps=6.0)
    assert out.shape == wav.shape and torch.isfinite(out).all()


def test_audit_measured_counts(tmp_path):
    p = tmp_path / "SPEAKERS.TXT"
    p.write_text("19 | F | train-clean-100 | 25 | A\n26 | M | train-clean-100 | 25 | B\n27 | M | dev-clean | 8 | C\n")
    assert measured_sex_counts(p, "train-clean-100") == {"F": 1, "M": 1}
    assert set(ILLUSTRATIVE_WER) == {"Old Female", "Old Male", "Young Female", "Young Male"}
