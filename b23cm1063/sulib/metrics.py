"""Evaluation helpers shared by Q1–Q3."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.interpolate import interp1d
from scipy.optimize import brentq


def compute_eer(labels, scores):
    """Equal error rate from binary labels (1 = same speaker) and similarity scores."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, scores)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return float(eer), fpr, tpr


def pairwise_trials(embeddings: np.ndarray, speakers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cosine scores and same-speaker labels for every unordered pair (i < j).

    Equivalent to the original double loop over ``cosine_similarity`` (same pair
    order: row-major upper triangle), in one matrix product.
    """
    e = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(e, axis=1, keepdims=True)
    unit = e / np.maximum(norms, 1e-8)  # torch.cosine_similarity uses eps=1e-8 per norm
    sim = unit @ unit.T
    i, j = np.triu_indices(len(e), k=1)
    spk = np.asarray(speakers)
    return sim[i, j], (spk[i] == spk[j]).astype(int)


def frechet_distance(mu1, sigma1, mu2, sigma2) -> float:
    """Fréchet distance between two Gaussians, with the *matrix* square root.

    ``||mu1 - mu2||^2 + Tr(S1 + S2 - 2 (S1 S2)^{1/2})``. The submitted script used
    ``np.sqrt`` (element-wise), which is only correct when ``S1 S2`` is diagonal.
    """
    mu1, mu2 = np.atleast_1d(mu1).astype(float), np.atleast_1d(mu2).astype(float)
    sigma1, sigma2 = np.atleast_2d(sigma1).astype(float), np.atleast_2d(sigma2).astype(float)
    covmean = linalg.sqrtm(sigma1 @ sigma2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu1 - mu2
    return float(diff @ diff + np.trace(sigma1 + sigma2 - 2.0 * covmean))


def peak_sidelobe_db(window: np.ndarray, n_fft: int = 8192) -> float:
    """Highest sidelobe relative to the main lobe (dB) of a window's spectrum."""
    spec = np.abs(np.fft.rfft(window, n_fft))
    spec_db = 20 * np.log10(spec / spec.max() + 1e-300)
    # walk down the main lobe to its first null (first local minimum)
    k = 1
    while k < len(spec) - 1 and spec[k + 1] < spec[k]:
        k += 1
    return float(spec_db[k:].max())


def boundaries_from_mask(mask, frame_times) -> np.ndarray:
    """Times at which a boolean frame mask changes value (onsets and offsets)."""
    m = np.asarray(mask, dtype=bool)
    t = np.asarray(frame_times, dtype=float)
    change = np.flatnonzero(m[1:] != m[:-1]) + 1
    return t[change]


def boundary_rmse(reference, estimate) -> tuple[float, np.ndarray]:
    """RMSE (s) from each estimated boundary to its nearest reference boundary."""
    ref = np.sort(np.asarray(reference, dtype=float))
    est = np.asarray(estimate, dtype=float)
    if ref.size == 0 or est.size == 0:
        return float("nan"), np.empty(0)
    idx = np.clip(np.searchsorted(ref, est), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(est), int)
    if len(ref) > 1:
        left, right = ref[idx - 1], ref[idx]
        nearest = np.where(np.abs(est - left) <= np.abs(est - right), left, right)
    else:
        nearest = np.full(len(est), ref[0])
    errors = est - nearest
    return float(np.sqrt(np.mean(errors**2))), errors


def ctc_word_spans(tokens, blank: str, delimiter: str = "|", frame_s: float = 0.02) -> list[tuple[float, float]]:
    """Word (start_s, end_s) spans from frame-level greedy CTC tokens.

    A word starts at its first non-blank character frame and ends one frame after
    its last; ``delimiter`` frames separate words. wav2vec2-base emits one frame
    per 20 ms at 16 kHz.
    """
    spans, current = [], None
    for f, tok in enumerate(tokens):
        if tok == blank:
            continue
        if tok == delimiter:
            if current is not None:
                spans.append(current)
                current = None
            continue
        current = [f, f] if current is None else [current[0], f]
    if current is not None:
        spans.append(current)
    return [(s * frame_s, (e + 1) * frame_s) for s, e in spans]
