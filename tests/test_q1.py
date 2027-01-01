import librosa
import numpy as np
import pytest

from mfcc_manual import manual_mfcc, mel_filterbank
from sulib.metrics import boundaries_from_mask, boundary_rmse, ctc_word_spans, peak_sidelobe_db
from voiced_unvoiced import frame_energy_voicing

SR = 16_000


def tone_with_gaps():
    t = np.arange(int(1.5 * SR)) / SR
    y = np.zeros_like(t)
    on = (t >= 0.5) & (t < 1.0)
    y[on] = 0.5 * np.sin(2 * np.pi * 220 * t[on])
    return y.astype(np.float32)


def test_mel_filterbank_shape_and_peaks():
    fb = mel_filterbank(SR, 512, 40)
    assert fb.shape == (40, 257)
    assert np.all(fb >= 0) and np.allclose(fb.max(axis=1), 1.0)


def test_manual_mfcc_shape_and_similarity_to_librosa():
    rng = np.random.default_rng(0)
    y = rng.standard_normal(SR).astype(np.float32)
    ours = manual_mfcc(y, SR)
    assert ours.shape == (13, (SR - 512) // 160 + 1)
    assert np.isfinite(ours).all()
    # same pipeline family as librosa: coefficient trajectories should correlate
    ref = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, n_fft=512, hop_length=160, n_mels=40, center=False)[1:]
    n = min(ours.shape[1], ref.shape[1])
    corr = np.corrcoef(ours[0, :n], ref[0, :n])[0, 1]
    assert corr > 0.8


@pytest.mark.parametrize(("window", "expected"), [(np.ones, -13.3), (np.hanning, -31.5), (np.hamming, -42.7)])
def test_peak_sidelobe_levels_match_textbook(window, expected):
    assert peak_sidelobe_db(window(400)) == pytest.approx(expected, abs=1.0)


def test_energy_voicing_finds_the_tone():
    energy, threshold, voiced, times = frame_energy_voicing(tone_with_gaps(), SR)
    assert len(energy) == len(voiced) == len(times)
    on = voiced[(times > 0.55) & (times < 0.95)]
    off = voiced[(times < 0.45) | (times > 1.05)]
    assert on.all() and not off.any()
    onset, offset = boundaries_from_mask(voiced, times)
    assert onset == pytest.approx(0.5, abs=0.02) and offset == pytest.approx(1.0, abs=0.02)


def test_boundary_rmse_nearest_matching():
    rmse, errors = boundary_rmse([0.0, 1.0, 2.0], [0.1, 0.9, 2.2])
    np.testing.assert_allclose(errors, [0.1, -0.1, 0.2])
    assert rmse == pytest.approx(np.sqrt((0.01 + 0.01 + 0.04) / 3))
    assert np.isnan(boundary_rmse([], [1.0])[0])
    assert boundary_rmse([1.0], [1.5])[0] == pytest.approx(0.5)


def test_ctc_word_spans():
    toks = ["<pad>", "H", "H", "<pad>", "I", "|", "|", "<pad>", "Y", "O", "<pad>"]
    assert ctc_word_spans(toks, "<pad>", "|", 0.02) == [(0.02, 0.1), (0.16, 0.2)]
    assert ctc_word_spans(["<pad>"] * 3, "<pad>") == []
