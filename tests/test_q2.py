from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from sulib.data import LibriSpeech, collate_mfcc, read_speaker_sex, read_speaker_subsets
from sulib.metrics import compute_eer, pairwise_trials
from sulib.models import DisentangledSpeakerNet, orthogonality_loss

CHECKPOINT = Path(__file__).resolve().parents[1] / "b23cm1063" / "q2" / "results" / "disentangled_model.pth"


def test_submitted_checkpoint_loads_strictly():
    model = DisentangledSpeakerNet()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    s, e, logits = model(torch.randn(3, 50, 40))
    assert s.shape == e.shape == (3, 64) and logits.shape == (3, 300)
    assert (s >= 0).all() and (e >= 0).all()


def test_orthogonality_loss_extremes():
    a = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    assert orthogonality_loss(a, a.flip(1)).item() == pytest.approx(0.0)
    assert orthogonality_loss(a, 3 * a).item() == pytest.approx(1.0, abs=1e-6)


def test_pairwise_trials_match_reference_loop():
    rng = np.random.default_rng(1)
    emb = rng.random((7, 5)).astype(np.float32)
    spk = np.array([1, 1, 2, 2, 2, 3, 1])
    scores, labels = pairwise_trials(emb, spk)
    ref_scores, ref_labels = [], []
    t = torch.from_numpy(emb)
    for i in range(len(t)):
        for j in range(i + 1, len(t)):
            ref_scores.append(torch.nn.functional.cosine_similarity(t[i : i + 1], t[j : j + 1]).item())
            ref_labels.append(int(spk[i] == spk[j]))
    np.testing.assert_allclose(scores, ref_scores, atol=1e-6)
    np.testing.assert_array_equal(labels, ref_labels)


def test_compute_eer():
    eer, _, _ = compute_eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert eer == pytest.approx(0.0, abs=1e-9)
    eer, _, _ = compute_eer([0, 1, 0, 1, 0, 1], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    assert 0.2 < eer < 0.5


SPEAKERS_TXT = """; Some header
;ID  |SEX| SUBSET           |MINUTES| NAME
14   | F | train-clean-360  | 25.03 | Kristin LeMoine
16   | F | train-clean-360  | 25.11 | Alys AtteWater
19   | F | train-clean-100  | 25.19 | Kara Shallenberg
26   | M | train-clean-100  | 25.08 | Denny Sayers
"""


def test_speakers_txt_parsing(tmp_path):
    p = tmp_path / "SPEAKERS.TXT"
    p.write_text(SPEAKERS_TXT)
    assert read_speaker_sex(p) == {14: "F", 16: "F", 19: "F", 26: "M"}
    assert read_speaker_subsets(p)[26] == "train-clean-100"


def test_soundfile_librispeech_reader(tmp_path):
    split = tmp_path / "LibriSpeech" / "dev-clean"
    for spk, chap, n in [(19, 198, 2), (26, 495, 1)]:
        d = split / str(spk) / str(chap)
        d.mkdir(parents=True)
        lines = []
        for u in range(n):
            fid = f"{spk}-{chap}-{u:04d}"
            sf.write(d / f"{fid}.flac", np.full(1600, 0.1 * (u + 1), np.float32), 16000)
            lines.append(f"{fid} HELLO WORLD {u}")
        (d / f"{spk}-{chap}.trans.txt").write_text("\n".join(lines) + "\n")
    ds = LibriSpeech(str(tmp_path), url="dev-clean")
    assert len(ds) == 3
    wav, sr, text, spk, chap, utt = ds[1]
    assert wav.shape == (1, 1600) and wav.dtype == torch.float32 and sr == 16000
    assert (text, spk, chap, utt) == ("HELLO WORLD 1", 19, 198, 1)
    feats, speakers = collate_mfcc([ds[0], ds[2]])
    assert feats.shape[0] == 2 and feats.shape[2] == 40
    assert speakers.tolist() == [19, 26]
