"""LibriSpeech loading that does not depend on TorchCodec, and MFCC batching."""

from __future__ import annotations

import os
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch import nn

#: Default dataset root used by the submitted run (relative to ``b23cm1063/``).
DEFAULT_ROOT = os.environ.get("LIBRISPEECH_ROOT", "q1/data")


class LibriSpeech(torchaudio.datasets.LIBRISPEECH):
    """``torchaudio.datasets.LIBRISPEECH`` with FLAC decoding through soundfile.

    torchaudio >= 2.9 routes ``torchaudio.load`` through TorchCodec, which needs
    FFmpeg shared libraries. Download, file ordering and the returned tuple
    ``(waveform[1, T], sample_rate, transcript, speaker_id, chapter_id, utterance_id)``
    are unchanged.
    """

    def __getitem__(self, n: int):
        metadata = self.get_metadata(n)
        path = os.path.join(self._archive, metadata[0])
        data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        if sample_rate != metadata[1]:
            raise ValueError(f"sample rate should be {metadata[1]}, but got {sample_rate}")
        waveform = torch.from_numpy(data.T.copy())
        return (waveform,) + tuple(metadata[1:])


_MFCC = None


def _mfcc_transform() -> torchaudio.transforms.MFCC:
    global _MFCC
    if _MFCC is None:  # built once instead of once per batch; identical parameters
        _MFCC = torchaudio.transforms.MFCC(sample_rate=16000, n_mfcc=40, melkwargs={"n_mels": 40})
    return _MFCC


def collate_mfcc(batch):
    """40-dim MFCC sequences, zero-padded to the longest item, plus raw speaker IDs."""
    transform = _mfcc_transform()
    waveforms = [item[0][0] for item in batch]
    feats = nn.utils.rnn.pad_sequence([transform(w).T for w in waveforms], batch_first=True)
    speakers = torch.tensor([item[3] for item in batch])
    return feats, speakers


def read_speaker_sex(path: str | Path) -> dict[int, str]:
    """Parse LibriSpeech ``SPEAKERS.TXT`` into ``{speaker_id: "M" | "F"}``.

    Lines look like ``ID |SEX| SUBSET |MINUTES| NAME``; lines starting with ``;`` are
    comments. LibriSpeech documents reader sex for every speaker in this file.
    """
    sexes: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[0].isdigit():
            sexes[int(parts[0])] = parts[1].upper()
    return sexes


def read_speaker_subsets(path: str | Path) -> dict[int, str]:
    """``{speaker_id: subset}`` from ``SPEAKERS.TXT`` (e.g. ``train-clean-100``)."""
    subsets: dict[int, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and parts[0].isdigit():
            subsets[int(parts[0])] = parts[2]
    return subsets
