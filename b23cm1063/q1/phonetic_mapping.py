"""Wav2Vec2 CTC transcription and boundary RMSE against the energy voicing detector.

Greedy CTC frames (20 ms) give word onsets/offsets; each boundary of the manual
voiced/unvoiced mask (voiced_unvoiced.py, same 3 s at 16 kHz) is matched to the
nearest word boundary and the RMSE is reported and written to
``q1/boundary_rmse.csv``. CTC peaks are not a true forced alignment, so the
reference itself is approximate (docs/REPORT.md, issue Q1-4).
"""

import csv
import sys
from pathlib import Path

import librosa
import numpy as np
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sulib.metrics import boundaries_from_mask, boundary_rmse, ctc_word_spans  # noqa: E402
from voiced_unvoiced import frame_energy_voicing  # noqa: E402

MODEL_ID = "facebook/wav2vec2-base-960h"

if __name__ == "__main__":
    processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID)

    y, sr = librosa.load(librosa.ex("libri1"), sr=16000)
    inputs = processor(y, sampling_rate=sr, return_tensors="pt", padding=True)

    with torch.no_grad():
        logits = model(inputs.input_values).logits
    predicted_ids = torch.argmax(logits, dim=-1)

    transcription = processor.batch_decode(predicted_ids)[0]
    print(f"Forced Alignment Translation: {transcription}")

    # --- Boundary RMSE (first 3 s, as in the voicing analysis) ---
    frame_s = len(y) / sr / logits.shape[1]
    tokens = processor.tokenizer.convert_ids_to_tokens(predicted_ids[0].tolist())
    spans = [s for s in ctc_word_spans(tokens, processor.tokenizer.pad_token, "|", frame_s) if s[0] < 3.0]
    reference = np.array([t for span in spans for t in span])

    _, _, voiced, times = frame_energy_voicing(y[: 3 * sr], sr)
    manual = boundaries_from_mask(voiced, times)
    rmse, errors = boundary_rmse(reference, manual)

    Path("q1").mkdir(exist_ok=True)
    with open("q1/boundary_rmse.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["manual_boundary_s", "nearest_wav2vec2_boundary_s", "error_ms"])
        for m, e in zip(manual, errors, strict=True):
            writer.writerow([f"{m:.3f}", f"{m - e:.3f}", f"{e * 1000:.1f}"])
    print(f"Word boundaries (CTC, <3 s): {len(reference)} | manual voicing boundaries: {len(manual)}")
    print(f"Boundary RMSE: {rmse * 1000:.1f} ms  (written to q1/boundary_rmse.csv)")
