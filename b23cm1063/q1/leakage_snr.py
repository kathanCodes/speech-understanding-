"""Window functions for spectral-leakage analysis.

Saves the time-domain comparison plot (as submitted) and prints each window's
peak sidelobe level, a standard, reproducible leakage measure.
"""

import os
import sys
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sulib.metrics import peak_sidelobe_db  # noqa: E402

if __name__ == "__main__":
    # 1. Load a short, built-in speech sample
    y, sr = librosa.load(librosa.ex("libri1"), duration=3.0)

    frame_size = 0.025  # 25 ms window
    frame_length = int(round(frame_size * sr))

    windows = {
        "Rectangular": np.ones(frame_length),
        "Hamming": np.hamming(frame_length),
        "Hanning": np.hanning(frame_length),
    }

    plt.figure(figsize=(12, 4))
    plt.title("Spectral Leakage Analysis: Window Functions (Time Domain)")
    for name, win in windows.items():
        plt.plot(win, label=name)
    plt.legend()
    plt.tight_layout()

    os.makedirs("q1", exist_ok=True)
    plt.savefig("q1/spectral_leakage_windows.png")
    print("Spectral leakage plot generated matching provided styling.")

    print(f"Peak sidelobe level ({frame_length}-sample windows):")
    for name, win in windows.items():
        print(f"  {name:<12} {peak_sidelobe_db(win):6.1f} dB")
