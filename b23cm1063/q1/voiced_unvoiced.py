"""Voiced/unvoiced segmentation by thresholding per-frame spectral magnitude.

The decision uses total spectral magnitude only (an energy detector); no cepstral
peak is computed, despite the plot title (docs/REPORT.md, issue Q1-3).
"""

import os

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FRAME_SIZE, FRAME_STRIDE, NFFT, ALPHA = 0.025, 0.01, 512, 0.97


def frame_energy_voicing(y, sr, threshold_ratio=0.5):
    """Return ``(energy, threshold, voiced_mask, frame_centre_times_s)``."""
    y_pre = np.append(y[0], y[1:] - ALPHA * y[:-1])

    frame_length = int(round(FRAME_SIZE * sr))
    frame_step = int(round(FRAME_STRIDE * sr))
    num_frames = int(np.ceil(float(np.abs(len(y_pre) - frame_length)) / frame_step))
    pad_signal_length = num_frames * frame_step + frame_length
    pad_signal = np.append(y_pre, np.zeros(pad_signal_length - len(y_pre)))

    indices = (
        np.tile(np.arange(0, frame_length), (num_frames, 1))
        + np.tile(np.arange(0, num_frames * frame_step, frame_step), (frame_length, 1)).T
    )
    frames = pad_signal[indices.astype(np.int32, copy=False)] * np.hamming(frame_length)
    mag_frames = np.absolute(np.fft.rfft(frames, NFFT))

    energy = np.sum(mag_frames, axis=1)
    threshold = np.mean(energy) * threshold_ratio
    times = (np.arange(num_frames) * frame_step + frame_length / 2) / sr
    return energy, threshold, energy > threshold, times


if __name__ == "__main__":
    # librosa's default rate (22.05 kHz), as in the submitted run
    y, sr = librosa.load(librosa.ex("libri1"), duration=3.0)
    energy, threshold, voiced_frames, _ = frame_energy_voicing(y, sr)

    t = np.linspace(0, len(y) / sr, len(energy))
    plt.figure(figsize=(12, 4))
    plt.plot(t, energy, label="Frame Energy")
    plt.axhline(threshold, color="r", linestyle="--", label="Voiced Threshold")
    plt.fill_between(t, 0, np.max(energy), where=voiced_frames, color="g", alpha=0.3, label="Voiced Regions")
    plt.title("Voiced / Unvoiced Boundary Detection via Cepstral Proxy")
    plt.legend()
    plt.tight_layout()

    os.makedirs("q1", exist_ok=True)
    plt.savefig("q1/voiced_unvoiced.png")
    print("Voiced/Unvoiced boundary plot generated matching provided styling.")
