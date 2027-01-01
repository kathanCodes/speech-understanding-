"""Manual MFCC engine: pre-emphasis, Hamming window, power spectrum, mel filterbank, log, DCT.

Note: frames are ``n_fft`` (512) samples long, i.e. 32 ms at 16 kHz, with a 10 ms hop;
the Q1 report lists a 25 ms frame (docs/REPORT.md, issue Q1-2).
"""

import os

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.fftpack import dct  # noqa: E402


def mel_filterbank(sr, n_fft=512, n_mels=40):
    """Triangular filters equally spaced on the mel scale, shape (n_mels, n_fft // 2 + 1)."""
    mel_points = np.linspace(0, 2595 * np.log10(1 + (sr / 2) / 700), n_mels + 2)
    hz_points = 700 * (10 ** (mel_points / 2595) - 1)
    bins = np.floor((n_fft + 1) * hz_points / sr).astype(int)
    fbank = np.zeros((n_mels, int(np.floor(n_fft / 2 + 1))))
    for m in range(1, n_mels + 1):
        for k in range(bins[m - 1], bins[m]):
            fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        for k in range(bins[m], bins[m + 1]):
            fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
    return fbank


def manual_mfcc(y, sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40):
    """Return MFCCs of shape (n_mfcc, n_frames); c0 is dropped."""
    # 1. Pre-emphasis
    y_pre = np.append(y[0], y[1:] - 0.97 * y[:-1])
    # 2. Framing + Hamming window
    frames = np.lib.stride_tricks.sliding_window_view(y_pre, n_fft)[::hop_length] * np.hamming(n_fft)
    # 3. FFT & power spectrum
    pow_frames = (1.0 / n_fft) * (np.absolute(np.fft.rfft(frames, n_fft)) ** 2)
    # 4. Mel filterbank
    filter_banks = np.dot(pow_frames, mel_filterbank(sr, n_fft, n_mels).T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    # 5. Log compression & DCT-II
    mfcc = dct(20 * np.log10(filter_banks), type=2, axis=1, norm="ortho")[:, 1 : (n_mfcc + 1)]
    return mfcc.T


if __name__ == "__main__":
    y, sr = librosa.load(librosa.ex("libri1"), sr=16000)
    mfccs = manual_mfcc(y, sr)
    plt.imshow(mfccs, aspect="auto", origin="lower")
    plt.title("Manual MFCCs")
    os.makedirs("q1", exist_ok=True)
    plt.savefig("q1/manual_mfcc_plot.png")
    print("MFCCs extracted and saved.")
