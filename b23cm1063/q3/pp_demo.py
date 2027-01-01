"""Apply the privacy transformation to a LibriSpeech sample and plot spectrograms (Q3)."""

import os
import sys
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from privacymodule import PrivacyTransformer  # noqa: E402

N_STEPS = 6.0  # value used for the submitted examples and report


def plot_spectrogram(ax, y, sr, title):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    S_db = librosa.power_to_db(S, ref=np.max)
    img = ax.imshow(S_db, origin="lower", aspect="auto", cmap="magma")
    ax.set_title(title)
    ax.set_ylabel("Mel Bins")
    ax.set_xlabel("Frames")
    return img


if __name__ == "__main__":
    y, sr = librosa.load(librosa.ex("libri1"), sr=16000, duration=2.5)
    waveform = torch.tensor(y).unsqueeze(0)

    transformer = PrivacyTransformer(sample_rate=sr)
    with torch.no_grad():
        obfuscated_wav = transformer.obfuscate(waveform, n_steps=N_STEPS)

    # soundfile instead of torchaudio.save: torchaudio >= 2.9 needs TorchCodec + FFmpeg for I/O
    os.makedirs("q3/examples", exist_ok=True)
    sf.write("q3/examples/original.wav", waveform.squeeze(0).numpy(), sr, subtype="PCM_16")
    sf.write("q3/examples/obfuscated.wav", obfuscated_wav.squeeze(0).numpy(), sr, subtype="PCM_16")

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    plot_spectrogram(axes[0], waveform.squeeze().numpy(), sr, "Original Audio Spectrogram")
    plot_spectrogram(axes[1], obfuscated_wav.squeeze().numpy(), sr, "Privacy-Preserved Audio (Biometrics Obfuscated)")

    plt.tight_layout()
    os.makedirs("q3/results", exist_ok=True)
    plt.savefig("q3/results/spectrogram_comparison.png")
    print("Privacy transformation applied and spectrograms saved.")
