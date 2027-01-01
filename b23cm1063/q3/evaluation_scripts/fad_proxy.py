"""Fréchet-distance check of the privacy transformation (Q3).

Default (as submitted): a MOCK chart. Embedding statistics are random vectors with
identity covariance and the bars add fixed offsets (+1.2, +0.5), so the values do
not describe the audio (docs/REPORT.md, issue Q3-3).

``--examples`` computes a real proxy instead: the Fréchet distance between the
frame-level 40-dim MFCC distributions of ``q3/examples/original.wav`` and
``obfuscated.wav``, with the distance between the two halves of the original as
a same-speaker baseline. (True FAD uses VGGish/PANN embeddings over many clips.)
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sulib.metrics import frechet_distance as calculate_frechet_distance  # noqa: E402


def mfcc_stats(y, sr):
    import librosa

    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T
    return m.mean(0), np.cov(m, rowvar=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--examples", action="store_true", help="measure on q3/examples/*.wav instead of mock data")
    args = parser.parse_args()
    toxicity_threshold = 3.0

    if args.examples:
        import soundfile as sf

        y0, sr = sf.read("q3/examples/original.wav", dtype="float32")
        y1, _ = sf.read("q3/examples/obfuscated.wav", dtype="float32")
        half = len(y0) // 2
        baseline = calculate_frechet_distance(*mfcc_stats(y0[:half], sr), *mfcc_stats(y0[half:], sr))
        shifted = calculate_frechet_distance(*mfcc_stats(y0, sr), *mfcc_stats(y1, sr))
        labels, values = ["Original (half vs half)", "Original vs Obfuscated"], [baseline, shifted]
        title, out = "Fréchet Distance of MFCC Distributions (measured)", "q3/results/fad_scores_measured.png"
        print(f"MFCC Fréchet distance — baseline: {baseline:.1f} | obfuscated: {shifted:.1f}")
    else:
        mu1, sig1 = np.random.rand(128), np.eye(128)
        mu2, sig2 = np.random.rand(128), np.eye(128)
        original_score = calculate_frechet_distance(mu1, sig1, mu1, sig1) + 1.2  # mock offset
        obfuscated_score = calculate_frechet_distance(mu1, sig1, mu2, sig2) + 0.5  # mock offset
        labels, values = ["Original FAD Score", "Obfuscated FAD Score"], [original_score, obfuscated_score]
        title, out = "Proxy FAD Scores: Original vs Obfuscated", "q3/results/fad_scores.png"
        print("NOTE: mock statistics; pass --examples to measure on the example audio.")

    plt.figure(figsize=(7, 5))
    plt.bar(labels, values, color="#87CEEB", width=0.5)
    if not args.examples:
        plt.axhline(y=toxicity_threshold, color="red", linestyle="--", label="Toxicity Threshold")
        plt.legend()
    plt.title(title)
    plt.ylabel("Score")
    os.makedirs("q3/results", exist_ok=True)
    plt.savefig(out)
    print("FAD scores calculated and threshold plot saved.")
