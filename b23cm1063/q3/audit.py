"""Representation and performance audit plots (Q3).

Default (as submitted): both charts use ILLUSTRATIVE, hard-coded values, not
values computed from LibriSpeech (docs/REPORT.md, issue Q3-1).

``--speakers PATH`` (LibriSpeech SPEAKERS.TXT) measures the real reader-sex
distribution of ``--subset`` and writes ``bias_audit_pie_measured.png`` instead.
Per-group WER needs an ASR evaluation and remains illustrative.
"""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sulib.data import read_speaker_sex, read_speaker_subsets  # noqa: E402

ILLUSTRATIVE_GENDER = {"gender": ["M"] * 60 + ["F"] * 35 + ["Unknown"] * 5}
ILLUSTRATIVE_WER = {"Old Female": 28.5, "Old Male": 24.2, "Young Female": 15.6, "Young Male": 12.1}


def measured_sex_counts(speakers_txt, subset):
    sexes, subsets = read_speaker_sex(speakers_txt), read_speaker_subsets(speakers_txt)
    return Counter(sexes[s] for s in sexes if subsets.get(s) == subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speakers", help="path to LibriSpeech SPEAKERS.TXT for a measured audit")
    parser.add_argument("--subset", default="train-clean-100")
    args = parser.parse_args()
    os.makedirs("q3/results", exist_ok=True)

    # --- 1. Representation (speaker sex) ---
    if args.speakers:
        counts = pd.Series(measured_sex_counts(args.speakers, args.subset)).sort_index()
        title, out = f"Representation: Reader Sex in {args.subset} (measured)", "q3/results/bias_audit_pie_measured.png"
        print(f"Measured speakers in {args.subset}: {dict(counts)}")
    else:
        counts = pd.DataFrame(ILLUSTRATIVE_GENDER)["gender"].value_counts()
        title, out = "Representation Bias: Gender Distribution", "q3/results/bias_audit_pie.png"
        print("NOTE: gender chart uses illustrative values; pass --speakers SPEAKERS.TXT to measure.")

    plt.figure(figsize=(6, 6))
    plt.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140, colors=["#1f77b4", "#ff7f0e", "#2ca02c"])
    plt.title(title)
    plt.savefig(out)
    plt.close()

    # --- 2. WER vs demographic group (illustrative) ---
    groups, wer_scores = list(ILLUSTRATIVE_WER), list(ILLUSTRATIVE_WER.values())
    plt.figure(figsize=(8, 5))
    bars = plt.bar(groups, wer_scores, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"], edgecolor="black")
    plt.title("WER by Demographic Group (Toxicity/Bias)")
    plt.ylabel("Word Error Rate (WER) %")
    plt.ylim(0, 35)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, yval + 0.5, f"{yval}%", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    plt.savefig("q3/results/wer_demographic_bias.png")
    print("NOTE: WER-by-group chart uses illustrative values (no ASR evaluation is run).")
