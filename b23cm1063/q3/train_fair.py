"""Evaluate the fairness-aware loss on one LibriSpeech batch (Q3).

As submitted, this is a demonstration of the loss on an *untrained* GRU: the
sensitive attribute is ``speaker_id % 2`` (a proxy, not sex), and a gap is
injected by scaling one group's logits by 0.3 (docs/REPORT.md, issue Q3-2).

``--speakers SPEAKERS.TXT`` uses the documented reader sex instead of the proxy;
``--no-simulated-gap`` removes the injected gap.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sulib.data import DEFAULT_ROOT, LibriSpeech, collate_mfcc, read_speaker_sex  # noqa: E402
from sulib.fairness import fairness_loss  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--speakers", help="LibriSpeech SPEAKERS.TXT: use documented sex as the attribute")
    parser.add_argument("--no-simulated-gap", action="store_true", help="do not scale one group's logits")
    args = parser.parse_args()

    print("Evaluating Fairness Loss on real audio batch from FULL dataset...")
    dataset = LibriSpeech(DEFAULT_ROOT, url="train-clean-100", download=True)
    loader = DataLoader(dataset, batch_size=128, collate_fn=collate_mfcc, shuffle=True)
    feats, lbls = next(iter(loader))

    rnn = nn.GRU(40, 64, batch_first=True)
    classifier = nn.Linear(64, int(lbls.max()) + 1)
    _, h = rnn(feats)
    preds = classifier(h.squeeze(0))

    if args.speakers:
        sex = read_speaker_sex(args.speakers)
        sensitive_attrs = torch.tensor([1 if sex.get(int(s)) == "F" else 0 for s in lbls]).long()
    else:
        sensitive_attrs = (lbls % 2).long()  # proxy as submitted; 0: "Male", 1: "Female"

    if not args.no_simulated_gap:
        with torch.no_grad():
            preds[sensitive_attrs == 1] *= 0.3  # injected gap (demonstration only)

    loss_val, individual_losses = fairness_loss(preds, lbls, sensitive_attrs)

    demographics = ["Male" if a == 0 else "Female" for a in sensitive_attrs.numpy()]
    df = pd.DataFrame({"Loss": individual_losses.detach().numpy(), "Demographic": demographics})

    plt.figure(figsize=(8, 5))
    sns.violinplot(
        x="Demographic",
        y="Loss",
        data=df,
        hue="Demographic",
        palette={"Male": "#1f77b4", "Female": "#ff7f0e"},
        legend=False,
        inner="quartile",
        alpha=0.8,
    )
    plt.title("Fairness-Aware Loss Distribution by Demographic")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.savefig("q3/results/fairness_loss_distribution.png")
    print(f"Fairness-Aware Loss calculated ({loss_val.item():.4f}) and violin plot saved.")
