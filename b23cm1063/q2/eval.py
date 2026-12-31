"""Speaker-verification EER of the trained speaker branch on test-clean (Q2).

All unordered pairs of the first ``eval_utterances`` test-clean utterances are
scored by cosine similarity. test-clean is ordered by speaker, so 200 utterances
cover only a few speakers; the number of speakers and trials is printed
(docs/REPORT.md, issue Q2-4).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from common import load_config  # noqa: E402
from sulib.data import LibriSpeech, collate_mfcc  # noqa: E402
from sulib.metrics import compute_eer, pairwise_trials  # noqa: E402
from sulib.models import DisentangledSpeakerNet  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    m, ds = cfg["model"], cfg["dataset"]
    print("Starting Q2 Evaluation on Test Set...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DisentangledSpeakerNet(m["n_mfcc"], m["num_speakers"], m["hidden_dim"], m["embedding_dim"]).to(device)
    model_path = "q2/results/disentangled_model.pth"
    if not os.path.exists(model_path):
        raise SystemExit(f"Model checkpoint not found at {model_path}; run q2/train.py first.")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    print("Model checkpoint loaded successfully.")

    model.eval()
    test_dataset = LibriSpeech(ds["root"], url=ds["test_split"], download=True)
    n_eval = min(int(ds.get("eval_utterances", 200)), len(test_dataset))
    test_loader = DataLoader(Subset(test_dataset, range(n_eval)), batch_size=64, collate_fn=collate_mfcc)

    all_embeddings, all_labels = [], []
    with torch.no_grad():
        for feats, lbls in test_loader:
            s_emb, _, _ = model(feats.to(device))
            all_embeddings.append(s_emb.cpu())
            all_labels.append(lbls)

    embeddings = torch.cat(all_embeddings).numpy()
    labels = torch.cat(all_labels).numpy()
    scores, pair_labels = pairwise_trials(embeddings, labels)
    print(
        f"Utterances: {len(labels)} | speakers: {len(np.unique(labels))} | trials: {len(scores)} "
        f"(target {int(pair_labels.sum())}, non-target {int((pair_labels == 0).sum())})"
    )

    eer, fpr, tpr = compute_eer(pair_labels, scores)
    print(f"Evaluation Complete. Equal Error Rate (EER): {eer:.4f}")

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC Curve (EER = {eer:.3f})")
    plt.plot([0, 1], [1, 0], color="red", lw=1, linestyle="--", label="EER Line")
    plt.title("Speaker Verification Performance on Test Set")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True, alpha=0.3)
    os.makedirs("q2/results", exist_ok=True)
    plt.savefig("q2/results/evaluation_eer_curve.png")
