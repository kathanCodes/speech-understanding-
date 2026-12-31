"""Train the dual-branch GRU speaker encoder with an orthogonality penalty (Q2).

Outputs (q2/results/): training_metrics.png, disentangled_model.pth,
training_logs.csv, tsne_embeddings.png, roc_curve.png.
Accuracy is measured on the training stream (there is no held-out split here);
the ROC curve is a confidence ROC on one training batch (correct vs incorrect
argmax), not a speaker-verification ROC (docs/REPORT.md, issues Q2-1, Q2-2).
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.metrics import auc, roc_curve  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from tqdm import tqdm  # noqa: E402

from common import load_config  # noqa: E402
from sulib.data import LibriSpeech, collate_mfcc  # noqa: E402
from sulib.models import DisentangledSpeakerNet, orthogonality_loss  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    m, tr, ds = cfg["model"], cfg["training"], cfg["dataset"]
    if tr.get("seed") is not None:
        torch.manual_seed(int(tr["seed"]))

    print("Loading FULL LibriSpeech Dataset for Q2 Training...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = LibriSpeech(ds["root"], url=ds["train_split"], download=True)
    loader = DataLoader(dataset, batch_size=tr["batch_size"], collate_fn=collate_mfcc, shuffle=True)

    model = DisentangledSpeakerNet(m["n_mfcc"], m["num_speakers"], m["hidden_dim"], m["embedding_dim"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tr["learning_rate"])
    ce_loss_fn = nn.CrossEntropyLoss()

    epochs = tr["epochs"]
    acc_history, ortho_history = [], []
    speaker_map = {}

    model.train()
    for epoch in range(epochs):
        epoch_ortho = 0
        correct, total = 0, 0

        for feats, raw_lbls in tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}"):
            feats = feats.to(device)

            # Map LibriSpeech speaker IDs to contiguous class indices (first-seen order)
            for spk in raw_lbls.tolist():
                speaker_map.setdefault(spk, len(speaker_map))
            if len(speaker_map) > m["num_speakers"]:
                raise ValueError(
                    f"{len(speaker_map)} speakers seen but the classifier has {m['num_speakers']} outputs; "
                    "increase model.num_speakers in configs/config.yaml"
                )
            lbls = torch.tensor([speaker_map[s] for s in raw_lbls.tolist()], device=device)

            optimizer.zero_grad()
            s_emb, e_emb, preds = model(feats)

            loss_ce = ce_loss_fn(preds, lbls)
            loss_ortho = orthogonality_loss(s_emb, e_emb)
            loss = loss_ce + tr["orthogonality_weight"] * loss_ortho

            loss.backward()
            optimizer.step()

            epoch_ortho += loss_ortho.item()
            correct += (preds.argmax(1) == lbls).sum().item()
            total += lbls.size(0)

        acc_history.append((correct / total) * 100)
        ortho_history.append(epoch_ortho / len(loader))

    os.makedirs("q2/results", exist_ok=True)

    # 1. Training metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(1, epochs + 1), acc_history, marker="o", color="#2ca02c")
    axes[0].set_title("Speaker Recognition Accuracy vs Epochs")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].grid(True)
    axes[1].plot(range(1, epochs + 1), ortho_history, marker="s", color="#9467bd")
    axes[1].set_title("Orthogonality Loss over Time")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True)
    plt.savefig("q2/results/training_metrics.png")

    # 2. Checkpoint
    torch.save(model.state_dict(), "q2/results/disentangled_model.pth")

    # 3. CSV logs
    df_logs = pd.DataFrame(
        {"Epoch": range(1, epochs + 1), "Accuracy": acc_history, "Orthogonality_Loss": ortho_history}
    )
    df_logs.to_csv("q2/results/training_logs.csv", index=False)

    # 4. t-SNE of one batch
    model.eval()
    with torch.no_grad():
        feats, raw_lbls = next(iter(loader))
        feats = feats.to(device)
        s_emb, e_emb, preds = model(feats)

        s_np = s_emb.cpu().numpy()
        e_np = e_emb.cpu().numpy()
        lbls_np = raw_lbls.numpy()

        tsne = TSNE(n_components=2, perplexity=5, random_state=42)
        s_tsne = tsne.fit_transform(s_np)
        e_tsne = tsne.fit_transform(e_np)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        axes[0].scatter(s_tsne[:, 0], s_tsne[:, 1], c=lbls_np, cmap="tab10", alpha=0.7)
        axes[0].set_title("t-SNE: Speaker Embeddings\n(Clustered by Identity)")
        axes[1].scatter(e_tsne[:, 0], e_tsne[:, 1], c=lbls_np, cmap="tab10", alpha=0.7)
        axes[1].set_title("t-SNE: Environment Embeddings\n(Mixed Cloud)")
        plt.tight_layout()
        plt.savefig("q2/results/tsne_embeddings.png")

        # 5. Confidence ROC on the same training batch
        probs = torch.nn.functional.softmax(preds, dim=1).cpu().numpy()
        mapped_eval_lbls = torch.tensor([speaker_map[lbl.item()] for lbl in raw_lbls]).numpy()
        true_binary = (preds.argmax(1).cpu().numpy() == mapped_eval_lbls).astype(int)
        pred_scores = probs.max(axis=1)

        fpr, tpr, _ = roc_curve(true_binary, pred_scores)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.2f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Training Batch Verification ROC Curve")
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.savefig("q2/results/roc_curve.png")

    print("Q2 Training and Artifact Generation Complete!")
