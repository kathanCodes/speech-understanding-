# Q2: Disentangled Representation Learning for Environment-Agnostic Speaker Recognition

## Overview
This folder contains the implementation of a dual-branch Recurrent Neural Network (GRU) designed to disentangle speaker identity from environmental factors using an Orthogonality Loss penalty, evaluated on the LibriSpeech dataset.

## How to Reproduce the Experiments
1. **Environment Setup:** Ensure all dependencies from the root `requirements.txt` are installed (specifically `torch`, `torchaudio`, and `matplotlib`).
2. **Dataset:** The script automatically verifies and utilizes the `train-clean-100` split of the LibriSpeech corpus. No manual downloading is required; `torchaudio` will handle the cache.
3. **Training & Evaluation:** Navigate to the root directory of the repository and execute:
   ```bash
   python q2/train.py
   python q2/eval.py
   ```
4. **Configuration:** all hyperparameters are read from `q2/configs/config.yaml` (15 epochs, batch 64, Adam 1e-3, orthogonality weight 0.1). Set `LIBRISPEECH_ROOT` to reuse an existing LibriSpeech download.

## Outputs (`q2/results/`)
| File | Contents |
|------|----------|
| `disentangled_model.pth` | Trained state dict (GRU 40→128, speaker/environment heads 128→64, classifier 64→300) |
| `training_logs.csv`, `training_metrics.png` | Per-epoch training accuracy and orthogonality loss |
| `tsne_embeddings.png` | t-SNE of speaker vs environment embeddings for one training batch |
| `roc_curve.png` | Confidence ROC on one training batch (correct vs incorrect predictions) |
| `evaluation_eer_curve.png` | Speaker-verification ROC/EER on the first 200 `test-clean` utterances |
