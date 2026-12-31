# Setup and running

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python 3.10 – 3.14 | Submitted run: Kaggle, Python 3.12. Tested here with 3.12 (CI) and 3.14 |
| PyTorch + torchaudio 2.x | CPU is enough for Q1, Q3 and the tests. A CUDA GPU is strongly recommended for `q2/train.py` (about 3 min per epoch on a Kaggle GPU) |
| Disk | About 6.5 GB for `train-clean-100` + `test-clean`; 360 MB for wav2vec2 |
| Network | First runs download LibriSpeech (openslr.org), the librosa example clip and the wav2vec2 weights (Hugging Face) |

No FFmpeg or TorchCodec is needed. Audio I/O uses `soundfile` (libsndfile ships with the wheel).

## Install

```bash
git clone https://github.com/kathanCodes/speech-understanding-.git
cd speech-understanding-
python -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 1. PyTorch for your platform (https://pytorch.org/get-started/locally/), e.g. CPU:
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
# 2. Everything else (+ pytest/ruff)
pip install -r requirements-dev.txt          # or: pip install -r b23cm1063/requirements.txt
```

## Run

All scripts expect to be run **from `b23cm1063/`**, because outputs are written relative to it.

```bash
cd b23cm1063
```

### Q1: feature extraction and boundaries (CPU, seconds)

```bash
python q1/mfcc_manual.py          # → q1/manual_mfcc_plot.png
python q1/leakage_snr.py          # → q1/spectral_leakage_windows.png + sidelobe table
python q1/voiced_unvoiced.py      # → q1/voiced_unvoiced.png
python q1/phonetic_mapping.py     # wav2vec2 transcript + boundary RMSE → q1/boundary_rmse.csv (~1 min)
```

### Q2: speaker recognition (GPU recommended)

```bash
python q2/train.py                # downloads train-clean-100 to q1/data/ on first run; 15 epochs
python q2/eval.py                 # EER on the first 200 test-clean utterances
```

Hyperparameters are in `q2/configs/config.yaml`. Set `training.seed` to an integer for a reproducible run. `eval.py` needs the checkpoint in `q2/results/`; the submitted one is included, so evaluation can run without retraining.

### Q3: ethics and privacy

```bash
python q3/audit.py                                  # illustrative charts (as submitted)
python q3/audit.py --speakers q1/data/LibriSpeech/SPEAKERS.TXT   # measured reader-sex chart
python q3/pp_demo.py                                # pitch shift, examples/*.wav, spectrograms
python q3/train_fair.py                             # needs train-clean-100; proxy attribute + injected gap (as submitted)
python q3/train_fair.py --speakers q1/data/LibriSpeech/SPEAKERS.TXT --no-simulated-gap
python q3/evaluation_scripts/fad_proxy.py           # mock chart (as submitted)
python q3/evaluation_scripts/fad_proxy.py --examples   # measured MFCC Fréchet distance
```

> **Re-running overwrites the submitted outputs** in `q1/`, `q2/results/` and `q3/results/`, so commit or copy them first. The opt-in measured modes write to new files (`*_measured.png`, `boundary_rmse.csv`) instead.

### Notebook

`b23cm1063_su.ipynb` is the Kaggle notebook as submitted. Its `%%writefile` cells write the **original** script versions, so running it end to end replaces the updated scripts. To reproduce, use the scripts above.

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `LIBRISPEECH_ROOT` | `q1/data` | Folder that contains (or will receive) `LibriSpeech/<split>/`; reuse an existing download |

## Tests and lint

From the repository root:

```bash
pytest                      # 19 tests, about 5 s
ruff check . && ruff format --check .
```

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ImportError: TorchCodec is required for load_with_torchcodec` | You are running an old script version; the updated scripts use `sulib.data.LibriSpeech` and `soundfile` |
| `RuntimeError: Dataset not found` / slow first run | The 6.3 GB download runs once. Point `LIBRISPEECH_ROOT` at an existing copy |
| `Model checkpoint not found` in `eval.py` | Run from `b23cm1063/`, or train first |
| `UndefinedMetricWarning` from `train.py` | The training-batch ROC has no incorrect predictions at about 99 % training accuracy, so the curve is undefined (see report, Q2-2) |
| `Some weights … newly initialized` from wav2vec2 | Harmless; it concerns unused pre-training heads |
| CUDA out of memory in `train.py` | Lower `training.batch_size` in `config.yaml` |
