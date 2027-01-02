# Speech Understanding: Cepstral Features, Disentangled Speaker Recognition and Fairness Auditing

[![CI](https://github.com/kathanCodes/speech-understanding-/actions/workflows/ci.yml/badge.svg)](https://github.com/kathanCodes/speech-understanding-/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.14-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Coursework](https://img.shields.io/badge/type-coursework-6c757d)

Speech Understanding assignment by Kathan Zula (B23CM1063), on LibriSpeech. It has three questions:

- **Q1: Hand-written signal processing.** MFCCs, window leakage, voiced/unvoiced segmentation and wav2vec2 boundary comparison.
- **Q2: Speaker recognition.** A dual-branch GRU speaker encoder with an orthogonality penalty, evaluated by speaker-verification EER.
- **Q3: Ethics.** A representation and performance audit, pitch-shift voice obfuscation, a fairness-penalised loss and a Fréchet-distance check.

> **About this repository.** [`b23cm1063/`](b23cm1063/) and [`b23cm1063_su.ipynb`](b23cm1063_su.ipynb) are the submission. Every **result, plot, checkpoint and notebook output is kept as submitted**. The code was refactored to share one tested library (`b23cm1063/sulib`), to run on current PyTorch/torchaudio, and to label clearly which outputs are measured and which are illustrative. Where an output was illustrative, an opt-in measured mode now exists. [docs/REPORT.md](docs/REPORT.md) covers the details.

## Features

| Q | Script | What it does | Output |
|---|--------|--------------|--------|
| 1 | `q1/mfcc_manual.py` | MFCCs from scratch: pre-emphasis, Hamming, power spectrum, 40 mel filters, log, DCT-II | `manual_mfcc_plot.png` |
| 1 | `q1/leakage_snr.py` | Rectangular, Hamming and Hann windows; peak sidelobe levels (−13.3 / −42.7 / −31.5 dB) | `spectral_leakage_windows.png` |
| 1 | `q1/voiced_unvoiced.py` | Energy-threshold voiced/unvoiced segmentation | `voiced_unvoiced.png` |
| 1 | `q1/phonetic_mapping.py` | wav2vec2-base-960h CTC transcription; boundary RMSE vs the voicing detector (**new**) | `boundary_rmse.csv` |
| 2 | `q2/train.py` | GRU(40→128), speaker and environment heads (64-d), 300-way classifier, CE + 0.1 × orthogonality, 15 epochs on train-clean-100 | checkpoint, logs, t-SNE, ROC |
| 2 | `q2/eval.py` | Cosine-scored verification trials on test-clean → EER **0.0851** (submitted run) | `evaluation_eer_curve.png` |
| 3 | `q3/audit.py` | Representation and WER-by-group charts (illustrative); `--speakers` measures reader sex from `SPEAKERS.TXT` | pie and bar charts |
| 3 | `q3/pp_demo.py`, `privacymodule.py` | +6-semitone pitch shift; spectrogram comparison and example WAVs | `spectrogram_comparison.png`, `examples/*.wav` |
| 3 | `q3/train_fair.py` | `CE + λ·(max group CE − min group CE)` on one batch; `--speakers` and `--no-simulated-gap` options | violin plot |
| 3 | `q3/evaluation_scripts/fad_proxy.py` | Fréchet distance (matrix square root); mock by default, `--examples` measures MFCC distributions | bar chart |

## Tech stack

Python · PyTorch · torchaudio · Hugging Face Transformers (wav2vec2) · librosa · soundfile · NumPy · SciPy · scikit-learn · pandas · matplotlib/seaborn · PyYAML · pytest · Ruff · GitHub Actions

## Architecture

```mermaid
flowchart LR
  subgraph data [Data]
    LS[(LibriSpeech<br/>train-clean-100 / test-clean)]
    EX[librosa.ex libri1]
  end
  subgraph sulib [b23cm1063/sulib]
    D[data.py<br/>soundfile LibriSpeech, MFCC collate, SPEAKERS.TXT]
    M[models.py<br/>DisentangledSpeakerNet, orthogonality loss]
    X[metrics.py<br/>EER, trials, Fréchet, sidelobes, boundary RMSE, CTC spans]
    F[fairness.py]
  end
  EX --> Q1[Q1 scripts] --> X
  LS --> D --> Q2T[q2/train.py] --> CK[(disentangled_model.pth)] --> Q2E[q2/eval.py]
  M --> Q2T
  X --> Q2E
  D --> Q3F[q3/train_fair.py] --> F
  EX --> Q3P[q3/pp_demo.py] --> Q3D[fad_proxy.py]
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -r requirements-dev.txt
pytest                                   # 19 tests

cd b23cm1063
python q1/leakage_snr.py                 # seconds; no dataset needed
python q1/phonetic_mapping.py            # downloads wav2vec2 (~360 MB)
python q2/train.py                       # downloads train-clean-100 (6.3 GB); GPU recommended
```

[SETUP.md](SETUP.md) covers every script, its runtime, the options and troubleshooting.

## Project structure

```
.
├── b23cm1063/                    # submission (run scripts from here)
│   ├── sulib/                    # shared library: data, models, metrics, fairness
│   ├── q1/  *.py, plots, q1_report.pdf
│   ├── q2/  train.py, eval.py, common.py, configs/config.yaml, results/
│   ├── q3/  audit.py, pp_demo.py, privacymodule.py, train_fair.py, evaluation_scripts/, examples/, results/, q3_report.pdf
│   ├── requirements.txt
│   └── README.md
├── b23cm1063_su.ipynb            # Kaggle notebook as run (outputs kept)
├── tests/                        # pytest suite
├── docs/REPORT.md                # academic review report
├── SETUP.md
├── requirements-dev.txt · pyproject.toml (pytest + Ruff)
└── .github/workflows/ci.yml
```

## Testing

19 pytest tests cover:

- the manual MFCC (shape, and correlation with librosa > 0.8)
- the mel filterbank, plus window sidelobe levels against textbook values
- voiced/unvoiced detection on a synthetic tone, boundary RMSE and CTC word spans
- strict loading of the **submitted checkpoint**
- the orthogonality loss, the vectorised verification trials (identical to the original loop) and EER
- `SPEAKERS.TXT` parsing, and the soundfile-backed LibriSpeech reader on a generated mini-corpus
- the fairness loss, the Fréchet distance (closed form; differs from the element-wise version) and the pitch-shift transformer

CI runs Ruff, the tests and two script smoke runs on CPU PyTorch. Running the scripts again on a scratch copy regenerates the submitted Q3 example WAVs to within one 16-bit LSB.

## Deployment

Not deployed. These are offline experiment scripts, not a service. Training needs the 6.3 GB LibriSpeech split and, in practice, a GPU, and nothing here benefits from a web front-end. [docs/REPORT.md §7](docs/REPORT.md#7-deployment) explains further.

## Roadmap

- Score verification on the official LibriSpeech/VoxCeleb trial lists, or on balanced trials over all 40 test-clean speakers.
- Pack padded sequences in the GRU, and add real environment variation (noise/reverb augmentation) so "disentanglement" can be measured.
- Run an ASR model per speaker group to replace the illustrative WER chart with measured values.
- Compute FAD with VGGish/PANN embeddings over many clips, and measure obfuscation with a speaker-verification attack.

## Documentation

- [SETUP.md](SETUP.md): how to run each part
- [docs/REPORT.md](docs/REPORT.md) ([PDF](docs/REPORT.pdf)): features, issues and resolutions, industry expectations, testing, limitations
- Submission: [b23cm1063/README.md](b23cm1063/README.md), [Q2 README](b23cm1063/q2/q2_readme.md), [q1_report.pdf](b23cm1063/q1/q1_report.pdf), [q3_report.pdf](b23cm1063/q3/q3_report.pdf)

## Licence and data

This is university coursework; no open-source licence is granted. LibriSpeech is © its contributors and distributed under CC BY 4.0 (openslr.org/12). The example audio is derived from LibriSpeech utterance 5703-47212-0000. wav2vec2-base-960h is © Meta AI and licensed under Apache-2.0.

## Author

Kathan Zula (B23CM1063) · GitHub [@kathanCodes](https://github.com/kathanCodes)
