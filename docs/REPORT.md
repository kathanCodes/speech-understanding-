# Cepstral Features, Disentangled Speaker Recognition and Fairness Auditing on LibriSpeech: Review and Reproducibility Report

**Project report** · Kathan Zula (B23CM1063) · December 2026
Repository: `kathanCodes/speech-understanding-` · Coursework: Speech Understanding

---

## Abstract

This report reviews a three-part speech-understanding assignment built on LibriSpeech:

- **Q1:** manual MFCC extraction, window leakage, voiced/unvoiced segmentation and wav2vec2 boundary comparison;
- **Q2:** a dual-branch GRU speaker encoder with an orthogonality penalty, evaluated by verification EER;
- **Q3:** a representation audit, pitch-shift obfuscation, a fairness-penalised loss and a Fréchet-distance acceptability check.

The submitted outputs (plots, checkpoint, logs, notebook) are kept unchanged.

**Engineering.** The review found 25 issues. Twelve were engineering defects, and all are fixed:

- the scripts no longer run on current torchaudio, which requires TorchCodec for I/O;
- the model and data code was duplicated across scripts;
- the configuration file was ignored (and disagreed with the run);
- the Fréchet distance used an element-wise square root;
- two READMEs were truncated, and there were no tests or CI.

**Evidence.** Thirteen issues concern what the outputs show. Several reported figures are not produced by the code:

- the Q1 boundary-RMSE table and window SNRs;
- the Q3 WER-by-group chart and representation pie, which use hard-coded values;
- the Q3 FAD scores, which are random statistics plus fixed offsets;
- the Q3 fairness gap, which is injected.

These outputs are now labelled, and opt-in modes compute real values instead. Three measurements resulted:

- **Boundary RMSE:** 102.5 ms over 30 detected boundaries, against the reported ≈ 21 ms over four hand-picked transitions.
- **Window leakage:** peak sidelobe levels of −13.3, −42.7 and −31.5 dB.
- **MFCC Fréchet distance:** computed on the example audio.

The Q2 EER of 0.0851 is a genuine measurement. Its protocol (about four speakers, padding-dependent embeddings) limits what it supports.

## 1. Introduction

### 1.1 Background

The assignment exercises three skills: implementing classic front-ends from first principles, learning speaker representations that ignore nuisance factors, and auditing speech systems for bias, privacy and acceptability. All parts use LibriSpeech (read English audiobooks, CC BY 4.0). Its `SPEAKERS.TXT` documents each reader's sex and subset.

### 1.2 Objectives

1. Inventory each script's function and outputs.
2. Fix the defects without altering the submitted results.
3. Raise the code to industry practice: shared modules, configuration, current dependencies, tests, lint, CI and docs.
4. State plainly which outputs are measurements, and add measured alternatives where they are cheap.

### 1.3 Scope

The submitted PNGs, WAVs, CSV, checkpoint, PDFs and notebook are unchanged. Q1, the Q3 privacy and FAD steps, and the tests were rerun on a scratch copy. Q2 training (6.3 GB, GPU) and `train_fair.py` were not rerun.

## 2. System Overview

### 2.1 Architecture

```mermaid
flowchart TB
  subgraph Q1
    a1[mfcc_manual.py]
    a2[leakage_snr.py]
    a3[voiced_unvoiced.py] --> a4[phonetic_mapping.py<br/>wav2vec2 CTC + boundary RMSE]
  end
  subgraph Q2
    b0[configs/config.yaml] --> b1[train.py] --> b2[(disentangled_model.pth)] --> b3[eval.py<br/>cosine trials → EER]
  end
  subgraph Q3
    c1[audit.py]
    c2[privacymodule.py] --> c3[pp_demo.py] --> c5[fad_proxy.py]
    c4[train_fair.py]
  end
  L[sulib: data · models · metrics · fairness]
  L --- a4
  L --- b1
  L --- b3
  L --- c4
  L --- c5
```

### 2.2 Model (Q2)

40-dim MFCC sequences (torchaudio, 40 mel bands), zero-padded per batch, feed a single-layer GRU (hidden size 128). The final hidden state goes to two ReLU-activated linear heads, each producing a 64-dim embedding: speaker *s* and environment *e*. A linear classifier on *s* predicts one of 300 classes (train-clean-100 has 251 speakers). The loss is L = CE + 0.1 · mean(cos²(s, e)). Training runs 15 epochs with Adam (1e-3) at batch size 64. Verification scores every pair of the first 200 test-clean utterances by the cosine of *s*.

## 3. Features and Current Status

| # | Feature | Status after review |
|---|---------|---------------------|
| F1 | Manual MFCC (pre-emphasis 0.97, Hamming, 512-FFT, 40 mel, DCT-II, 13 coefficients without c0) | Works; tested (correlation with librosa > 0.8) |
| F2 | Window comparison (rectangular, Hamming, Hann) | Works; peak sidelobe levels now computed (−13.3, −42.7, −31.5 dB) |
| F3 | Voiced/unvoiced segmentation | Works; energy threshold (50 % of mean). Refactored into a tested function |
| F4 | wav2vec2 transcription | Works; transcript matches the submitted run |
| F5 | Boundary RMSE (new) | Implemented: 102.5 ms (30 boundaries vs 16 CTC word boundaries) |
| F6 | GRU speaker encoder, orthogonality loss | Works; submitted checkpoint loads strictly; config-driven |
| F7 | Verification EER | Works; vectorised (identical scores); 0.0851 in the submitted run |
| F8 | Representation and WER audit | Illustrative by default; real reader-sex audit via `--speakers` |
| F9 | Pitch-shift obfuscation | Works; regenerated example WAVs match the submitted ones to within 1 LSB |
| F10 | Fairness-penalised loss | Works; tested. Real attribute and no-injection options added |
| F11 | Fréchet distance | Corrected (matrix square root); mock by default, measured with `--examples` |

## 4. Issues Identified and Resolutions

**Engineering defects (fixed).**

| ID | Issue | Resolution |
|----|-------|------------|
| E-1 | On torchaudio ≥ 2.9, `torchaudio.load`/`save` need TorchCodec and FFmpeg. `LIBRISPEECH` loading and `pp_demo.py` crash on a fresh install | `sulib.data.LibriSpeech` decodes FLAC with soundfile (same download, order and tuple); `pp_demo.py` writes PCM-16 WAV with soundfile |
| E-2 | `DisentangledSpeakerNet` and `collate_fn` were duplicated in `train.py`, `eval.py` and `train_fair.py`; `PrivacyTransformer` was duplicated in `pp_demo.py` with a different default | One copy each in `sulib` / `privacymodule.py`; `pp_demo.py` passes `n_steps=6.0` explicitly |
| E-3 | `configs/config.yaml` was never read, and said `epochs: 2`; the run (and logs) used 15 hard-coded | Scripts read the config; the config now matches the run (15) |
| E-4 | Zero-logit padding hack if more than 300 speakers appeared, which would silently corrupt training | Explicit error asking to raise `num_speakers` (never triggered with 251 speakers) |
| E-5 | A missing checkpoint in `eval.py` only printed a warning, then evaluated random weights | Exits with a clear message |
| E-6 | The Fréchet distance used `np.sqrt` (element-wise) instead of the matrix square root | `scipy.linalg.sqrtm`. Identical for the submitted identity-covariance mock, correct in general (test) |
| E-7 | O(n²) Python loop of `cosine_similarity` calls (19,900 for 200 utterances) | One matrix product, same pair order and values (test) |
| E-8 | The MFCC transform was rebuilt for every batch | Built once (same parameters) |
| E-9 | `bin` shadowed the built-in; unseeded training; no non-interactive backend | Renamed; optional `training.seed`; `matplotlib.use("Agg")` |
| E-10 | Root README held only the repository name; the submission README and Q2 README ended inside unclosed code blocks; the README listed a `review.pdf` that is not in the repository | New root README, SETUP and this report; both READMEs completed; `review.pdf` marked as not included |
| E-11 | No tests, lint or CI | 19 pytest tests, Ruff, GitHub Actions (CPU PyTorch) |
| E-12 | `torch.load` without `weights_only` (arbitrary code execution from untrusted checkpoints) | `weights_only=True` |

**Evaluation and evidence issues (documented, outputs kept).**

| ID | Output as reported | What the code actually does | Change made |
|----|--------------------|-----------------------------|-------------|
| Q1-1 | Window "SNR" of 32.75 / 38.98 / 39.85 dB (q1_report.pdf §3) | `leakage_snr.py` only plots the windows in the time domain; no SNR is computed | Script prints peak sidelobe levels, a standard leakage measure that matches the textbook values |
| Q1-2 | "25 ms (400-sample) frames" for the MFCC engine | `manual_mfcc` frames are `n_fft` = 512 samples (32 ms); `voiced_unvoiced.py` loads at 22.05 kHz, not 16 kHz | Documented in docstrings |
| Q1-3 | "Cepstral proxy" voicing detection with quefrency peaks | Threshold on summed spectral magnitude only; no cepstrum is computed | Docstring states it is an energy detector |
| Q1-4 | Boundary RMSE ≈ 21.2 ms from a four-row table | `phonetic_mapping.py` printed only the transcript ("RMSE logic … would be integrated here") | Implemented: CTC word spans vs voicing boundaries → **102.5 ms** over 30 boundaries in the first 3 s; written to `boundary_rmse.csv` |
| Q2-1 | "Speaker recognition accuracy" of 99.1 % | Accuracy on the training stream; there is no held-out identification split | Docstring; the report presents it as training accuracy |
| Q2-2 | "Training batch verification ROC" | ROC of max-softmax confidence for correct vs incorrect argmax on one training batch. At about 99 % accuracy the batch can have no negatives, and the run logged `UndefinedMetricWarning` | Docstring and troubleshooting entry |
| Q2-3 | Speaker embeddings | Padded sequences are not packed, so the GRU state includes trailing zero frames and an utterance's embedding depends on its batch-mates | Documented in `models.py`; fixing it requires retraining |
| Q2-4 | EER 0.0851 on test-clean | Trials over the first 200 utterances. test-clean is sorted by speaker, so these cover only about four speakers, giving few non-target speaker pairs | `eval.py` now prints utterances, speakers and target/non-target trial counts |
| Q2-5 | "Environment-agnostic" disentanglement | LibriSpeech clean has no environment labels or variation, and the environment head gets no supervision. Two ReLU vectors can be made orthogonal by using disjoint dimensions, so a near-zero penalty (below 1e-7 from epoch 8) does not imply disentanglement | Discussed here; roadmap |
| Q3-1 | Gender pie (60/35/5) and WER-by-group bars (28.5/24.2/15.6/12.1 %) | Both are hard-coded in `audit.py`. LibriSpeech does document sex for every reader, and age is not available | Labelled "illustrative" in code and console; `--speakers` gives the measured distribution |
| Q3-2 | "Fairness loss on a real audio batch" | Untrained GRU and classifier; the attribute is `speaker_id % 2`; the gap is injected by multiplying one group's logits by 0.3 | Documented; `--speakers` (real sex) and `--no-simulated-gap` options |
| Q3-3 | "FAD below the toxicity threshold" | Means are `np.random.rand` with identity covariances, the bars add +1.2 and +0.5, and the threshold of 3.0 is arbitrary. No audio is used | Labelled as mock; `--examples` measures MFCC-distribution Fréchet distance on the example WAVs |
| Q3-4 | Obfuscation "masks biometric identity" | A fixed +6-semitone shift is invertible, and no speaker-verification test was run | Documented in `privacymodule.py` |

## 5. Industry Expectations and Improvements Implemented

| Expectation | Before | After |
|-------------|--------|-------|
| Runs on current dependencies | Fails on torchaudio ≥ 2.9 without FFmpeg | soundfile I/O; tested on torch 2.16 / torchaudio 2.11 |
| Single source of truth | Model, collate and transformer copied 2–3× | `sulib` package plus `privacymodule.py` |
| Configuration | YAML ignored and inconsistent | YAML drives training and evaluation; `LIBRISPEECH_ROOT` override |
| Safe deserialisation | `torch.load` default | `weights_only=True` |
| Honest outputs | Illustrative values presented as results | Labelled in code and console; measured modes write separate files |
| Testing | None | 19 tests, including strict checkpoint load and parity with the original trial loop |
| CI | None | Ruff + pytest + script smoke tests on GitHub Actions |
| Documentation | One-line root README, truncated READMEs | README, SETUP, REPORT; submission READMEs completed |
| Dependency hygiene | Unversioned list, missing `tqdm`/`soundfile`/`pyyaml` | Minimum versions and complete list; dev requirements separate |

## 6. Testing and Evaluation

### 6.1 Method

The unit tests use deterministic synthetic inputs:

- a 220 Hz tone with silent gaps for voicing;
- white noise for the MFCC comparison;
- windows with known sidelobe levels;
- a generated three-utterance LibriSpeech-format mini-corpus, as FLAC files with transcripts.

The submitted checkpoint is loaded with `strict=True`. Vectorised trials are compared against the original nested loop. To check the scripts end to end, they were run on a scratch copy of `b23cm1063/`, and the regenerated example WAVs were compared sample-by-sample with the submitted ones.

### 6.2 Coverage

| Area | Tests |
|------|-------|
| Q1 | mel filterbank; manual MFCC (shape, librosa correlation); sidelobe levels (×3); voicing on a tone (mask and boundaries); boundary RMSE; CTC word spans (8) |
| Q2 | checkpoint strict load and output shapes; orthogonality loss extremes; trials vs loop; EER; `SPEAKERS.TXT` parsing; soundfile LibriSpeech reader and MFCC collate (6) |
| Q3 | fairness loss (no disparity and disparity); Fréchet distance (identity, 1-D closed form, matrix vs element-wise); pitch shift shape; measured audit counts (5) |

### 6.3 Results

- `pytest`: 19 passed in 4.9 s (Python 3.14, torch 2.16 CPU). `ruff check` and `ruff format --check` are clean.
- **Q1 rerun.** All four scripts complete. Sidelobe levels for 551-sample windows: rectangular −13.3 dB, Hamming −42.7 dB, Hann −31.5 dB. The wav2vec2 transcript is identical to the submitted one. Boundary RMSE is **102.5 ms**: 30 energy-detector boundaries against 16 CTC word boundaries in the first 3 s, with errors from 1 ms to 280 ms. The large errors occur where the energy detector splits words at stop closures; word-level CTC spans cannot represent these.
- **Q3 rerun.** `pp_demo.py` regenerates `original.wav` and `obfuscated.wav` with a maximum difference of 3.05 × 10⁻⁵ (one 16-bit step). The measured MFCC Fréchet distance is 5,300 (original vs obfuscated, same words), against 26,741 between the two halves of the original (different words). The measure is dominated by phonetic content and energy (c0) on 2.5 s clips, so it cannot serve as an acceptability test. This supports using a proper FAD over many clips.
- **Q2 (submitted run, not rerun).** Training accuracy rose from 0.4 % to 99.1 % over 15 epochs; the orthogonality loss fell below 1e-7 from epoch 8; test EER is 0.0851.

## 7. Deployment

Not deployed, by design. The deliverables are offline experiments, so there is no request/response workload to host. Q2 needs a 6.3 GB dataset and GPU time, which free Vercel or Render tiers cannot provide. A demo would only make sense for the privacy transform (upload a clip, return the pitch-shifted audio). That would suit a free Hugging Face Space, but it is not part of the assignment.

## 8. Limitations and Future Work

1. **Verification protocol.** Use the full test-clean (40 speakers) with balanced target and non-target trials, or the VoxCeleb1-O list, and report EER with confidence intervals.
2. **Sequence handling.** Use `pack_padded_sequence` (or masked mean pooling) and retrain, so embeddings do not depend on batch composition.
3. **Disentanglement.** Add controlled nuisance variation (MUSAN noise, room impulse responses) with environment labels or an adversarial gradient-reversal head. Measure leakage with probing classifiers rather than the orthogonality term.
4. **Audit.** Compute WER per documented sex (and per accent where available) with a fixed ASR model. Report counts of both speakers and hours.
5. **Privacy.** Test obfuscation against an ECAPA speaker-verification model (linkability), and measure utility by ASR WER on shifted speech.
6. **Acceptability.** Compute FAD with VGGish/PANN embeddings over at least 100 clips.
7. **Submitted PDFs.** The figures listed in §4 (Q1-1, Q1-4, Q3-1–Q3-3) should be revised if the reports are reused, because this code does not produce them.

## References

1. V. Panayotov, G. Chen, D. Povey, S. Khudanpur, "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books," *ICASSP*, 2015.
2. S. Davis, P. Mermelstein, "Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences," *IEEE Trans. ASSP*, 28(4), 1980.
3. F. J. Harris, "On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform," *Proc. IEEE*, 66(1), 1978.
4. A. Baevski, H. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations," *NeurIPS*, 2020.
5. A. Graves et al., "Connectionist Temporal Classification," *ICML*, 2006.
6. Y. Ganin, V. Lempitsky, "Unsupervised Domain Adaptation by Backpropagation," *ICML*, 2015 (gradient reversal).
7. K. Kilgour, M. Zuluaga, D. Roblek, M. Sharifi, "Fréchet Audio Distance: A Reference-Free Metric for Evaluating Music Enhancement Algorithms," *Interspeech*, 2019.
8. A. Koenecke et al., "Racial Disparities in Automated Speech Recognition," *PNAS*, 117(14), 2020.
9. N. Tomashenko et al., "The VoicePrivacy 2020 Challenge: Results and Findings," *Computer Speech & Language*, 74, 2022.
10. A. Nagrani, J. S. Chung, A. Zisserman, "VoxCeleb: A Large-Scale Speaker Identification Dataset," *Interspeech*, 2017.
