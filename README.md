# ECG Classification: Supervised Baselines, Representation Learning and Transfer

Heartbeat classification on two ECG datasets, comparing classical machine learning, deep architectures trained from scratch, and three transfer-learning strategies from a larger source dataset.

**Headline result:** a tuned Random Forest on engineered features (97.6% accuracy) beat every deep model trained from scratch on the target task. Only transfer learning from a pretrained encoder did better, reaching 98.1%.

## Problem

Myocardial infarction detection from single-heartbeat ECG segments has two awkward properties: classes are imbalanced, and the labelled target dataset is small. MIT-BIH is larger and multi-class; PTB-DB is smaller and binary. That makes the pair a natural test of whether representations learned on the larger dataset transfer to the smaller one, and whether deep models are worth their cost at this data scale.

## Data

| Dataset | Task | Classes | Train | Test |
|---|---|---|---|---|
| PTB Diagnostic ECG | Binary: healthy vs. myocardial infarction | 2 | 11,641 | 2,911 |
| MIT-BIH Arrhythmia | Multi-class beat classification | 5 | — | — |

PTB is drawn from 549 records across 290 subjects, lead II only. Each sample is a 187-point heartbeat segment.

PTB class distribution is skewed roughly 2.6:1 toward myocardial infarction (8,404 vs. 3,237 in train). SMOTE was applied to the training set only, bringing the healthy class up to 8,404.

The CSVs are not tracked here. Download from [ECG Heartbeat Categorization](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) and place in `./data/` as `ptbdb_train.csv`, `ptbdb_test.csv`, `mitbh_train.csv`, `mitbh_test.csv`.

## Part 1 — Supervised learning on PTB-DB

Classical models were tuned with `GridSearchCV` and 5-fold cross-validation, first on raw series and then with features extracted using `tsfresh` (mean, standard deviation, variance, 75th percentile, sample entropy). Deep models were trained from scratch.

| Model | Precision | Recall | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| **Random Forest + tsfresh features** | **97.6** | **97.6** | **97.6** | **97.0** |
| Random Forest (raw) | 96.8 | 96.8 | 96.8 | 96.2 |
| SVM + tsfresh features | 95.9 | 95.8 | 95.8 | 95.7 |
| Vanilla CNN | 95.6 | 95.3 | 95.3 | 95.4 |
| Residual CNN | 95.2 | 95.2 | 95.2 | 93.8 |
| SVM (raw, RBF kernel) | 94.7 | 94.3 | 94.3 | 94.6 |
| LSTM (bidirectional) | 88.3 | 85.6 | 85.6 | 87.4 |
| LSTM (unidirectional) | 72.0 | 72.7 | 72.7 | 64.6 |
| Transformer | 55.6 | 64.4 | 64.4 | 46.7 |

Three things stand out.

**Classical methods won.** Random Forest on engineered features beat every deep architecture trained from scratch. At roughly 11k training samples on a task with fairly local signal structure, the deep models had no data advantage to exploit.

**Feature engineering helped both classical models**, lifting Random Forest from 96.8 to 97.6 and SVM from 94.3 to 95.8. Notably, skewness, kurtosis, FFT coefficients and absolute energy did *not* help.

**The transformer failed.** At 46.7% balanced accuracy it was close to chance despite 64.4% raw accuracy, meaning it was largely predicting the majority class. The gap between those two numbers is the whole story, and it is why balanced accuracy is reported throughout.

Residual blocks also gave no benefit over a vanilla CNN, which is consistent with the signal patterns being simple enough not to need the extra depth.

## Part 2 — Representation learning and transfer

Two encoders were pretrained on MIT-BIH and then transferred to the PTB task.

- **Encoder Q1** — supervised: the vanilla CNN trained on MIT-BIH 5-class classification, encoder retained.
- **Encoder Q2** — self-supervised: a 1D convolutional autoencoder trained on MIT-BIH with early stopping on validation loss.

### Source task: MIT-BIH, 5-class

Supervised CNN (Q1):

| | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| Class 0 | 96.3 | 98.8 | 97.5 | 98.8 |
| Class 1 | 70.3 | 78.4 | 74.1 | 78.4 |
| Class 2 | 96.3 | 92.3 | 94.3 | 92.3 |
| Class 3 | 77.4 | 80.2 | 78.8 | 80.2 |
| Class 4 | 99.3 | 69.3 | 81.6 | 69.3 |
| **All classes** | **95.7** | **95.5** | **95.4** | **95.5** |

Class 4 is the clearest failure: 99.3% precision against 69.3% recall, so the model is confident when it fires but misses nearly a third of those beats. Classes 1 and 3, the smallest, are weakest overall.

Random Forest trained on the **autoencoder's** representations (Q2) reached **97.1%** on the same task, above the supervised CNN's 95.5%, with per-class F1 improving on four of five classes.

### Target task: transfer to PTB-DB

Three fine-tuning strategies, each applied to both encoders:

- **A** — freeze the encoder, train the output layer only
- **B** — train the entire model
- **C** — train the output layer first, then unfreeze and train the whole network

| Strategy | Encoder | Precision | Recall | Accuracy | Balanced accuracy |
|---|---|---|---|---|---|
| **C (two-stage)** | **Q1 supervised** | **98.1** | **98.1** | **98.1** | 97.1 |
| C (two-stage) | Q2 autoencoder | 98.0 | 97.9 | 97.9 | **98.0** |
| B (full fine-tune) | Q1 supervised | 97.4 | 97.4 | 97.4 | 96.7 |
| B (full fine-tune) | Q2 autoencoder | 97.3 | 97.3 | 97.3 | 97.1 |
| Random Forest on frozen features | Q2 autoencoder | 93.7 | 93.7 | 93.7 | 91.1 |
| Random Forest on frozen features | Q1 supervised | 79.6 | 80.4 | 80.4 | 69.6 |
| A (frozen, head only) | Q2 autoencoder | 78.0 | 78.1 | 78.1 | 72.5 |
| A (frozen, head only) | Q1 supervised | 69.0 | 72.9 | 72.9 | 53.5 |

## What the results showed

**Two-stage fine-tuning was the best strategy, consistently.** Approach C beat full fine-tuning for both encoders. Training the head first lets it align to the pretrained features before the encoder is allowed to move, which appears to prevent the encoder being disrupted early in training.

**Freezing the encoder failed badly.** Approach A with the supervised encoder collapsed to 53.5% balanced accuracy, effectively predicting the majority class, despite 72.9% raw accuracy. MIT-BIH's 5-class arrhythmia features do not linearly separate PTB's binary infarction task without adaptation.

**The self-supervised encoder transferred better than the supervised one, until full fine-tuning erased the difference.** With frozen features the autoencoder representations were far stronger (93.7% vs. 79.6% with Random Forest; 78.1% vs. 72.9% under Approach A). After full fine-tuning both converged to roughly 98%. The supervised encoder had specialised to its source labels; the autoencoder's reconstruction objective kept more general structure.

This cuts against the t-SNE visualisations, where the supervised encoder's MIT-BIH clusters looked cleaner. Visual cluster separation on the source task did not predict transfer quality on the target task.

**Transfer learning beat the best classical model, but not by much:** 98.1% against 97.6% for Random Forest with engineered features. Worth weighing against the pretraining cost.

Kolmogorov-Smirnov tests across all class pairs returned p-values near zero for both encoders, confirming the representations of different classes are not identically distributed, and likewise for the two datasets against each other.

## Limitations

**No patient-level split.** PTB's 549 records come from 290 subjects, and the provided split is by segment, not by patient. Heartbeats from the same individual almost certainly appear in both train and test, so these numbers are optimistic relative to performance on an unseen patient. This is the most serious caveat here and it applies to every result above.

**Single train/test split for deep models.** Cross-validation was used for the classical models via `GridSearchCV`, but the deep architectures were evaluated on one split, so differences of under a point are not meaningful.

**The transformer was probably undertrained** rather than fundamentally unsuited. With a small model, limited epochs and no learning-rate schedule, its result says more about the training budget than about the architecture.

**SMOTE interacts with the segment-level split.** Synthetic minority samples are interpolated from training beats that may share patients with test beats, which compounds the leakage concern above.

## Repository

```
Task1.ipynb        Supervised baselines on PTB-DB
Task2.ipynb        Representation learning and transfer to PTB-DB
final_report.pdf   Full write-up, figures and discussion
requirements.txt   Dependencies
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `Task1.ipynb` first; `Task2.ipynb` loads the encoder weights it produces.

---

Course project, Machine Learning for Health Care, ETH Zürich, Spring 2024.
