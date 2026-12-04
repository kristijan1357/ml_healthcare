# ECG Arrhythmia Classification with Transfer Learning

Supervised deep learning for heartbeat classification on two ECG datasets, comparing architectures trained from scratch against transfer and representation learning from a larger source dataset.

## Problem

ECG arrhythmia detection is a sequence classification problem with two properties that make it awkward: classes are heavily imbalanced (normal beats dominate), and labelled clinical data is scarce. MIT-BIH is comparatively large and multi-class; PTB-DB is smaller and binary. That makes the pair a natural test of whether representations learned on the larger dataset transfer to the smaller one.

## Data

| Dataset | Task | Classes | Samples |
|---|---|---|---|
| MIT-BIH Arrhythmia | Multi-class beat classification | 5 | «n_train / n_test» |
| PTB Diagnostic ECG | Binary (normal vs. abnormal) | 2 | «n_train / n_test» |

Both are preprocessed single-heartbeat segments, 187 timesteps, sampled at 125 Hz.

The CSVs are not tracked in this repository. Download them from [Kaggle's ECG Heartbeat Categorization](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (originally from PhysioNet) and place them in `./data/`:

```
data/
├── mitbh_train.csv
├── mitbh_test.csv
├── ptbdb_train.csv
└── ptbdb_test.csv
```

## Approach

**Task 1 — supervised baselines on MIT-BIH.** «List the architectures you compared, e.g. a classical baseline (logistic regression / gradient boosting on raw or engineered features), a 1D CNN, a recurrent model (LSTM/GRU), and a residual CNN.» Each was evaluated on the held-out test split.

**Task 2 — transfer and representation learning on PTB-DB.** Three strategies compared against training from scratch:

1. «Fine-tuning the full MIT-BIH-pretrained network»
2. «Freezing the encoder and training a new classification head»
3. «Using the frozen encoder as a feature extractor for a separate classifier»

«Note the loss, optimiser, and how you handled class imbalance — weighted loss, resampling, or neither.»

## Results

### MIT-BIH (multi-class)

| Model | Accuracy | Macro F1 | AUROC |
|---|---|---|---|
| «Baseline» | | | |
| «CNN» | | | |
| «RNN» | | | |
| «Residual CNN» | | | |

### PTB-DB (binary)

| Approach | Accuracy | F1 | AUROC | AUPRC |
|---|---|---|---|---|
| From scratch | | | | |
| «Fine-tuned» | | | | |
| «Frozen encoder + head» | | | | |
| «Feature extraction» | | | | |

## What the results showed

«Two or three sentences on the actual findings. The interesting questions to answer here:»

- «Did transfer learning beat training from scratch on PTB-DB, and by how much?»
- «Which classes were hardest on MIT-BIH, and does the macro F1 differ much from accuracy because of imbalance?»
- «Did freezing the encoder help or hurt compared with full fine-tuning?»

## Limitations

«Worth stating honestly. Candidates: single train/test split rather than cross-validation; no patient-level split, so beats from the same patient may appear in both train and test; minority-class performance; no calibration analysis.»

## Repository

```
Task1.ipynb        Supervised architectures on MIT-BIH
Task2.ipynb        Transfer and representation learning on PTB-DB
final_report.pdf   Full write-up with methodology and discussion
requirements.txt   Dependencies
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook
```

Run `Task1.ipynb` first — `Task2.ipynb` loads the model weights it produces.

---

Coursework project, Machine Learning for Health Care, ETH Zürich, Spring 2024.
