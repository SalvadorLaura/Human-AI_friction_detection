# Human-AI Friction Detection – Master's Thesis Project

## Overview

This thesis project develops an experimental system to detect and analyze friction points in human-AI interactions. The goal is to identify patterns where communication breaks down between users and language model-based systems.

**Repository Status:** Research Phase (Experimental)  
**Language:** Python | Jupyter Notebooks  
**Framework:** PyTorch, Transformers (HuggingFace)

---

## Dataset Summary

| Metric | Value |
|---|---|
| Total conversations | 12,093 |
| Class 0 – No friction | 7,812 (64.6%) |
| Class 1 – Mild friction | 4,203 (34.7%) |
| Class 2 – High friction | 78 (0.6%) |
| Train / Val / Test split | 70% / 15% / 15% (stratified) |

---

## Model Descriptions

### Family A: Supervised 3-Class Classification
- Model: Multinomial Logistic Regression with class weights
- Training: All 3 classes (0, 1, 2)
- Tunable parameter: `w2` (class weight for Class 2)

### Family B: Autoencoder + Out-of-Distribution Detection
- Encoder: 768 → 256 → 128 (DeBERTa embeddings)
- Training: Classes 0 & 1 only (normal interactions)
- Inference: Reconstruction error threshold detects Class 2 as anomalies
- Tunable parameter: `q` (quantile for threshold calibration)

---

## Repository Structure

```
Human-AI_friction_detection/
│
├── CORE PIPELINE
│   ├── 260220_main_pipeline_v2.py        Main entry point
│   ├── data_preprocessing.py             Data normalization
│   ├── data_factory.py                   Data utilities
│   ├── dataset_splitter.py               Train/Val/Test splitting
│   ├── friction_model.py                 Model classes
│   └── utils/                            Helper functions
│
├── DATASETS
│   ├── dataset_final_tfm.jsonl           Final merged dataset
│   ├── train_dataset.jsonl               Training set (70%)
│   ├── val_dataset.jsonl                 Validation set (15%)
│   ├── test_dataset.jsonl                Test set (15%)
│   ├── config.json                       Pipeline configuration
│   └── emowoz-dialmage.json              Raw source data
│
├── RESULTS & METRICS
│   ├── results_multiclass.csv            Main results (all models)
│   ├── results_binary.csv                Binary classification results
│   ├── results_table_clean.csv           Cleaned results table
│   ├── metrics_summary_all_runs.csv      Experiment summary
│   └── results/                          Detailed artifacts
│
├── CORE NOTEBOOKS (Analysis Pipeline)
│   ├── USED_1_Normalizador_conv_completa.ipynb          Normalize conversations
│   ├── USED_2_Split_train_eval.ipynb                    Create splits
│   ├── USED_3_Statistics_and_balanced_split.ipynb       Class statistics
│   ├── USED_4_Generar_eval_blind.ipynb                  Blind evaluation
│   ├── USED_5_comparación_eval_con_blind.ipynb          Compare evaluations
│   ├── USED_6_Eval_blindv2.ipynb                        Extended evaluation
│   └── USED_7_Cross_encoderv2.ipynb                     Full model training
│
├── DOCUMENTATION
│   ├── README.md                         This file
│   ├── REPRODUCIBILITY.md                Step-by-step reproduction guide
│   └── 00_REPOSITORY_GUIDE.md            Quick reference
│
└── ARCHIVE
    ├── archive/notebooks_exploratory/    Exploratory analyses (EXPL_*.ipynb)
    ├── archive/legacy_scripts/           Older pipeline versions
    └── archive/README.md                 Archive contents description
```

---

## Quick Start

### Prerequisites

```
Python 3.8+, PyTorch, Transformers, scikit-learn, pandas
```

### Installation

```bash
git clone https://github.com/SalvadorLaura/Human-AI_friction_detection.git
cd Human-AI_friction_detection
pip install -r requirements.txt
```

### Run the Main Pipeline

```bash
python 260220_main_pipeline_v2.py \
    --train train_dataset.jsonl \
    --val val_dataset.jsonl \
    --test test_dataset.jsonl \
    --model-name microsoft/deberta-v3-base \
    --max-length 256 \
    --batch-size 8 \
    --ae-epochs 3 \
    --ae-hidden 256 \
    --ae-latent 128
```

For detailed reproduction instructions, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

---

## Results Overview

| Model | Accuracy | Macro F1 | Class 2 Recall |
|---|---:|---:|---:|
| Family A (w2=13) | 60.1% | 0.442 | 14.3% |
| Family B (q=0.99) | 61.6% | 0.379 | 82.3% |

- **Family A** provides balanced performance across all classes but struggles with the rare Class 2.
- **Family B** achieves strong anomaly detection for Class 2, trading off overall accuracy.

See `results_multiclass.csv` for complete metrics across all configurations.

---

## Documentation

- **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** — Complete reproduction guide
- **[00_REPOSITORY_GUIDE.md](00_REPOSITORY_GUIDE.md)** — Quick start reference
- **[archive/README.md](archive/README.md)** — Context on archived work

---

## Notes

This repository supports an academic master's thesis and reflects the iterative research process, including approaches explored and subsequently discarded. It is not intended as a closed software project.

**Last Updated:** April 2026 | **Status:** Research Phase – Experimental
