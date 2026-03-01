# Repository Guide

## Purpose
This repository contains the complete work for a Master's thesis on friction detection in human-AI conversations. The code, notebooks, and data files are kept in their original state to preserve the workflow and decisions made during the research.

## Main Entrypoint
**File:** 260220_main_pipeline_v2.py  
**Run:** python 260220_main_pipeline_v2.py --train train_dataset.jsonl --val val_dataset.jsonl --test test_dataset.jsonl --outdir experiments  
**What it does:** Executes two families of experiments (supervised logistic regression and autoencoder-based out-of-distribution detection) on the friction classification task, sweeping through parameter grids and producing summary reports.

## Python Scripts

**Used by entrypoint: YES**
- 260220_main_pipeline_v2.py - Main analysis pipeline (v2)

**Used by entrypoint: NO**
- main_pipeline.py (legacy)
- data_preprocessing.py (supporting module)
- data_factory.py (supporting module)
- dataset_splitter.py (supporting module)
- friction_model.py (supporting module)
- run_experiment.py (legacy)
- grid_search.py (legacy)
- scripts/run_binary_ae.py (exploratory)
- utils/json_utils.py (utility module)
- utils/__init__.py (utility module)

## Notebooks

**USED_* prefix (core pipeline):**  
Seven notebooks forming the main analysis workflow: data normalization, train/val/test splitting, statistics, evaluation generation, and model experiments. These support the thesis results.

**EXPL_* prefix (exploratory work):**  
Six notebooks containing intermediate analysis, alternative approaches, and diagnostic checks performed during research iteration.

**Archived_Discarded/ (discarded experiments):**  
Three notebooks from approaches that were tested and not used in final analysis, preserved for transparency.

## Data and Config Files

**RAW:**
- 2512056 emo_woz_normalized_v3 (1).jsonl
- 260208_synthetic_norm_conv.jsonl

**SPLIT (train/val/test):**
- train_dataset.jsonl
- val_dataset.jsonl
- test_dataset.jsonl

**CONFIG:**
- config.json
- emowoz-dialmage.json

**RUBRICS:**
- 260122_rubrics_all.json

**OTHER:**
- dataset_final_tfm.jsonl
- threshold (extensionless file)

## Important Note
Do NOT move or rename files. The code uses relative paths and assumes execution from the repository root. Moving files may break imports and path references.