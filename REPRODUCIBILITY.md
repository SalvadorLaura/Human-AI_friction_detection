# Reproducibility Guide

## Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/SalvadorLaura/Human-AI_friction_detection.git
cd Human-AI_friction_detection
```

### 2. Create a Python Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import torch; import transformers; print('✓ All dependencies installed')"
```

## Dataset Format

Datasets must be in **JSONL format** (one JSON object per line) with the following required fields:

```json
{
  "conversation_id": "string",
  "turn_id": "integer",
  "speaker": "user",
  "text": "string",
  "friction_score": 0|1|2
}
```

**Important**: Only user turns are used for training. Assistant/bot turns are automatically filtered out by the pipeline.

## Prepare Training Data

Ensure you have three JSONL files:
- `train_dataset.jsonl` — Training set (70% of data, stratified by friction class)
- `val_dataset.jsonl` — Validation set (15% of data)
- `test_dataset.jsonl` — Test set (15% of data)

If you don't have pre-split data, use `dataset_splitter.py`:

```bash
python dataset_splitter.py
```

## Run the Main Pipeline

Execute the complete experimental pipeline:

```bash
python 260220_main_pipeline_v2.py \
  --train train_dataset.jsonl \
  --val val_dataset.jsonl \
  --test test_dataset.jsonl \
  --outdir experiments \
  --model-name microsoft/deberta-v3-base \
  --batch-size 8 \
  --max-length 256 \
  --ae-epochs 3 \
  --ae-hidden 256 \
  --ae-latent 128
```

### Pipeline Steps (Automated)

1. **Embedding Generation**
   - Loads DeBERTa-v3-base transformer
   - Encodes all training/validation/test turns into 768-dim vectors
   - Caches embeddings in `X_train.npy`, `X_val.npy`, `X_test.npy`

2. **Model Training**
   - **Family A**: Trains 5 Multinomial Logistic Regression models with different class-2 weights (w2 ∈ {1,3,5,8,13})
   - **Family B**: Trains 6 Autoencoder OOD detectors with different error thresholds (q ∈ {0.90,0.93,0.95,0.97,0.98,0.99})

3. **Model Evaluation**
   - Evaluates each model on the test set
   - Computes classification metrics (precision, recall, F1, accuracy)
   - Generates confusion matrices

4. **Artifact Generation**
   - Saves metrics to `metrics.json`
   - Saves confusion matrices to `confusion_matrix.csv`
   - Generates `EXPERIMENT_REPORT.md` with full results
   - Creates `summary.csv` comparing all runs

### Output Location

All results are saved to:
```
experiments/<timestamp>/
└── runs/
    ├── A_lr_w2_1/
    ├── A_lr_w2_3/
    ├── ... (other Family A variants)
    ├── B_ae_ood_q_0_90/
    ├── B_ae_ood_q_0_93/
    └── ... (other Family B variants)
```

## Extract Results

After running the pipeline, view the summary:

```bash
cat experiments/<timestamp>/EXPERIMENT_REPORT.md
```

View the summary CSV (best for comparison):

```bash
cat experiments/<timestamp>/summary.csv
```

## Reproduce Specific Experiments

### Run Only Family A (Logistic Regression)

The pipeline runs both families by default. To focus on results, check:
```bash
cat experiments/<timestamp>/runs/A_lr_w2_5/metrics.json
```

### Run Only Family B (Autoencoder OOD)

Results are in:
```bash
cat experiments/<timestamp>/runs/B_ae_ood_q_0_95/metrics.json
```

### Re-use Cached Embeddings

If you want to re-run with different hyperparameters without re-embedding:

```bash
python 260220_main_pipeline_v2.py \
  --train train_dataset.jsonl \
  --val val_dataset.jsonl \
  --test test_dataset.jsonl \
  --outdir experiments \
  --reuse-run-id <previous_run_timestamp>
```

## Troubleshooting

### Out of Memory (GPU)

If you run out of VRAM, reduce batch size:
```bash
--batch-size 4  # instead of 8
```

### Slow Embedding Generation

First time embedding takes time (model download + inference). On subsequent runs, embeddings are cached.

To force re-computation:
```bash
rm experiments/<timestamp>/X_*.npy
```

### HuggingFace Rate Limiting

If you encounter HuggingFace rate limits, set an authentication token:

```bash
export HF_TOKEN="your_token_here"
python 260220_main_pipeline_v2.py ...
```

Get a token from: https://huggingface.co/settings/tokens

## Notebooks

Exploratory notebooks are provided for analysis:

- **USED_*.ipynb** — Core pipeline notebooks (data preparation, model experiments)
- **EXPL_*.ipynb** — Exploratory analysis notebooks
- **Archived_Discarded/*.ipynb** — Deprecated approaches (preserved for reference)

To run notebooks in Jupyter:

```bash
jupyter notebook USED_7_Cross_encoderv2.ipynb
```

## Expected Runtime

- **Embedding generation** (~20 min on CPU, ~5 min on GPU)
- **Family A training** (~10 sec per weight variant)
- **Family B training** (~30 sec per quantile variant)
- **Total pipeline** (~30-60 min depending on hardware)

## Contact & Support

For issues or questions about reproducing the experiments, please refer to the repository documentation or contact the thesis author.