# Archive: Exploratory & Legacy Code

This directory contains exploratory notebooks and legacy scripts that were part of the research process but are not part of the main production pipeline.

## `notebooks_exploratory/`

Jupyter notebooks used for exploratory analysis, superseded by more structured approaches:

| File | Description |
|---|---|
| `EXPL_Creacion_json_rubros.ipynb` | Rubric creation experiments |
| `EXPL_No_friction_split.ipynb` | Early splitting strategies |
| `EXPL_QC_docs_para_pipe.ipynb` | Quality control analysis |
| `EXPL_Split_normalized_EmoWOZ.ipynb` | EmoWOZ dataset exploration |
| `EXPL_emotions_dist.ipynb` | Emotion distribution analysis |
| `EXPL_prepare_emowoz_eval.ipynb` | Evaluation preparation |

## `legacy_scripts/`

Older versions of scripts that have been superseded by the current pipeline:

| File | Description |
|---|---|
| `main_pipeline.py` | v1 of main pipeline (replaced by `260220_main_pipeline_v2.py`) |
| `run_experiment.py` | Experimentation runner |
| `grid_search.py` | Grid search utility |
| `binary_orchestrator.py` | Early binary classification orchestrator |
| `run_binary_orchestrator.py` | Runner for binary orchestrator |
| `collect_metrics_table.py` | Metrics collection utility |
| `plot_results.py` | Deprecated results plotting |
| `plot_ae_ood_recall.py` | Autoencoder OOD recall plotting |
| `Binary_plot.py` | Binary classification plotting |
| `plot_q_F1` | Quantile vs F1 plot script |
| `run_20260221_1055.log` | Previous run log |
| `run_20260221_1150.log` | Previous run log |
| `predict` | Prediction artifact |
| `threshold` | Threshold artifact |

## Why Archive?

These files represent the iterative research process. They contain valuable methodological insights and historical context of the project evolution, but approaches that didn't improve results or were superseded by better implementations.

All production work lives in the main repository root. Archive files are preserved for reference only.
