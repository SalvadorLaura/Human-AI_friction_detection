#!/usr/bin/env python3

import subprocess
import json
from datetime import datetime
from pathlib import Path
import csv

# Rutas de trabajo
PIPELINE = "main_pipeline.py"
DATA_INPUT = "emowoz-dialmage.json"  # o train_dataset.jsonl si ya trabajas con splits
EXPERIMENT_ROOT = Path("experiments_grid")
EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)

# Valores a explorar
w2_values = [1, 3, 5, 8, 13]         # pesos para la clase 2 en 3‑clases
q_values = [0.90, 0.93, 0.95, 0.97, 0.98, 0.99]  # percentiles para OOD

def run(config_overrides, label):
    """Ejecuta main_pipeline.py con la configuración indicada y devuelve métricas."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = EXPERIMENT_ROOT / f"{label}_{ts}"
    run_dir.mkdir(exist_ok=True)

    # Configuración base; ajusta según tus claves reales.
    config = {
        "data": {
            "input_file": DATA_INPUT,
            "random_seed": 42
        },
        "model": {
            "model_name": "microsoft/deberta-v3-base",
            "batch_size": 8,
            "learning_rate": 2e-5,
            "num_epochs": 3,
            "hidden_dim": 256,
            "latent_dim": 128,
            "dropout_rate": 0.1,
            "random_seed": 42,
            "threshold_quantile": 0.95  # valor por defecto
        },
        "training": {
            "early_stopping": True,
            "patience": 3,
            "save_best_model": True
        }
    }
    # Fusionar overrides en la config base
    for section, values in config_overrides.items():
        config.setdefault(section, {}).update(values)

    # Guardar config en un archivo temporal
    config_path = run_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Invocar main_pipeline.py
    cmd = ["python", PIPELINE, "--input", DATA_INPUT, "--config", str(config_path)]
    subprocess.run(cmd, check=True, cwd=".")

    # Suponiendo que main_pipeline genera evaluation_results.json en el directorio del experimento
    metrics_path = run_dir / "evaluation_results.json"
    macro_f1 = class2_f1 = None
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            results = json.load(f)
            macro_f1 = results.get("macro_f1")
            # Ajusta la siguiente línea si la estructura de classification_report es diferente
            class2_f1 = results.get("classification_report", {}).get("2", {}).get("f1-score")

    return run_dir.name, macro_f1, class2_f1

def main():
    summary = []

    # Baseline sin cambios
    name, macro, f2 = run({}, "baseline")
    summary.append(["baseline", name, macro, f2])

    # Estrategia A: Pesos para la clase 2
    for w2 in w2_values:
        overrides = {"model": {"class_weight_2": w2}}
        name, macro, f2 = run(overrides, f"A_w2={w2}")
        summary.append([f"A_w2={w2}", name, macro, f2])

    # Estrategia B: Percentiles para el threshold de OOD
    for q in q_values:
        overrides = {"model": {"threshold_quantile": q}}
        name, macro, f2 = run(overrides, f"B_q={q}")
        summary.append([f"B_q={q}", name, macro, f2])

    # Guardar resumen en CSV
    summary_csv = EXPERIMENT_ROOT / "summary_metrics.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "run_name", "macro_f1", "class2_f1"])
        writer.writerows(summary)

    # Guardar resumen en Markdown
    summary_md = EXPERIMENT_ROOT / "SUMMARY.md"
    with open(summary_md, "w", encoding="utf-8") as f:
        f.write("# Resumen de experimentos\n\n")
        f.write("| Estrategia | Experimento | Macro‑F1 | F1 (clase 2) |\n")
        f.write("|---|---|---|---|\n")
        for row in summary:
            f.write(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |\n")

if __name__ == "__main__":
    main()
