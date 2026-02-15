import subprocess
import json
from pathlib import Path
from datetime import datetime
import csv

# Parámetros a explorar
w2_values = [1, 2, 3, 5, 8, 13]  # pesos de la clase 2 en la estrategia 3‑clases
q_values  = [0.90, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]  # percentiles para OOD

# Ruta del pipeline y del dataset
PIPELINE_SCRIPT = "main_pipeline.py"
DATA_INPUT = "emowoz-dialmage.json"  # o usa train/val/test splits si ya están generados

# Directorio donde se guardarán todos los experimentos
EXP_ROOT = Path("experiments_grid")
EXP_ROOT.mkdir(parents=True, exist_ok=True)

def run_pipeline(config_overrides, label):
    """
    Ejecuta el pipeline con los parámetros dados y devuelve macro‑F1 y F1 de clase 2.
    Guarda artefactos y resultados en una carpeta de experimento.
    """
    # Construir nombre de experimento
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name  = f"{label}_{timestamp}"
    exp_dir   = EXP_ROOT / exp_name
    exp_dir.mkdir(exist_ok=True)
    
    # Construir configuración temporal combinando valores por defecto y overrides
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
            "random_seed": 42
        },
        "training": {
            "early_stopping": True,
            "patience": 3,
            "save_best_model": True
        }
    }
    # Actualizar con overrides
    for section, values in config_overrides.items():
        config.setdefault(section, {}).update(values)
    
    # Guardar configuración en disco
    config_path = exp_dir / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    # Ejecutar pipeline vía subprocess
    cmd = ["python", PIPELINE_SCRIPT, "--input", DATA_INPUT, "--config", str(config_path)]
    try:
        subprocess.run(cmd, check=True, cwd=".", capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"Error ejecutando {label}: {e}")
        return None
    
    # Leer métricas generadas (suponiendo archivo 'evaluation_results.json' en exp_dir)
    metrics_file = exp_dir / "evaluation_results.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            results = json.load(f)
        macro_f1     = results.get("macro_f1")
        class2_f1    = results["classification_report"]["2"]["f1-score"] if "2" in results.get("classification_report", {}) else None
    else:
        macro_f1 = class2_f1 = None
    
    return exp_name, macro_f1, class2_f1

def main():
    summary_rows = []
    
    # Baseline (sin modificar w2 ni q)
    baseline_name, baseline_macro, baseline_f2 = run_pipeline({}, "baseline")
    summary_rows.append(["baseline", baseline_name, baseline_macro, baseline_f2])
    
    # Estrategia A: recorrer pesos
    for w2 in w2_values:
        overrides = {"model": {"class_weight_2": w2}}  # asegúrate de que friction_model.py acepte este parámetro
        label = f"A_w2={w2}"
        run_name, macro_f1, class2_f1 = run_pipeline(overrides, label)
        summary_rows.append([label, run_name, macro_f1, class2_f1])
    
    # Estrategia B: recorrer percentiles
    for q in q_values:
        overrides = {"model": {"threshold_quantile": q}}
        label = f"B_q={q}"
        run_name, macro_f1, class2_f1 = run_pipeline(overrides, label)
        summary_rows.append([label, run_name, macro_f1, class2_f1])
    
    # Guardar CSV resumen
    csv_path = EXP_ROOT / "summary_metrics.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "run_name", "macro_f1", "class2_f1"])
        writer.writerows(summary_rows)
    
    # Generar una tabla Markdown
    md_path = EXP_ROOT / "EXPERIMENT_SUMMARY.md"
    with open(md_path, "w") as f:
        f.write("# Resumen de experimentos\n\n")
        f.write("| estrategia | experimento | macro‑F1 | F1 (clase 2) |\n")
        f.write("|---|---|---|---|\n")
        for row in summary_rows:
            f.write(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |\n")

if __name__ == "__main__":
    main()
