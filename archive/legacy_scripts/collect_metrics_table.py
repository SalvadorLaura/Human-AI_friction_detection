import json
import pandas as pd
from pathlib import Path

ROOT = Path("experiments")

multiclass_rows = []
binary_rows = []

for metrics_file in ROOT.glob("*/runs/*/metrics.json"):

    with open(metrics_file) as f:
        data = json.load(f)

    experiment_id = metrics_file.parts[1]
    run_path = str(metrics_file.parent)
    run_name = data.get("run_name", metrics_file.parent.name)
    family = data.get("family")

    classification = data.get("classification_report", {})

    # -------------------------
    # BINARY EXPERIMENT
    # -------------------------

    if "test_accuracy" in data and "test_precision_friction" in data:

        row = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "run_path": run_path,
            "family": family,

            "q": data.get("q"),
            "threshold": data.get("threshold"),

            "epochs": data.get("epochs"),
            "hidden": data.get("hidden"),
            "latent": data.get("latent"),
            "dropout": data.get("dropout"),
            "lr": data.get("lr"),
            "batch_size": data.get("batch_size"),
            "device": data.get("device"),

            "accuracy": data.get("test_accuracy"),
            "precision_bin": data.get("test_precision_friction"),
            "recall_bin": data.get("test_recall_friction"),
            "f1_bin": data.get("test_f1_friction"),

            "created_at": data.get("created_at")
        }

        binary_rows.append(row)

    # -------------------------
    # MULTICLASS EXPERIMENT
    # -------------------------

    elif "test_accuracy" in data and "classification_report" in data:

        c0 = classification.get("0", {})
        c1 = classification.get("1", {})
        c2 = classification.get("2", {})

        row = {
            "experiment_id": experiment_id,
            "run_name": run_name,
            "run_path": run_path,
            "family": family,

            "w2": data.get("w2"),

            "accuracy": data.get("test_accuracy"),
            "macro_f1": data.get("test_macro_f1"),
            "weighted_f1": data.get("test_weighted_f1"),

            "precision_0": c0.get("precision"),
            "recall_0": c0.get("recall"),
            "f1_0": c0.get("f1-score"),

            "precision_1": c1.get("precision"),
            "recall_1": c1.get("recall"),
            "f1_1": c1.get("f1-score"),

            "precision_2": c2.get("precision"),
            "recall_2": c2.get("recall"),
            "f1_2": c2.get("f1-score"),

            "val_macro_f1": data.get("val_macro_f1"),
            "val_accuracy": data.get("val_accuracy")
        }

        multiclass_rows.append(row)


# -------------------------
# CREATE TABLES
# -------------------------

df_multi = pd.DataFrame(multiclass_rows)
df_bin = pd.DataFrame(binary_rows)

df_multi = df_multi.sort_values(["experiment_id", "run_name"])
df_bin = df_bin.sort_values(["experiment_id", "run_name"])

df_multi.to_csv("results_multiclass.csv", index=False)
df_bin.to_csv("results_binary.csv", index=False)

print()
print("Multiclass runs:", len(df_multi))
print("Binary runs:", len(df_bin))
print("Saved results_multiclass.csv")
print("Saved results_binary.csv")
print()