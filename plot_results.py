import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_style("whitegrid")

plt.rcParams.update({
    "figure.figsize": (10,6),
    "axes.titlesize": 18,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12
})

ROOT = Path(".")
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# -----------------------------
# LOAD DATA
# -----------------------------

binary = pd.read_csv("results_binary.csv")
multi = pd.read_csv("results_multiclass.csv")

# split multiclass families
multi_A = multi[multi["family"] == "A_supervised_3class"]
multi_B = multi[multi["family"] == "B_AE_OOD_train01"]

# -----------------------------
# GRAPH 1
# Binary AE precision/recall
# -----------------------------

binary_sorted = binary.sort_values("q")

plt.figure()

plt.plot(binary_sorted["q"], binary_sorted["precision_bin"], marker="o", label="Precision (friction)")
plt.plot(binary_sorted["q"], binary_sorted["recall_bin"], marker="o", label="Recall (friction)")
plt.plot(binary_sorted["q"], binary_sorted["f1_bin"], marker="o", label="F1 (friction)")

plt.xlabel("Quantile threshold (q)")
plt.ylabel("Score")
plt.title("Binary friction detection vs threshold")

plt.legend()
plt.tight_layout()

plt.savefig(FIG / "binary_precision_recall.png", dpi=300)
plt.close()

# -----------------------------
# GRAPH 2
# Binary accuracy
# -----------------------------

plt.figure()

plt.plot(binary_sorted["q"], binary_sorted["accuracy"], marker="o")

plt.xlabel("Quantile threshold (q)")
plt.ylabel("Accuracy")
plt.title("Binary AE accuracy vs threshold")

plt.tight_layout()

plt.savefig(FIG / "binary_accuracy.png", dpi=300)
plt.close()

# -----------------------------
# GRAPH 3
# Recall per class (supervised model)
# -----------------------------

best_A = multi_A.sort_values("accuracy", ascending=False).head(8)

recall_df = best_A[[
    "run_name",
    "recall_0",
    "recall_1",
    "recall_2"
]].melt(id_vars="run_name",
        var_name="class",
        value_name="recall")

plt.figure()

sns.barplot(
    data=recall_df,
    x="run_name",
    y="recall",
    hue="class"
)

plt.xticks(rotation=45)
plt.xlabel("Experiment")
plt.ylabel("Recall")
plt.title("Recall per friction class (Supervised model)")

plt.tight_layout()

plt.savefig(FIG / "multiclass_recall.png", dpi=300)
plt.close()

# -----------------------------
# GRAPH 4
# w2 vs macro_f1
# -----------------------------

plt.figure()

plt.plot(multi_A["w2"], multi_A["macro_f1"], marker="o")

plt.xlabel("Weight of class 2 (w2)")
plt.ylabel("Macro F1")
plt.title("Effect of class weighting on macro F1")

plt.tight_layout()

plt.savefig(FIG / "w2_vs_macro_f1.png", dpi=300)
plt.close()

# -----------------------------
# GRAPH 5
# Model comparison
# -----------------------------

compare = pd.DataFrame({
    "model": ["Supervised A","AE OOD B"],
    "macro_f1":[
        multi_A["macro_f1"].max(),
        multi_B["macro_f1"].max()
    ]
})

plt.figure()

sns.barplot(data=compare, x="model", y="macro_f1")

plt.ylabel("Best Macro F1")
plt.title("Model family comparison")

plt.tight_layout()

plt.savefig(FIG / "model_comparison.png", dpi=300)
plt.close()

print("Graphs saved in /figures")