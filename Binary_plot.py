import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------------
# Load data
# -------------------------

binary = pd.read_csv("results_binary.csv")

# ordenar por q para que el gráfico tenga sentido
binary = binary.sort_values("q")

# -------------------------
# Prepare data
# -------------------------

runs = binary["run_name"]

recall = binary["recall_bin"]
f1 = binary["f1_bin"]

x = range(len(runs))
width = 0.35

# -------------------------
# Plot
# -------------------------

plt.figure(figsize=(10,6))

plt.bar(
    [i - width/2 for i in x],
    recall,
    width,
    label="Recall (friction)"
)

plt.bar(
    [i + width/2 for i in x],
    f1,
    width,
    label="F1 (friction)"
)

plt.xticks(x, runs, rotation=45)

plt.ylabel("Score")
plt.xlabel("Experiment")
plt.title("Binary friction detection performance")

plt.legend()

plt.tight_layout()

# -------------------------
# Save figure
# -------------------------

Path("figures").mkdir(exist_ok=True)

plt.savefig("figures/binary_recall_f1.png", dpi=300)

plt.show()