
import os, sys, json, shutil, subprocess, time
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results" / "binary_2classes" / datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

emb_log = RESULTS_DIR / "embedding_generation_log.txt"
bin_log = RESULTS_DIR / "binary_run_log.txt"
report_md = RESULTS_DIR / "REPORT.md"

def run_and_log(cmd, log_path: Path):
    with log_path.open("w", encoding="utf-8") as f:
        f.write(f"$ {' '.join(cmd)}\n\n")
        p = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, text=True)
    return p.returncode

def find_latest_run_with_embeddings():
    exp = ROOT / "experiments"
    if not exp.exists():
        return None
    candidates = []
    for run_dir in exp.iterdir():
        if not run_dir.is_dir():
            continue
        xtr = run_dir / "X_train.npy"
        xva = run_dir / "X_val.npy"
        xte = run_dir / "X_test.npy"
        if xtr.exists() and xva.exists() and xte.exists() and xtr.stat().st_size > 0 and xva.stat().st_size > 0 and xte.stat().st_size > 0:
            candidates.append((xtr.stat().st_mtime, run_dir))
    candidates.sort(reverse=True)
    return candidates[0][1] if candidates else None

def read_cm_2x2(csv_path: Path):
    # expects:
    # true\pred,0(no_friction),1(friction)
    # 0, TN, FP
    # 1, FN, TP
    lines = csv_path.read_text(encoding="utf-8", errors="ignore").strip().splitlines()
    rows = [line.split(",") for line in lines]
    tn, fp = int(rows[1][1]), int(rows[1][2])
    fn, tp = int(rows[2][1]), int(rows[2][2])
    return tn, fp, fn, tp

def extract_metrics(metrics_json: Path):
    data = json.loads(metrics_json.read_text(encoding="utf-8", errors="ignore"))
    # Try common keys; fall back gracefully.
    # We'll compute recall from confusion matrix anyway (preferred).
    return data

# 1) Run main pipeline to generate embeddings (safe: no file edits expected)
rc = run_and_log([sys.executable, "260220_main_pipeline_v2.py"], emb_log)
run_dir = find_latest_run_with_embeddings()

if run_dir is None:
    print("ERROR: No experiments/<run_id>/X_train.npy + X_val.npy + X_test.npy found after running main pipeline.")
    print(f"See log: {emb_log}")
    sys.exit(2)

run_id = run_dir.name

# 2) Run binary AE on that run_id
rc2 = run_and_log([sys.executable, "scripts/run_binary_ae.py", "--reuse-run-id", run_id, "--q", "0.90", "--epochs", "10"], bin_log)

# 3) Locate outputs
run_name = "BIN_AE_q_0_90_ep_10"
out_dir = ROOT / "experiments" / run_id / "runs" / run_name
metrics_path = out_dir / "metrics.json"
cm_path = out_dir / "confusion_matrix.csv"

if not metrics_path.exists() or not cm_path.exists():
    print("ERROR: Expected binary outputs not found.")
    print(f"Expected: {metrics_path} and {cm_path}")
    print(f"See log: {bin_log}")
    sys.exit(3)

# 4) Copy artifacts into results folder
shutil.copy2(metrics_path, RESULTS_DIR / "metrics.json")
shutil.copy2(cm_path, RESULTS_DIR / "confusion_matrix.csv")

# 5) Summarize key metrics
tn, fp, fn, tp = read_cm_2x2(cm_path)
recall_friction = tp / (tp + fn) if (tp + fn) else 0.0

# Commit hash (best effort)
try:
    commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
except Exception:
    commit = "unknown"

# Write REPORT.md
report = []
report.append("# Binary 2-classes run report\n")
report.append(f"- Date: {datetime.now().isoformat(timespec='seconds')}\n")
report.append(f"- Commit: `{commit}`\n")
report.append(f"- Selected run_id: `{run_id}`\n")
report.append("\n## Commands executed\n")
report.append(f"- `{sys.executable} 260220_main_pipeline_v2.py`\n")
report.append(f"- `{sys.executable} scripts/run_binary_ae.py --reuse-run-id {run_id} --q 0.90 --epochs 10`\n")
report.append("\n## Key results (binary)\n")
report.append(f"- Confusion matrix (TN FP / FN TP): **{tn} {fp} / {fn} {tp}**\n")
report.append(f"- Recall (friction=1): **{recall_friction:.4f}**\n")
report.append(f"- False negatives (missed friction): **{fn}**\n")
report.append("\n## Notes\n")
report.append("- Objective emphasis: prioritize *not missing friction* (accept trade-offs in overall accuracy if needed).\n")
report.append(f"\n## Artifacts\n- `{(RESULTS_DIR / 'metrics.json').relative_to(ROOT)}`\n- `{(RESULTS_DIR / 'confusion_matrix.csv').relative_to(ROOT)}`\n- `{emb_log.relative_to(ROOT)}`\n- `{bin_log.relative_to(ROOT)}`\n")

report_md.write_text("".join(report), encoding="utf-8")

print("\nDONE ✅")
print(f"run_id: {run_id}")
print(f"Results folder: {RESULTS_DIR}")
print(f"TN FP / FN TP: {tn} {fp} / {fn} {tp}")
print(f"Recall(friction=1): {recall_friction:.4f}")
print(f"REPORT: {report_md}")


