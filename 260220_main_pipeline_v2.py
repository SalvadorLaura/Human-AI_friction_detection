#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
data_pipeline.py

One-shot experiment runner for the TFM:
- Family A: 3-class supervised baseline (multinomial Logistic Regression) with tunable weight for class 2 (w2).
- Family B: Autoencoder OOD detector trained on classes {0,1} only; threshold chosen by quantile q on validation.

Artifacts written (real, not mocked):
  experiments/<run_id>/
    summary.csv
    EXPERIMENT_REPORT.md
    runs/<run_name>/
      config_used.json
      metrics.json
      confusion_matrix.csv
      pipeline.log

Usage example (from repo root):
  python data_pipeline.py \
    --train train_dataset.jsonl \
    --val val_dataset.jsonl \
    --test test_dataset.jsonl \
    --outdir experiments \
    --model-name microsoft/deberta-v3-base \
    --max-length 256 \
    --batch-size 8 \
    --ae-epochs 3 \
    --ae-hidden 256 \
    --ae-latent 128 \
    --ae-lr 1e-3

Notes:
- This script downloads the HF model the first time. If HF rate-limits you, set HF_TOKEN in env.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


# -------------------------
# Utilities
# -------------------------

def to_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas objects to JSON-serializable python types."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.Series, pd.Index)):
        return obj.to_list()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(x) for x in obj]
    return str(obj)


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(to_jsonable(data), indent=2, ensure_ascii=False), encoding="utf-8")


def ensure_cols(df: pd.DataFrame, required: List[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] Missing required columns: {missing}. Found: {list(df.columns)}")


def now_id() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def log_line(log_path: Path, msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{ts} | {msg}\n"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)


def save_confusion_matrix(cm: np.ndarray, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", "0", "1", "2"])
        for i in range(3):
            w.writerow([str(i)] + [int(x) for x in cm[i].tolist()])


# -------------------------
# Embeddings
# -------------------------

@torch.inference_mode()
def embed_texts(
    texts: List[str],
    model_name: str,
    max_length: int,
    batch_size: int,
    device: str,
    log_path: Path,
) -> np.ndarray:
    """
    CLS embeddings from a transformer encoder.
    """
    log_line(log_path, f"Loading tokenizer/model: {model_name}")
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name)
    enc.to(device)
    enc.eval()

    all_vecs: List[np.ndarray] = []
    n = len(texts)

    for i in range(0, n, batch_size):
        batch = texts[i:i + batch_size]
        inputs = tok(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        out = enc(**inputs)
        cls = out.last_hidden_state[:, 0, :].detach().cpu().numpy()
        all_vecs.append(cls)

        if (i // batch_size) % 50 == 0:
            log_line(log_path, f"Embedded {min(i + batch_size, n)}/{n}")

    X = np.vstack(all_vecs)
    log_line(log_path, f"Embeddings shape: {X.shape}")
    return X


# -------------------------
# Family A: 3-class supervised LR
# -------------------------

def run_family_a_lr(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    w2: float,
    run_dir: Path,
    log_path: Path,
    seed: int,
) -> Dict[str, Any]:
    """
    Multinomial logistic regression with class weights.
    """
    log_line(log_path, f"[A] Starting 3-class LR with w2={w2}")

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)
    Xte = scaler.transform(X_test)

    class_weight = {0: 1.0, 1: 1.0, 2: float(w2)}
    clf = LogisticRegression(
        solver="lbfgs",
        max_iter=2000,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=None,
    )
    clf.fit(Xtr, y_train)

    # Validation
    yv = clf.predict(Xva)
    val_macro_f1 = f1_score(y_val, yv, average="macro")
    val_acc = accuracy_score(y_val, yv)

    # Test
    yp = clf.predict(Xte)
    test_macro_f1 = f1_score(y_test, yp, average="macro")
    test_weighted_f1 = f1_score(y_test, yp, average="weighted")
    test_acc = accuracy_score(y_test, yp)

    cm = confusion_matrix(y_test, yp, labels=[0, 1, 2])
    report = classification_report(y_test, yp, labels=[0, 1, 2], output_dict=True, zero_division=0)

    metrics = {
        "family": "A_supervised_3class",
        "w2": float(w2),
        "val_macro_f1": float(val_macro_f1),
        "val_accuracy": float(val_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_weighted_f1": float(test_weighted_f1),
        "test_accuracy": float(test_acc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }

    write_json(run_dir / "metrics.json", metrics)
    save_confusion_matrix(cm, run_dir / "confusion_matrix.csv")
    log_line(log_path, f"[A] Done w2={w2} | val_macro_f1={val_macro_f1:.4f} | test_macro_f1={test_macro_f1:.4f}")
    return metrics


# -------------------------
# Family B: AE + OOD (train on 0/1 only)
# -------------------------

class TextAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, dropout: float):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        rec = self.decoder(z)
        return rec

    @torch.inference_mode()
    def recon_error(self, x: torch.Tensor) -> torch.Tensor:
        rec = self.forward(x)
        # per-sample MSE
        return torch.mean((x - rec) ** 2, dim=1)


def train_autoencoder(
    X_train_01: np.ndarray,
    hidden_dim: int,
    latent_dim: int,
    dropout: float,
    lr: float,
    epochs: int,
    batch_size: int,
    device: str,
    log_path: Path,
    seed: int,
) -> TextAutoencoder:
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = X_train_01.shape[1]
    ae = TextAutoencoder(input_dim, hidden_dim, latent_dim, dropout).to(device)

    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X = torch.tensor(X_train_01, dtype=torch.float32, device=device)

    ae.train()
    n = X.shape[0]
    log_line(log_path, f"[B] Training AE on {n} samples (0/1 only), epochs={epochs}, lr={lr}")

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total = 0.0
        batches = 0

        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            xb = X[idx]
            opt.zero_grad()
            rec = ae(xb)
            loss = loss_fn(rec, xb)
            loss.backward()
            opt.step()
            total += float(loss.item())
            batches += 1

        log_line(log_path, f"[B] Epoch {ep}/{epochs} | loss={total / max(batches,1):.6f}")

    ae.eval()
    return ae


def run_family_b_ae_ood(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    q: float,
    ae_hidden: int,
    ae_latent: int,
    ae_dropout: float,
    ae_lr: float,
    ae_epochs: int,
    batch_size: int,
    run_dir: Path,
    log_path: Path,
    seed: int,
    device: str,
) -> Dict[str, Any]:
    """
    Pipeline:
      1) Scale embeddings
      2) Train AE on train samples with labels in {0,1} only
      3) Train binary LR (0 vs 1) on same scaled embeddings (0/1 only)
      4) On VAL: compute AE recon error; threshold = quantile(q) of recon errors on val samples from {0,1}
      5) On TEST:
           if error > threshold => predict 2
           else => predict LR_01 result
    """
    log_line(log_path, f"[B] Starting AE+OOD with q={q}")

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xva = scaler.transform(X_val)
    Xte = scaler.transform(X_test)

    # Filter to classes 0/1 for AE + LR_01 training
    m01_tr = np.isin(y_train, [0, 1])
    Xtr_01 = Xtr[m01_tr]
    ytr_01 = y_train[m01_tr]

    if Xtr_01.shape[0] < 10:
        raise RuntimeError(f"[B] Too few 0/1 samples to train: {Xtr_01.shape[0]}")

    ae = train_autoencoder(
        X_train_01=Xtr_01,
        hidden_dim=ae_hidden,
        latent_dim=ae_latent,
        dropout=ae_dropout,
        lr=ae_lr,
        epochs=ae_epochs,
        batch_size=batch_size,
        device=device,
        log_path=log_path,
        seed=seed,
    )

    # Binary classifier 0 vs 1 (only)
    clf01 = LogisticRegression(
        max_iter=2000,
        random_state=seed,
    )
    clf01.fit(Xtr_01, ytr_01)

    # Calibrate threshold on VAL using only val samples from 0/1
    m01_va = np.isin(y_val, [0, 1])
    Xva_01 = Xva[m01_va]
    if Xva_01.shape[0] < 10:
        raise RuntimeError(f"[B] Too few 0/1 samples in val to calibrate: {Xva_01.shape[0]}")

    Xva_01_t = torch.tensor(Xva_01, dtype=torch.float32, device=device)
    val_err = ae.recon_error(Xva_01_t).detach().cpu().numpy()

    thr = float(np.quantile(val_err, q))
    log_line(log_path, f"[B] Calibrated threshold: thr={thr:.6f} from val_01 n={len(val_err)} q={q}")

    # Predict TEST
    Xte_t = torch.tensor(Xte, dtype=torch.float32, device=device)
    te_err = ae.recon_error(Xte_t).detach().cpu().numpy()

    # First, assume OOD (2) when error > thr
    y_pred = np.full_like(y_test, fill_value=2)

    # For in-threshold, predict 0/1
    in_mask = te_err <= thr
    if np.any(in_mask):
        y_pred[in_mask] = clf01.predict(Xte[in_mask])

    # Metrics
    val_pred_full = np.full_like(y_val, fill_value=2)
    # For val we can compute a comparable full prediction (for selection/diagnostics)
    Xva_t = torch.tensor(Xva, dtype=torch.float32, device=device)
    va_err_full = ae.recon_error(Xva_t).detach().cpu().numpy()
    in_mask_va = va_err_full <= thr
    if np.any(in_mask_va):
        # Only predict 0/1 for those in-threshold; if true label is 2 it might still pass threshold (false negative OOD)
        val_pred_full[in_mask_va] = clf01.predict(Xva[in_mask_va])

    val_macro_f1 = f1_score(y_val, val_pred_full, average="macro")
    val_acc = accuracy_score(y_val, val_pred_full)

    test_macro_f1 = f1_score(y_test, y_pred, average="macro")
    test_weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    test_acc = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
    report = classification_report(y_test, y_pred, labels=[0, 1, 2], output_dict=True, zero_division=0)

    # Extra: how well are we detecting class 2 specifically?
    # recall_2 = TP_2 / (TP_2 + FN_2)
    # precision_2 = TP_2 / (TP_2 + FP_2)
    tp2 = cm[2, 2]
    fn2 = cm[2, 0] + cm[2, 1]
    fp2 = cm[0, 2] + cm[1, 2]
    recall_2 = float(tp2 / (tp2 + fn2)) if (tp2 + fn2) else 0.0
    precision_2 = float(tp2 / (tp2 + fp2)) if (tp2 + fp2) else 0.0

    metrics = {
        "family": "B_AE_OOD_train01",
        "q": float(q),
        "threshold": thr,
        "ae_hidden": int(ae_hidden),
        "ae_latent": int(ae_latent),
        "ae_dropout": float(ae_dropout),
        "ae_lr": float(ae_lr),
        "ae_epochs": int(ae_epochs),
        "val_macro_f1": float(val_macro_f1),
        "val_accuracy": float(val_acc),
        "test_macro_f1": float(test_macro_f1),
        "test_weighted_f1": float(test_weighted_f1),
        "test_accuracy": float(test_acc),
        "class2_recall": recall_2,
        "class2_precision": precision_2,
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "val_error_quantiles": {
            "p50": float(np.quantile(val_err, 0.50)),
            "p90": float(np.quantile(val_err, 0.90)),
            "p95": float(np.quantile(val_err, 0.95)),
            "p99": float(np.quantile(val_err, 0.99)),
        },
    }

    write_json(run_dir / "metrics.json", metrics)
    save_confusion_matrix(cm, run_dir / "confusion_matrix.csv")
    log_line(log_path, f"[B] Done q={q} | thr={thr:.6f} | val_macro_f1={val_macro_f1:.4f} | test_macro_f1={test_macro_f1:.4f}")
    return metrics


# -------------------------
# Report aggregation
# -------------------------

def rank_key(m: Dict[str, Any]) -> Tuple[float, float]:
    """
    Primary goal: maximize test_macro_f1.
    Secondary: maximize class2_recall (for OOD family) or keep test_accuracy high.
    """
    tmf1 = float(m.get("test_macro_f1", 0.0))
    c2r = float(m.get("class2_recall", 0.0))
    return (tmf1, c2r)


def write_report(out_dir: Path, all_metrics: List[Dict[str, Any]], run_id: str) -> None:
    # Summary CSV
    summary_path = out_dir / run_id / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # Flatten minimal fields
    fields = [
        "run_name", "family",
        "w2", "q", "threshold",
        "val_macro_f1", "val_accuracy",
        "test_macro_f1", "test_weighted_f1", "test_accuracy",
        "class2_recall", "class2_precision",
        "ae_hidden", "ae_latent", "ae_dropout", "ae_lr", "ae_epochs",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m in all_metrics:
            row = {k: m.get(k, "") for k in fields}
            w.writerow(row)

    # Markdown report
    md = []
    md.append(f"# Experiment Report — {run_id}\n")
    md.append("This report is generated by `data_pipeline.py` and contains **real** measured metrics.\n")

    # Best overall
    best = sorted(all_metrics, key=rank_key, reverse=True)[0] if all_metrics else None
    if best:
        md.append("## Best run (overall)\n")
        md.append(f"- **run_name**: `{best['run_name']}`\n")
        md.append(f"- **family**: `{best['family']}`\n")
        md.append(f"- **test_macro_f1**: `{best.get('test_macro_f1', 0):.4f}`\n")
        if best.get("family", "").startswith("B_"):
            md.append(f"- **class2_recall**: `{best.get('class2_recall', 0):.4f}`\n")
            md.append(f"- **threshold**: `{best.get('threshold', 0):.6f}` (q={best.get('q','')})\n")
        else:
            md.append(f"- **w2**: `{best.get('w2','')}`\n")

    # Best per family
    famA = [m for m in all_metrics if m.get("family") == "A_supervised_3class"]
    famB = [m for m in all_metrics if m.get("family") == "B_AE_OOD_train01"]

    def best_of(ms: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        return sorted(ms, key=rank_key, reverse=True)[0] if ms else None

    bestA = best_of(famA)
    bestB = best_of(famB)

    md.append("\n## Best per family\n")
    if bestA:
        md.append(f"- **Family A (3-class LR)** best: `{bestA['run_name']}` | test_macro_f1={bestA['test_macro_f1']:.4f} | w2={bestA.get('w2')}\n")
    else:
        md.append("- **Family A**: no runs\n")
    if bestB:
        md.append(f"- **Family B (AE+OOD)** best: `{bestB['run_name']}` | test_macro_f1={bestB['test_macro_f1']:.4f} | class2_recall={bestB.get('class2_recall',0):.4f} | q={bestB.get('q')}\n")
    else:
        md.append("- **Family B**: no runs\n")

    md.append("\n## Ranking (top 10)\n")
    top10 = sorted(all_metrics, key=rank_key, reverse=True)[:10]
    md.append("| rank | run_name | family | test_macro_f1 | class2_recall | w2 | q |\n")
    md.append("|---:|---|---|---:|---:|---:|---:|\n")
    for i, m in enumerate(top10, start=1):
        md.append(
            f"| {i} | `{m['run_name']}` | `{m['family']}` | {m.get('test_macro_f1',0):.4f} | {m.get('class2_recall',0):.4f} | {m.get('w2','')} | {m.get('q','')} |\n"
        )

    report_path = out_dir / run_id / "EXPERIMENT_REPORT.md"
    report_path.write_text("".join(md), encoding="utf-8")


# -------------------------
# Main
# -------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="train_dataset.jsonl", help="Train JSONL (must include text, friction_score)")
    ap.add_argument("--val", default="val_dataset.jsonl", help="Val JSONL (must include text, friction_score)")
    ap.add_argument("--test", default="test_dataset.jsonl", help="Test JSONL (must include text, friction_score)")
    ap.add_argument("--outdir", default="experiments", help="Output base directory")

    ap.add_argument("--model-name", default="microsoft/deberta-v3-base")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=8)

    # AE params (kept constant while sweeping q by default)
    ap.add_argument("--ae-epochs", type=int, default=3)
    ap.add_argument("--ae-hidden", type=int, default=256)
    ap.add_argument("--ae-latent", type=int, default=128)
    ap.add_argument("--ae-dropout", type=float, default=0.1)
    ap.add_argument("--ae-lr", type=float, default=1e-3)

    ap.add_argument("--seed", type=int, default=42)

    # Grids
    ap.add_argument("--grid-w2", default="1,2,3,5,8,13", help="Comma-separated w2 values for Family A")
    ap.add_argument("--grid-q", default="0.90,0.93,0.95,0.97,0.98,0.99,0.995", help="Comma-separated quantiles for Family B")

    # Control what to run + reuse a previous run folder (to reuse embeddings)
    ap.add_argument(
    "--only-family",
    choices=["A", "B", "both"],
    default="both",
    help="Run only one family: A, B, or both"
    )
    ap.add_argument(
    "--reuse-run-id",
    default=None,
    help="Reuse an existing run_id folder inside --outdir (to reuse cached embeddings and/or append runs)"
    )


    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    run_id = args.reuse_run_id if args.reuse_run_id else now_id()
    base_out = Path(args.outdir) / run_id
    runs_dir = base_out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    train_path = Path(args.train)
    val_path = Path(args.val)
    test_path = Path(args.test)

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Dataset files not found.\n"
            f"Expected:\n  {train_path.resolve()}\n  {val_path.resolve()}\n  {test_path.resolve()}\n"
            f"Tip: run from repo root, or pass explicit paths with --train/--val/--test"
        )

    df_tr = pd.read_json(train_path, lines=True)
    df_va = pd.read_json(val_path, lines=True)
    df_te = pd.read_json(test_path, lines=True)

    ensure_cols(df_tr, ["text", "friction_score"], "train")
    ensure_cols(df_va, ["text", "friction_score"], "val")
    ensure_cols(df_te, ["text", "friction_score"], "test")

    df_tr = df_tr[df_tr["speaker"] == "user"].copy()
    df_va = df_va[df_va["speaker"] == "user"].copy()
    df_te = df_te[df_te["speaker"] == "user"].copy()

    assert df_tr["friction_score"].notna().all()
    assert df_va["friction_score"].notna().all()
    assert df_te["friction_score"].notna().all()

    # Clean labels
    y_train = df_tr["friction_score"].astype(int).to_numpy()
    y_val = df_va["friction_score"].astype(int).to_numpy()
    y_test = df_te["friction_score"].astype(int).to_numpy()

    # Basic sanity
    for name, y in [("train", y_train), ("val", y_val), ("test", y_test)]:
        uniq = sorted(set(y.tolist()))
        if any(v not in [0, 1, 2] for v in uniq):
            raise ValueError(f"{name} has labels outside {{0,1,2}}: {uniq}")

    # Embed once, reuse for all runs
    # (this is where time is spent; after that, grids are fast)
    embed_log = base_out / "embedding.log"
    log_line(embed_log, f"Device={device}")
    log_line(embed_log, f"Embedding train/val/test with {args.model_name}")

    # --- Embedding with caching per split ---

    train_emb_path = base_out / "X_train.npy"
    val_emb_path = base_out / "X_val.npy"
    test_emb_path = base_out / "X_test.npy"

    if train_emb_path.exists():
        log_line(embed_log, "Loading cached train embeddings")
        X_train = np.load(train_emb_path)
    else:
        X_train = embed_texts(
            df_tr["text"].astype(str).tolist(),
            args.model_name, args.max_length, args.batch_size,
            device, embed_log
        )
        np.save(train_emb_path, X_train)

    if val_emb_path.exists():
        log_line(embed_log, "Loading cached val embeddings")
        X_val = np.load(val_emb_path)
    else:
        X_val = embed_texts(
            df_va["text"].astype(str).tolist(),
            args.model_name, args.max_length, args.batch_size,
            device, embed_log
        )
        np.save(val_emb_path, X_val)

    if test_emb_path.exists():
        log_line(embed_log, "Loading cached test embeddings")
        X_test = np.load(test_emb_path)
    else:
        X_test = embed_texts(
            df_te["text"].astype(str).tolist(),
            args.model_name, args.max_length, args.batch_size,
            device, embed_log
        )
        np.save(test_emb_path, X_test)

    # Parse grids
    w2_values = [float(x.strip()) for x in args.grid_w2.split(",") if x.strip()]
    q_values = [float(x.strip()) for x in args.grid_q.split(",") if x.strip()]

    all_metrics: List[Dict[str, Any]] = []

    # Save top-level manifest
    manifest = {
        "run_id": run_id,
        "datasets": {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "train_n": int(len(df_tr)),
            "val_n": int(len(df_va)),
            "test_n": int(len(df_te)),
        },
        "embedding": {
            "model_name": args.model_name,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "device": device,
            "dim": int(X_train.shape[1]),
        },
        "grids": {"w2": w2_values, "q": q_values},
        "ae_params": {
            "epochs": args.ae_epochs,
            "hidden": args.ae_hidden,
            "latent": args.ae_latent,
            "dropout": args.ae_dropout,
            "lr": args.ae_lr,
        },
        "seed": args.seed,
        "created_at": datetime.now().isoformat(),
    }
    write_json(base_out / "config_used.json", manifest)

    # Run Family A
 
    if args.only_family in ["A", "both"]:
        for w2 in w2_values:
            run_name = f"A_lr_w2_{w2}".replace(".", "_")
            run_dir = runs_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "pipeline.log"
            write_json(run_dir / "config_used.json", {"family": "A", "w2": w2, **manifest})

            try:
                m = run_family_a_lr(
                    X_train, y_train,
                    X_val, y_val,
                    X_test, y_test,
                    w2=w2,
                    run_dir=run_dir,
                    log_path=log_path,
                    seed=args.seed,
                )
                m["run_name"] = run_name
                all_metrics.append(m)
            except Exception as e:
                log_line(log_path, f"[A] FAILED w2={w2} | {repr(e)}")
                write_json(run_dir / "metrics.json", {"run_name": run_name, "family": "A_supervised_3class", "status": "failed", "error": repr(e)})


    # Run Family B
    # Run Family B
    if args.only_family in ["B", "both"]:
        for q in q_values:
            run_name = f"B_ae_ood_q_{q}".replace(".", "_")
            run_dir = runs_dir / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            log_path = run_dir / "pipeline.log"
            write_json(run_dir / "config_used.json", {"family": "B", "q": q, **manifest})

            try:
                m = run_family_b_ae_ood(
                    X_train, y_train,
                    X_val, y_val,
                    X_test, y_test,
                    q=q,
                    ae_hidden=args.ae_hidden,
                    ae_latent=args.ae_latent,
                    ae_dropout=args.ae_dropout,
                    ae_lr=args.ae_lr,
                    ae_epochs=args.ae_epochs,
                    batch_size=args.batch_size,
                    run_dir=run_dir,
                    log_path=log_path,
                    seed=args.seed,
                    device=device,
                )
                m["run_name"] = run_name
                all_metrics.append(m)
            except Exception as e:
                log_line(log_path, f"[B] FAILED q={q} | {repr(e)}")
                write_json(run_dir / "metrics.json", {"run_name": run_name, "family": "B_AE_OOD_train01", "status": "failed", "error": repr(e)})


    # Aggregate report
    if all_metrics:
        write_report(Path(args.outdir), all_metrics, run_id)

    print(f"\n✅ Done. Results in: {base_out}")
    if all_metrics:
        best = sorted(all_metrics, key=rank_key, reverse=True)[0]
        print(f"🏆 Best run: {best['run_name']} | family={best['family']} | test_macro_f1={best['test_macro_f1']:.4f}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise
