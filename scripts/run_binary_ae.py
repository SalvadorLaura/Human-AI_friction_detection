#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score, accuracy_score


# ---------- utils ----------
def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_cm_2x2(cm: np.ndarray, out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred", "0(no_friction)", "1(friction)"])
        w.writerow(["0"] + [int(x) for x in cm[0].tolist()])
        w.writerow(["1"] + [int(x) for x in cm[1].tolist()])


def load_user_binary_labels(jsonl_path: Path) -> np.ndarray:
    df = pd.read_json(jsonl_path, lines=True)
    if "speaker" in df.columns:
        df = df[df["speaker"] == "user"].copy()
    y = pd.to_numeric(df["friction_score"], errors="coerce").fillna(0).astype(int).to_numpy()
    # Map: 0 -> 0, 1/2 -> 1
    y_bin = (y >= 1).astype(int)
    return y_bin


# ---------- model ----------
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
        return self.decoder(z)

    @torch.inference_mode()
    def recon_error(self, x: torch.Tensor) -> torch.Tensor:
        rec = self.forward(x)
        return torch.mean((x - rec) ** 2, dim=1)


def train_ae(X0: np.ndarray, hidden: int, latent: int, dropout: float, lr: float, epochs: int, bs: int, device: str, seed: int) -> TextAutoencoder:
    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = X0.shape[1]
    ae = TextAutoencoder(input_dim, hidden, latent, dropout).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    X = torch.tensor(X0, dtype=torch.float32, device=device)
    n = X.shape[0]

    ae.train()
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, device=device)
        total = 0.0
        batches = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb = X[idx]
            opt.zero_grad()
            rec = ae(xb)
            loss = loss_fn(rec, xb)
            loss.backward()
            opt.step()
            total += float(loss.item())
            batches += 1
        print(f"[AE] epoch {ep}/{epochs} loss={total/max(1,batches):.6f}")

    ae.eval()
    return ae


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-run-id", required=True, help="Existing experiments/<run_id>/ with X_*.npy")
    ap.add_argument("--train", default="train_dataset.jsonl")
    ap.add_argument("--val", default="val_dataset.jsonl")
    ap.add_argument("--test", default="test_dataset.jsonl")

    ap.add_argument("--q", type=float, default=0.90, help="Quantile for threshold calibration on VAL class 0 only (higher -> fewer flagged)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--latent", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    base = Path("experiments") / args.reuse_run_id
    Xtr = np.load(base / "X_train.npy")
    Xva = np.load(base / "X_val.npy")
    Xte = np.load(base / "X_test.npy")

    ytr = load_user_binary_labels(Path(args.train))
    yva = load_user_binary_labels(Path(args.val))
    yte = load_user_binary_labels(Path(args.test))

    # Scale embeddings (important for AE stability)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)
    Xte_s = scaler.transform(Xte)

    # Train AE only on class 0
    m0_tr = (ytr == 0)
    if m0_tr.sum() < 50:
        raise RuntimeError(f"Too few class-0 samples to train AE: {m0_tr.sum()}")
    X0 = Xtr_s[m0_tr]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ae = train_ae(X0, args.hidden, args.latent, args.dropout, args.lr, args.epochs, args.batch_size, device, args.seed)

    # Calibrate threshold on VAL class 0 only
    m0_va = (yva == 0)
    if m0_va.sum() < 50:
        raise RuntimeError(f"Too few class-0 samples in val to calibrate: {m0_va.sum()}")

    with torch.inference_mode():
        val_err0 = ae.recon_error(torch.tensor(Xva_s[m0_va], dtype=torch.float32, device=device)).cpu().numpy()
    thr = float(np.quantile(val_err0, args.q))
    print(f"[CAL] thr={thr:.6f} from val0 n={len(val_err0)} q={args.q}")

    # Predict TEST: friction if err > thr
    with torch.inference_mode():
        te_err = ae.recon_error(torch.tensor(Xte_s, dtype=torch.float32, device=device)).cpu().numpy()
    ypred = (te_err > thr).astype(int)

    # Metrics (focus on friction recall)
    rec = recall_score(yte, ypred, pos_label=1)
    prec = precision_score(yte, ypred, pos_label=1)
    f1 = f1_score(yte, ypred, pos_label=1)
    acc = accuracy_score(yte, ypred)

    cm = confusion_matrix(yte, ypred, labels=[0, 1])
    report = classification_report(yte, ypred, labels=[0, 1], output_dict=True, zero_division=0)

    run_name = f"BIN_AE_q_{str(args.q).replace('.','_')}_ep_{args.epochs}"
    run_dir = base / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = {
        "family": "BIN_AE_OOD_train0",
        "run_name": run_name,
        "reuse_run_id": args.reuse_run_id,
        "q": float(args.q),
        "threshold": thr,
        "epochs": int(args.epochs),
        "hidden": int(args.hidden),
        "latent": int(args.latent),
        "dropout": float(args.dropout),
        "lr": float(args.lr),
        "batch_size": int(args.batch_size),
        "device": device,
        "test_recall_friction": float(rec),
        "test_precision_friction": float(prec),
        "test_f1_friction": float(f1),
        "test_accuracy": float(acc),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "test_error_quantiles": {
            "p50": float(np.quantile(te_err, 0.50)),
            "p90": float(np.quantile(te_err, 0.90)),
            "p95": float(np.quantile(te_err, 0.95)),
            "p99": float(np.quantile(te_err, 0.99)),
        },
        "created_at": datetime.now().isoformat(),
    }

    write_json(run_dir / "metrics.json", metrics)
    save_cm_2x2(cm, run_dir / "confusion_matrix.csv")

    print(f"\n✅ Done. Binary AE results in: {run_dir}")
    print(f"🏁 TEST friction | Recall={rec:.4f} Precision={prec:.4f} F1={f1:.4f} Acc={acc:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
