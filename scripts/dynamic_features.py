#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute dynamic (multi-turn) friction features from a JSONL dataset.

- Auto-detect conversation id column
- Auto-detect turn index column (turn_id / utterance_id / idx / etc.)
- Works even if some columns are missing: falls back gracefully
- Focus: features that capture escalation, repetition, and interactional dynamics

Outputs:
  - <out>.jsonl : original rows + engineered features
  - <out>_summary.csv : per-label aggregates of key features
  - <out>_sanity.txt : quick sanity stats
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------
# Helpers
# -----------------------

CAND_CONV_COLS = ["conversation_id", "dialogue_id", "dialog_id", "conv_id", "session_id", "chat_id"]
CAND_TURN_COLS = ["turn_id", "utterance_id", "utt_id", "idx", "turn_index", "turn_no", "turn"]

def pick_first_existing(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None

def safe_int_series(s: pd.Series) -> pd.Series:
    # allow NaNs; keep nullable integer
    return pd.to_numeric(s, errors="coerce").astype("Int64")

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    return " ".join(s.strip().split())

def jaccard_tokens(a: str, b: str) -> float:
    ta = set(a.lower().split())
    tb = set(b.lower().split())
    if not ta and not tb:
        return 0.0
    return float(len(ta & tb) / max(1, len(ta | tb)))

def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# -----------------------
# Feature computation
# -----------------------

def compute_dynamic_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Adds dynamic features based on previous turns within each conversation.
    Only computes conversation dynamics if a conversation id column exists; otherwise treats whole file as one convo.
    """
    meta: Dict[str, str] = {}

    # Required-ish
    if "text" not in df.columns:
        raise ValueError("Missing required column: text")
    if "speaker" not in df.columns:
        meta["speaker_note"] = "No speaker column found; treating all rows as user turns."
        df["speaker"] = "user"
    if "friction_score" not in df.columns:
        raise ValueError("Missing required column: friction_score")

    # Detect convo + turn ordering
    conv_col = pick_first_existing(df, CAND_CONV_COLS)
    turn_col = pick_first_existing(df, CAND_TURN_COLS)

    meta["conv_col"] = conv_col or "<none>"
    meta["turn_col"] = turn_col or "<none>"

    # Normalize text
    df = df.copy()
    df["text"] = df["text"].astype(str).map(normalize_text)

    # Coerce friction_score; keep NaNs if any
    df["friction_score"] = pd.to_numeric(df["friction_score"], errors="coerce")

    # If no conv id, treat entire dataset as one conversation
    if conv_col is None:
        df["_conv"] = "ALL"
        conv_col = "_conv"

    # If no turn id, preserve file order by adding an index
    if turn_col is None:
        df["_turn"] = np.arange(len(df), dtype=int)
        turn_col = "_turn"
    else:
        df[turn_col] = safe_int_series(df[turn_col])
        # If many NaNs in turn_id, fallback to file order for those rows
        if df[turn_col].isna().any():
            df["_turn_fallback"] = np.arange(len(df), dtype=int)
            # fillna with fallback to keep a stable order
            df[turn_col] = df[turn_col].fillna(df["_turn_fallback"]).astype("Int64")

    # Sort within conversation
    df = df.sort_values([conv_col, turn_col]).reset_index(drop=True)

    # Compute features only for user turns, but we can use assistant turns as context if present.
    # We'll compute user-to-user repetition signals: current user vs previous user in same conversation.
    # Create helper columns
    df["_is_user"] = df["speaker"].astype(str).str.lower().isin(["user", "human", "customer", "client"])

    # Dynamic friction signals (based on previous turn in convo regardless of speaker)
    df["prev_friction_any"] = df.groupby(conv_col)["friction_score"].shift(1)
    df["prev_friction_user"] = df.groupby(conv_col).apply(
        lambda g: g.loc[g["_is_user"], "friction_score"].shift(1).reindex(g.index)
    ).reset_index(level=0, drop=True)

    # Turn index within convo (0-based)
    df["turn_index_in_conv"] = df.groupby(conv_col).cumcount()

    # Cumulative friction (any) and for user-only
    df["cum_friction_any"] = df.groupby(conv_col)["friction_score"].apply(lambda s: s.fillna(0).cumsum())
    df["cum_friction_user"] = df.groupby(conv_col).apply(
        lambda g: (g.loc[g["_is_user"], "friction_score"].fillna(0).cumsum()).reindex(g.index)
    ).reset_index(level=0, drop=True)

    # Delta vs prev (any and user)
    df["delta_friction_any"] = df["friction_score"] - df["prev_friction_any"]
    df["delta_friction_user"] = df["friction_score"] - df["prev_friction_user"]

    # Text dynamics: length and change
    df["len_chars"] = df["text"].map(len)
    df["len_words"] = df["text"].map(lambda x: len(x.split()))
    df["prev_len_words_any"] = df.groupby(conv_col)["len_words"].shift(1)
    df["delta_len_words_any"] = df["len_words"] - df["prev_len_words_any"]

    # Previous user text within convo
    df["prev_user_text"] = df.groupby(conv_col).apply(
        lambda g: g.loc[g["_is_user"], "text"].shift(1).reindex(g.index)
    ).reset_index(level=0, drop=True)

    # Simple repetition: Jaccard overlap user-to-user
    df["jaccard_prev_user"] = [
        jaccard_tokens(t, p) if (isinstance(p, str) and p) else np.nan
        for t, p in zip(df["text"].tolist(), df["prev_user_text"].tolist())
    ]

    # TF-IDF similarity user-to-user (within each conversation) between current user turn and previous user turn.
    # Cheap and good enough to detect "stuckness" / rephrasing.
    tfidf_sims = np.full(len(df), np.nan, dtype=float)

    # We'll do per-conversation vectorization to keep memory sane.
    for conv_id, g in df.groupby(conv_col, sort=False):
        idxs = g.index.to_list()
        # Need at least 2 user turns to compute prev-user similarity
        user_mask = g["_is_user"].to_numpy()
        user_idxs = [i for i, m in zip(idxs, user_mask) if m]
        if len(user_idxs) < 2:
            continue

        texts = df.loc[user_idxs, "text"].tolist()
        # Build TF-IDF on user texts within convo
        vect = TfidfVectorizer(min_df=1, ngram_range=(1, 2))
        X = vect.fit_transform(texts)

        # similarity between consecutive user turns
        # sim(u_k, u_{k-1})
        for k in range(1, len(user_idxs)):
            i_cur = user_idxs[k]
            i_prev = user_idxs[k - 1]
            sim = cosine_similarity(X[k], X[k - 1])[0, 0]
            tfidf_sims[i_cur] = float(sim)

    df["tfidf_sim_prev_user"] = tfidf_sims

    # Heuristic escalation flags
    # "escalation" if friction increases and/or message length increases and/or repetition high
    df["flag_escalation"] = (
        (df["delta_friction_any"].fillna(0) > 0).astype(int)
        + (df["delta_len_words_any"].fillna(0) > 2).astype(int)
        + (df["tfidf_sim_prev_user"].fillna(0) > 0.35).astype(int)
    )

    # Clean helper columns
    df.drop(columns=[c for c in ["_conv", "_turn", "_turn_fallback"] if c in df.columns], inplace=True)
    # keep _is_user? (useful)
    return df, meta


def make_summary(df: pd.DataFrame, out_csv: Path) -> None:
    # Only user turns for interpretation
    d = df[df["_is_user"]].copy()
    d["label"] = pd.to_numeric(d["friction_score"], errors="coerce")

    cols = [
        "turn_index_in_conv",
        "cum_friction_user",
        "delta_friction_user",
        "len_words",
        "delta_len_words_any",
        "jaccard_prev_user",
        "tfidf_sim_prev_user",
        "flag_escalation",
    ]
    agg = d.groupby("label")[cols].agg(["count", "mean", "median"]).reset_index()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(out_csv, index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", required=True, help="Input JSONL (e.g., train_dataset.jsonl or dataset_final_tfm.jsonl)")
    ap.add_argument("--outfile", required=True, help="Output JSONL with features")
    args = ap.parse_args()

    infile = Path(args.infile)
    outfile = Path(args.outfile)

    df = pd.read_json(infile, lines=True)

    df2, meta = compute_dynamic_features(df)

    # Write JSONL output
    records = df2.to_dict(orient="records")
    write_jsonl(outfile, records)

    # Summary artifacts
    summary_csv = outfile.with_suffix("").with_name(outfile.stem + "_summary.csv")
    make_summary(df2, summary_csv)

    sanity_txt = outfile.with_suffix("").with_name(outfile.stem + "_sanity.txt")
    lines = []
    lines.append(f"infile: {infile}\n")
    lines.append(f"rows: {len(df2)}\n")
    lines.append(f"meta: {meta}\n")
    lines.append("\ncolumns:\n")
    lines.append(", ".join(df2.columns.tolist()) + "\n")
    sanity_txt.write_text("".join(lines), encoding="utf-8")

    print(f"✅ Wrote: {outfile}")
    print(f"✅ Summary: {summary_csv}")
    print(f"✅ Sanity: {sanity_txt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
