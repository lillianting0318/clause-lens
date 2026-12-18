"""Dataset stats for clauses.jsonl.

Run:  python -m src.stats
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.data import OUT_JSONL, TARGET_CATEGORIES


def load(path: Path = OUT_JSONL) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return pd.DataFrame(rows)


def main() -> None:
    df = load()
    print(f"Total clauses: {len(df):,}")
    print(f"Total contracts: {df['contract_id'].nunique()}")
    print()

    # Clauses per contract
    cpc = df.groupby("contract_id").size()
    print("Clauses per contract:")
    print(cpc.describe().round(1).to_string())
    print()

    # Split sizes
    print("Split sizes:")
    for split, g in df.groupby("split"):
        print(f"  {split:5s}: {len(g):>6,} clauses, {g['contract_id'].nunique():>3} contracts")
    print()

    # Label counts per category (overall + per split)
    print(f"{'Category':<32} {'total':>7} {'train':>7} {'val':>7} {'test':>7}")
    label_counter = {s: Counter() for s in ("train", "val", "test")}
    for _, row in df.iterrows():
        for lab in row["labels"]:
            label_counter[row["split"]][lab] += 1
    for cat in TARGET_CATEGORIES:
        tr, va, te = (label_counter[s][cat] for s in ("train", "val", "test"))
        print(f"{cat:<32} {tr+va+te:>7} {tr:>7} {va:>7} {te:>7}")
    print()

    # % clauses with no label
    n_unlabeled = (df["labels"].map(len) == 0).sum()
    print(f"Clauses with no label: {n_unlabeled:,} / {len(df):,} = {n_unlabeled/len(df):.1%}")

    # Multi-label density
    n_multi = (df["labels"].map(len) > 1).sum()
    print(f"Clauses with >1 label: {n_multi:,} / {len(df):,} = {n_multi/len(df):.1%}")

    # Clause length distribution
    df["len"] = df["text"].map(len)
    print()
    print("Clause length (chars):")
    print(df["len"].describe().round(1).to_string())
    short = (df["len"] < 100).sum()
    print(f"  very short (<100 chars): {short:,} ({short/len(df):.1%})")


if __name__ == "__main__":
    main()
