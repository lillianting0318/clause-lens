"""Sample 50 clauses (25 labeled + 25 unlabeled) for manual label inspection.

Writes eval/manual_check.csv. Open in Excel/Numbers, fill the three error-type
columns on each row:
  - bad_cut         : the segmenter split a real clause in half
  - overlap_error   : labels bled across neighboring clauses
  - missing_label   : true clause of a target category not caught (unlabeled)
  - wrong_label     : labeled with a category that doesn't fit

Use Y / N / blank. Count them up and report in README.

Run:  python scripts/sample_for_check.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import OUT_JSONL  # noqa: E402

OUT_CSV = Path(__file__).resolve().parents[1] / "eval" / "manual_check.csv"
N_PER_STRATUM = 25
SEED = 42


def main() -> None:
    rows = [json.loads(line) for line in OUT_JSONL.read_text().splitlines()]
    labeled = [r for r in rows if r["labels"]]
    unlabeled = [r for r in rows if not r["labels"]]

    rng = random.Random(SEED)
    sample = rng.sample(labeled, N_PER_STRATUM) + rng.sample(unlabeled, N_PER_STRATUM)
    rng.shuffle(sample)  # mix so you don't know which stratum you're in

    df = pd.DataFrame(sample)[
        ["clause_id", "split", "offset_start", "offset_end", "labels", "text"]
    ]
    df["labels"] = df["labels"].map(lambda xs: ", ".join(xs))
    df["bad_cut"] = ""
    df["overlap_error"] = ""
    df["missing_label"] = ""
    df["wrong_label"] = ""
    df["notes"] = ""

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} clauses to {OUT_CSV}")
    print(f"  labeled:   {sum(1 for r in sample if r['labels'])}")
    print(f"  unlabeled: {sum(1 for r in sample if not r['labels'])}")


if __name__ == "__main__":
    main()
