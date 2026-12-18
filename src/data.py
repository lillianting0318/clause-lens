"""CUAD -> clause-level multi-label dataset.

Pipeline:
  1. Segment each contract's `context` into clauses, keeping char offsets.
  2. Label each clause with every target category whose CUAD answer span
     overlaps it meaningfully (>= min(50% of span, 50 chars)).
  3. Split 70/15/15 BY CONTRACT (never by clause) with fixed seed.
  4. Emit JSONL: contract_id, clause_id, split, offset_start, offset_end,
     text, labels.

Run:  python -m src.data
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

# 12 risk-focused categories. Names match CUAD JSON exactly (case-sensitive).
TARGET_CATEGORIES: list[str] = [
    "Governing Law",
    "Non-Compete",
    "Exclusivity",
    "Uncapped Liability",
    "Cap On Liability",
    "Termination For Convenience",
    "Change Of Control",
    "Anti-Assignment",
    "Ip Ownership Assignment",
    "Audit Rights",
    "Liquidated Damages",
    "Renewal Term",
]

MIN_CLAUSE_LEN = 200
MAX_CLAUSE_LEN = 1500
SEED = 42

ROOT = Path(__file__).resolve().parents[1]
CUAD_JSON = ROOT / "data" / "CUAD_v1" / "CUAD_v1.json"
OUT_JSONL = ROOT / "data" / "clauses.jsonl"

# Split before a numbered-section anchor, e.g. " 7.3 Audit" or " 2. Grant".
# Lookbehind requires whitespace; lookahead requires capital letter after the number.
_SECTION_RE = re.compile(r"(?<=\s)(?=\d+(?:\.\d+)*\.?\s+[A-Z])")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_QCAT_RE = re.compile(r'"([^"]+)"')


def _split_points(context: str) -> list[int]:
    """Candidate split points: start, end, after newline runs, before numbered sections."""
    pts = {0, len(context)}
    for m in re.finditer(r"\n+", context):
        pts.add(m.end())
    for m in _SECTION_RE.finditer(context):
        pts.add(m.start())
    return sorted(pts)


def _split_long(text: str, start: int, context: str) -> list[tuple[int, int]]:
    """Split a too-long chunk at sentence boundaries, keeping parts >= MIN_CLAUSE_LEN."""
    end = start + len(text)
    parts: list[tuple[int, int]] = []
    cur = start
    for m in _SENT_RE.finditer(context, cur, end):
        split_pt = m.end()
        if split_pt - cur >= MIN_CLAUSE_LEN and end - split_pt >= MIN_CLAUSE_LEN:
            parts.append((cur, split_pt))
            cur = split_pt
        if end - cur <= MAX_CLAUSE_LEN:
            break
    parts.append((cur, end))
    return parts


def segment_context(context: str) -> list[tuple[int, int, str]]:
    """Return list of (start, end, text). Offsets index into `context`."""
    pts = _split_points(context)

    # Step 1: initial chunks
    chunks: list[tuple[int, int]] = []
    for s, e in zip(pts, pts[1:]):
        if context[s:e].strip():
            chunks.append((s, e))

    # Step 2: merge too-short chunks into the previous one
    merged: list[tuple[int, int]] = []
    for s, e in chunks:
        if merged and (e - s) < MIN_CLAUSE_LEN and (merged[-1][1] - merged[-1][0]) < MAX_CLAUSE_LEN:
            ps, _ = merged[-1]
            merged[-1] = (ps, e)
        else:
            merged.append((s, e))

    # Step 3: split too-long chunks at sentence boundaries
    final: list[tuple[int, int, str]] = []
    for s, e in merged:
        text = context[s:e].strip()
        if len(text) <= MAX_CLAUSE_LEN:
            final.append((s, e, text))
            continue
        for ss, ee in _split_long(text, s, context):
            sub = context[ss:ee].strip()
            if sub:
                final.append((ss, ee, sub))

    return final


def _category_from_question(question: str) -> str | None:
    m = _QCAT_RE.search(question)
    return m.group(1) if m else None


def label_clauses(
    clauses: list[tuple[int, int, str]],
    qas: list[dict],
    targets: set[str],
) -> list[list[str]]:
    """Label each clause with every target category whose answer span overlaps meaningfully."""
    # Flatten answer spans for target categories
    spans: list[tuple[str, int, int]] = []
    for qa in qas:
        cat = _category_from_question(qa["question"])
        if cat not in targets:
            continue
        for ans in qa.get("answers", []):
            start = ans["answer_start"]
            end = start + len(ans["text"])
            spans.append((cat, start, end))

    labels_per_clause: list[list[str]] = []
    for cs, ce, _ in clauses:
        cats: set[str] = set()
        for cat, ss, se in spans:
            overlap = min(ce, se) - max(cs, ss)
            if overlap <= 0:
                continue
            span_len = max(1, se - ss)
            if overlap >= min(span_len * 0.5, 50):
                cats.add(cat)
        labels_per_clause.append(sorted(cats))
    return labels_per_clause


def split_by_contract(contract_ids: list[str], seed: int = SEED) -> dict[str, str]:
    """70/15/15 by contract, deterministic."""
    rng = random.Random(seed)
    shuffled = contract_ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(n * 0.70)
    n_val = int(n * 0.15)
    out: dict[str, str] = {}
    for i, cid in enumerate(shuffled):
        if i < n_train:
            out[cid] = "train"
        elif i < n_train + n_val:
            out[cid] = "val"
        else:
            out[cid] = "test"
    return out


def build_dataset(cuad_json: Path = CUAD_JSON, out_jsonl: Path = OUT_JSONL) -> int:
    data = json.loads(cuad_json.read_text())
    contract_ids = [c["title"] for c in data["data"]]
    splits = split_by_contract(contract_ids)
    targets = set(TARGET_CATEGORIES)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(out_jsonl, "w") as f:
        for contract in data["data"]:
            cid = contract["title"]
            ctx = contract["paragraphs"][0]["context"]
            qas = contract["paragraphs"][0]["qas"]
            clauses = segment_context(ctx)
            labels = label_clauses(clauses, qas, targets)
            for idx, ((s, e, t), labs) in enumerate(zip(clauses, labels)):
                row = {
                    "contract_id": cid,
                    "clause_id": f"{cid}::c{idx:04d}",
                    "split": splits[cid],
                    "offset_start": s,
                    "offset_end": e,
                    "text": t,
                    "labels": labs,
                }
                f.write(json.dumps(row) + "\n")
                n_rows += 1
    print(f"Wrote {n_rows} clauses from {len(data['data'])} contracts to {out_jsonl}")
    return n_rows


if __name__ == "__main__":
    build_dataset()
