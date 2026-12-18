"""TF-IDF + one-vs-rest logistic regression baseline.

Pipeline:
  1. Load clauses.jsonl, split into train/val/test (already assigned).
  2. TF-IDF: word 1-2 grams, sublinear_tf, min_df=5.
  3. One LogisticRegression (class_weight="balanced") per target category.
  4. Tune C on val (default threshold 0.5), pick best by val macro-F1.
  5. With best C, tune per-category threshold on val to maximize per-cat F1.
  6. Evaluate on test ONCE: per-category F1, macro-F1, PR-AUC.
  7. Dump top features per category and 10 worst errors.

Test split is touched exactly once, in step 6. No tuning on test.

Run:  python -m src.baseline
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from src.data import OUT_JSONL, TARGET_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
METRICS_JSON = EVAL_DIR / "m2_baseline_metrics.json"
TOP_FEATURES_TXT = EVAL_DIR / "m2_top_features.txt"
WORST_ERRORS_CSV = EVAL_DIR / "m2_worst_errors.csv"

C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0]
THRESH_GRID = np.arange(0.05, 0.96, 0.05)


@dataclass
class SplitData:
    X_text: list[str]
    Y: np.ndarray            # (n, 12) 0/1
    clause_ids: list[str]


def load_splits(path: Path = OUT_JSONL) -> dict[str, SplitData]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    df = pd.DataFrame(rows)
    out: dict[str, SplitData] = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split].reset_index(drop=True)
        Y = np.zeros((len(sub), len(TARGET_CATEGORIES)), dtype=np.int8)
        cat2idx = {c: i for i, c in enumerate(TARGET_CATEGORIES)}
        for i, labs in enumerate(sub["labels"]):
            for lab in labs:
                Y[i, cat2idx[lab]] = 1
        out[split] = SplitData(
            X_text=sub["text"].tolist(),
            Y=Y,
            clause_ids=sub["clause_id"].tolist(),
        )
    return out


def fit_vectorizer(train_text: Iterable[str]) -> TfidfVectorizer:
    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.9,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
    )
    vec.fit(train_text)
    return vec


def fit_per_category_lr(X, Y, C: float) -> list[LogisticRegression]:
    models = []
    for k in range(Y.shape[1]):
        clf = LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=1000,
            solver="liblinear",
            n_jobs=None,
        )
        clf.fit(X, Y[:, k])
        models.append(clf)
    return models


def predict_proba(models: list[LogisticRegression], X) -> np.ndarray:
    P = np.zeros((X.shape[0], len(models)))
    for k, clf in enumerate(models):
        # P(class=1)
        P[:, k] = clf.predict_proba(X)[:, 1]
    return P


def eval_at_thresholds(P: np.ndarray, Y: np.ndarray, thresholds: np.ndarray) -> dict:
    """Return per-category F1 and macro-F1 at the given per-category thresholds."""
    preds = (P >= thresholds[np.newaxis, :]).astype(np.int8)
    per_f1 = [f1_score(Y[:, k], preds[:, k], zero_division=0) for k in range(Y.shape[1])]
    macro = float(np.mean(per_f1))
    return {"per_f1": per_f1, "macro_f1": macro}


def tune_C(train: SplitData, val: SplitData, vec: TfidfVectorizer) -> tuple[float, list[LogisticRegression]]:
    X_tr = vec.transform(train.X_text)
    X_va = vec.transform(val.X_text)
    best_C, best_macro, best_models = None, -1.0, None
    print("Tuning C on val (threshold=0.5):")
    for C in C_GRID:
        models = fit_per_category_lr(X_tr, train.Y, C)
        P_va = predict_proba(models, X_va)
        res = eval_at_thresholds(P_va, val.Y, np.full(len(TARGET_CATEGORIES), 0.5))
        print(f"  C={C:<5}  val macro-F1={res['macro_f1']:.3f}")
        if res["macro_f1"] > best_macro:
            best_macro, best_C, best_models = res["macro_f1"], C, models
    print(f"-> best C={best_C} (val macro-F1={best_macro:.3f})")
    return best_C, best_models


def tune_thresholds(P_val: np.ndarray, Y_val: np.ndarray) -> np.ndarray:
    """Per-category threshold that maximizes val F1."""
    ths = np.full(Y_val.shape[1], 0.5)
    for k in range(Y_val.shape[1]):
        best_t, best_f1 = 0.5, -1.0
        for t in THRESH_GRID:
            pred = (P_val[:, k] >= t).astype(np.int8)
            f1 = f1_score(Y_val[:, k], pred, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        ths[k] = best_t
    return ths


def top_features(vec: TfidfVectorizer, models: list[LogisticRegression], k: int = 20) -> dict[str, list[str]]:
    feature_names = np.array(vec.get_feature_names_out())
    out: dict[str, list[str]] = {}
    for i, cat in enumerate(TARGET_CATEGORIES):
        coefs = models[i].coef_.ravel()
        top_idx = np.argsort(coefs)[-k:][::-1]
        out[cat] = [feature_names[j] for j in top_idx]
    return out


def worst_errors(
    P_test: np.ndarray,
    Y_test: np.ndarray,
    thresholds: np.ndarray,
    clause_ids: list[str],
    texts: list[str],
    k: int = 10,
) -> pd.DataFrame:
    """High-confidence false positives + high-margin false negatives, mixed."""
    rows = []
    preds = (P_test >= thresholds[np.newaxis, :]).astype(np.int8)
    for i in range(len(clause_ids)):
        for c, cat in enumerate(TARGET_CATEGORIES):
            if preds[i, c] == 1 and Y_test[i, c] == 0:
                rows.append({
                    "type": "FP",
                    "category": cat,
                    "clause_id": clause_ids[i],
                    "prob": float(P_test[i, c]),
                    "margin": float(P_test[i, c] - thresholds[c]),
                    "text": texts[i][:400],
                })
            elif preds[i, c] == 0 and Y_test[i, c] == 1:
                rows.append({
                    "type": "FN",
                    "category": cat,
                    "clause_id": clause_ids[i],
                    "prob": float(P_test[i, c]),
                    "margin": float(thresholds[c] - P_test[i, c]),
                    "text": texts[i][:400],
                })
    df = pd.DataFrame(rows)
    # Rank by margin (worst = largest margin)
    df = df.sort_values("margin", ascending=False)
    top = pd.concat([
        df[df["type"] == "FP"].head(k // 2),
        df[df["type"] == "FN"].head(k - k // 2),
    ])
    return top


def main() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    train, val, test = splits["train"], splits["val"], splits["test"]
    print(f"train={len(train.X_text):,}  val={len(val.X_text):,}  test={len(test.X_text):,}")

    print("\n[1/4] Fit TF-IDF on train...")
    vec = fit_vectorizer(train.X_text)
    print(f"  vocab size = {len(vec.vocabulary_):,}")

    print("\n[2/4] Tune C on val...")
    best_C, models = tune_C(train, val, vec)

    print("\n[3/4] Tune per-category thresholds on val...")
    X_va = vec.transform(val.X_text)
    P_va = predict_proba(models, X_va)
    thresholds = tune_thresholds(P_va, val.Y)
    for cat, t in zip(TARGET_CATEGORIES, thresholds):
        print(f"  {cat:<32} t={t:.2f}")

    # Val macro-F1 at tuned thresholds (sanity)
    val_res = eval_at_thresholds(P_va, val.Y, thresholds)
    print(f"  val macro-F1 @ tuned = {val_res['macro_f1']:.3f}")

    print("\n[4/4] FINAL test eval (test touched once)...")
    X_te = vec.transform(test.X_text)
    P_te = predict_proba(models, X_te)
    test_res = eval_at_thresholds(P_te, test.Y, thresholds)
    pr_auc = [average_precision_score(test.Y[:, k], P_te[:, k]) if test.Y[:, k].any() else float("nan")
              for k in range(len(TARGET_CATEGORIES))]

    print(f"\n{'Category':<32} {'F1':>6} {'PR-AUC':>8} {'support':>8}")
    for cat, f1, ap, sup in zip(TARGET_CATEGORIES, test_res["per_f1"], pr_auc, test.Y.sum(axis=0)):
        print(f"{cat:<32} {f1:>6.3f} {ap:>8.3f} {int(sup):>8}")
    print(f"{'MACRO-F1':<32} {test_res['macro_f1']:>6.3f}")
    print(f"{'macro PR-AUC':<32} {float(np.nanmean(pr_auc)):>6.3f}")

    # Persist metrics
    METRICS_JSON.write_text(json.dumps({
        "best_C": best_C,
        "thresholds": {c: float(t) for c, t in zip(TARGET_CATEGORIES, thresholds)},
        "val_macro_f1": val_res["macro_f1"],
        "test_macro_f1": test_res["macro_f1"],
        "test_per_f1": dict(zip(TARGET_CATEGORIES, test_res["per_f1"])),
        "test_pr_auc": dict(zip(TARGET_CATEGORIES, [float(x) for x in pr_auc])),
        "test_macro_pr_auc": float(np.nanmean(pr_auc)),
        "test_support": {c: int(s) for c, s in zip(TARGET_CATEGORIES, test.Y.sum(axis=0))},
        "vocab_size": len(vec.vocabulary_),
    }, indent=2))
    print(f"\nMetrics -> {METRICS_JSON}")

    # Top features
    top = top_features(vec, models, k=20)
    with open(TOP_FEATURES_TXT, "w") as f:
        for cat in TARGET_CATEGORIES:
            f.write(f"=== {cat} ===\n")
            f.write(", ".join(top[cat]) + "\n\n")
    print(f"Top features -> {TOP_FEATURES_TXT}")

    # Worst errors
    errs = worst_errors(P_te, test.Y, thresholds, test.clause_ids, test.X_text, k=10)
    errs.to_csv(WORST_ERRORS_CSV, index=False)
    print(f"Worst errors -> {WORST_ERRORS_CSV}")


if __name__ == "__main__":
    main()
