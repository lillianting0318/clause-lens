"""M3: fine-tune a small transformer for multi-label clause classification.

Same data, splits, metrics and threshold tuning as the M2 baseline, so the two are directly comparable.

Pipeline:
  1. Load clauses.jsonl (train/val/test already assigned by contract in M1).
  2. Tokenize (max_len tokens; longer clauses are truncated, and the truncation rate is reported).
  3. Train an encoder with a 12-way sigmoid head and weighted BCE (pos_weight handles class imbalance).
  4. After every epoch, score val with macro PR-AUC (threshold-free); keep the best epoch.
  5. Tune a per-category threshold on val (same grid as M2).
  6. Evaluate on test ONCE: per-category F1, macro-F1, PR-AUC; compare with M2.
  7. Measure CPU latency per clause; save test probabilities for M4.

Test split is touched exactly once, in step 6. No tuning on test.

Run (Colab GPU):  python -m src.finetune
Quick smoke test:  python -m src.finetune --max-train 300 --max-eval 200 --epochs 1
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.baseline import EVAL_DIR, eval_at_thresholds, load_splits, tune_thresholds, worst_errors
from src.data import SEED, TARGET_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "m3_finetune"
METRICS_JSON = EVAL_DIR / "m3_finetune_metrics.json"
M2_METRICS_JSON = EVAL_DIR / "m2_baseline_metrics.json"
COMPARISON_MD = EVAL_DIR / "m3_comparison.md"
WORST_ERRORS_CSV = EVAL_DIR / "m3_worst_errors.csv"
TEST_PROBS_NPY = EVAL_DIR / "m3_test_probs.npy"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pos_weights(Y: np.ndarray, cap: float = 20.0) -> torch.Tensor:
    """neg/pos per category, square-rooted and capped: pushes rare labels up without exploding the loss."""
    pos = Y.sum(axis=0).clip(min=1)
    neg = len(Y) - pos
    return torch.tensor(np.sqrt(neg / pos).clip(max=cap), dtype=torch.float32)


def encode(tokenizer, texts: list[str], max_len: int) -> tuple[list[dict], float]:
    enc = tokenizer(texts, truncation=True, max_length=max_len)
    full = tokenizer(texts, truncation=False)["input_ids"]
    truncated = float(np.mean([len(ids) > max_len for ids in full]))
    items = [{k: enc[k][i] for k in enc.keys()} for i in range(len(texts))]
    return items, truncated


def make_loader(items: list[dict], Y: np.ndarray | None, tokenizer, batch_size: int, shuffle: bool) -> DataLoader:
    """Batches of similar length (less padding = faster). Shuffle the order of batches, not their contents."""
    order = np.argsort([len(it["input_ids"]) for it in items])
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.shuffle(batches)

    def collate(idx):
        batch = tokenizer.pad([items[i] for i in idx], return_tensors="pt")
        if Y is not None:
            batch["labels"] = torch.tensor(Y[idx], dtype=torch.float32)
        batch["idx"] = torch.tensor(idx)
        return batch

    return DataLoader(batches, batch_size=None, shuffle=False, collate_fn=collate)


@torch.no_grad()
def predict(model, loader: DataLoader, n: int, device: str) -> np.ndarray:
    model.eval()
    P = np.zeros((n, len(TARGET_CATEGORIES)), dtype=np.float32)
    for batch in loader:
        idx = batch.pop("idx").numpy()
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(**batch).logits
        P[idx] = torch.sigmoid(logits.float()).cpu().numpy()
    return P


def macro_pr_auc(Y: np.ndarray, P: np.ndarray) -> float:
    aps = [average_precision_score(Y[:, k], P[:, k]) for k in range(Y.shape[1]) if Y[:, k].any()]
    return float(np.mean(aps))


def train(model, train_loader, val_loader, val_Y, n_val, args, device, pw) -> tuple[list[dict], int]:
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw.to(device))
    history, best_score, best_epoch = [], -1.0, -1
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(train_loader, 1):
            batch.pop("idx")
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 200 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {running / step:.4f}")

        P_val = predict(model, val_loader, n_val, device)
        score = macro_pr_auc(val_Y, P_val)
        f1_05 = eval_at_thresholds(P_val, val_Y, np.full(len(TARGET_CATEGORIES), 0.5))["macro_f1"]
        history.append({"epoch": epoch, "train_loss": running / len(train_loader),
                        "val_macro_pr_auc": score, "val_macro_f1_at_0.5": f1_05,
                        "minutes": (time.time() - t0) / 60})
        print(f"epoch {epoch}: train loss {running / len(train_loader):.4f}  "
              f"val macro PR-AUC {score:.3f}  val macro-F1@0.5 {f1_05:.3f}  ({history[-1]['minutes']:.1f} min)")
        if score > best_score:
            best_score, best_epoch = score, epoch
            model.save_pretrained(MODEL_DIR)
            print(f"  -> best so far, saved to {MODEL_DIR}")
    return history, best_epoch


@torch.no_grad()
def cpu_latency_ms(model, tokenizer, texts: list[str], max_len: int, n: int = 100) -> dict:
    """Batch size 1 on CPU: what one clause costs when there is no GPU."""
    model = model.to("cpu").eval()
    times = []
    for text in texts[:n]:
        t0 = time.perf_counter()
        enc = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
        model(**enc)
        times.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "n": len(times), "threads": torch.get_num_threads()}


def comparison_table(m3: dict) -> str:
    lines = ["# M3 vs M2 (test set, thresholds tuned on val)", ""]
    m2 = json.loads(M2_METRICS_JSON.read_text()) if M2_METRICS_JSON.exists() else None
    if m2 is None:
        lines.append("_M2 metrics not found; run `python -m src.baseline` first to fill the M2 columns._")
        lines.append("")
    lines += ["| Category | Support | M2 F1 | M3 F1 | M2 PR-AUC | M3 PR-AUC |", "|---|---:|---:|---:|---:|---:|"]
    for c in TARGET_CATEGORIES:
        m2f = f"{m2['test_per_f1'][c]:.3f}" if m2 else "–"
        m2a = f"{m2['test_pr_auc'][c]:.3f}" if m2 else "–"
        lines.append(f"| {c} | {m3['test_support'][c]} | {m2f} | {m3['test_per_f1'][c]:.3f} | "
                     f"{m2a} | {m3['test_pr_auc'][c]:.3f} |")
    m2mf = f"{m2['test_macro_f1']:.3f}" if m2 else "–"
    m2ma = f"{m2['test_macro_pr_auc']:.3f}" if m2 else "–"
    lines.append(f"| **Macro** | | **{m2mf}** | **{m3['test_macro_f1']:.3f}** | "
                 f"**{m2ma}** | **{m3['test_macro_pr_auc']:.3f}** |")
    lat = m3["cpu_latency"]
    lines += ["", f"Model: `{m3['model']}`, max_len {m3['max_len']}, best epoch {m3['best_epoch']}/{m3['epochs']}, "
              f"train time {m3['train_minutes']:.0f} min on {m3['device_name']}.",
              f"CPU latency (batch 1, {lat['threads']} threads): p50 {lat['p50_ms']:.0f} ms, p95 {lat['p95_ms']:.0f} ms per clause.",
              f"Truncated clauses: {m3['truncated_rate'] * 100:.1f}% of test."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nlpaueb/legal-bert-base-uncased")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-train", type=int, default=None, help="subsample train (smoke test only)")
    ap.add_argument("--max-eval", type=int, default=None, help="subsample val/test (smoke test only)")
    args = ap.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"device: {device_name}")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_splits()
    train_s, val_s, test_s = splits["train"], splits["val"], splits["test"]
    if args.max_train:
        train_s.X_text, train_s.Y = train_s.X_text[:args.max_train], train_s.Y[:args.max_train]
    if args.max_eval:
        for s in (val_s, test_s):
            s.X_text, s.Y, s.clause_ids = s.X_text[:args.max_eval], s.Y[:args.max_eval], s.clause_ids[:args.max_eval]
    print(f"train={len(train_s.X_text):,}  val={len(val_s.X_text):,}  test={len(test_s.X_text):,}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tr_items, tr_trunc = encode(tokenizer, train_s.X_text, args.max_len)
    va_items, _ = encode(tokenizer, val_s.X_text, args.max_len)
    te_items, te_trunc = encode(tokenizer, test_s.X_text, args.max_len)
    print(f"truncated at {args.max_len} tokens: train {tr_trunc * 100:.1f}%  test {te_trunc * 100:.1f}%")

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(TARGET_CATEGORIES), problem_type="multi_label_classification",
        id2label=dict(enumerate(TARGET_CATEGORIES)), label2id={c: i for i, c in enumerate(TARGET_CATEGORIES)},
        ignore_mismatched_sizes=True,  # replace any existing head with a fresh 12-label one
    ).to(device)

    pw = pos_weights(train_s.Y)
    print("pos_weight:", {c: round(float(w), 1) for c, w in zip(TARGET_CATEGORIES, pw)})

    train_loader = make_loader(tr_items, train_s.Y, tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(va_items, None, tokenizer, args.batch_size * 2, shuffle=False)
    test_loader = make_loader(te_items, None, tokenizer, args.batch_size * 2, shuffle=False)

    t0 = time.time()
    history, best_epoch = train(model, train_loader, val_loader, val_s.Y, len(va_items), args, device, pw)
    train_minutes = (time.time() - t0) / 60

    # Reload the best epoch, then tune thresholds on val.
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    tokenizer.save_pretrained(MODEL_DIR)
    P_val = predict(model, val_loader, len(va_items), device)
    thresholds = tune_thresholds(P_val, val_s.Y)
    val_res = eval_at_thresholds(P_val, val_s.Y, thresholds)
    print(f"\nbest epoch {best_epoch}; val macro-F1 @ tuned thresholds = {val_res['macro_f1']:.3f}")

    # FINAL test eval (test touched once).
    P_te = predict(model, test_loader, len(te_items), device)
    test_res = eval_at_thresholds(P_te, test_s.Y, thresholds)
    pr_auc = [average_precision_score(test_s.Y[:, k], P_te[:, k]) if test_s.Y[:, k].any() else float("nan")
              for k in range(len(TARGET_CATEGORIES))]
    print(f"\n{'Category':<32} {'F1':>6} {'PR-AUC':>8} {'support':>8}")
    for cat, f1, ap_, sup in zip(TARGET_CATEGORIES, test_res["per_f1"], pr_auc, test_s.Y.sum(axis=0)):
        print(f"{cat:<32} {f1:>6.3f} {ap_:>8.3f} {int(sup):>8}")
    print(f"{'MACRO-F1':<32} {test_res['macro_f1']:>6.3f}")
    print(f"{'macro PR-AUC':<32} {float(np.nanmean(pr_auc)):>6.3f}")

    np.save(TEST_PROBS_NPY, P_te)
    worst_errors(P_te, test_s.Y, thresholds, test_s.clause_ids, test_s.X_text, k=10).to_csv(WORST_ERRORS_CSV, index=False)

    print("\nMeasuring CPU latency (batch 1)...")
    latency = cpu_latency_ms(model, tokenizer, test_s.X_text, args.max_len)
    print(f"  p50 {latency['p50_ms']:.0f} ms, p95 {latency['p95_ms']:.0f} ms per clause")

    metrics = {
        "model": args.model, "max_len": args.max_len, "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "best_epoch": best_epoch, "history": history, "train_minutes": train_minutes,
        "device_name": device_name, "truncated_rate": te_trunc,
        "pos_weight": {c: float(w) for c, w in zip(TARGET_CATEGORIES, pw)},
        "thresholds": {c: float(t) for c, t in zip(TARGET_CATEGORIES, thresholds)},
        "val_macro_f1": val_res["macro_f1"],
        "test_macro_f1": test_res["macro_f1"],
        "test_per_f1": dict(zip(TARGET_CATEGORIES, test_res["per_f1"])),
        "test_pr_auc": dict(zip(TARGET_CATEGORIES, [float(x) for x in pr_auc])),
        "test_macro_pr_auc": float(np.nanmean(pr_auc)),
        "test_support": {c: int(s) for c, s in zip(TARGET_CATEGORIES, test_s.Y.sum(axis=0))},
        "cpu_latency": latency,
        "subsampled": bool(args.max_train or args.max_eval),
    }
    METRICS_JSON.write_text(json.dumps(metrics, indent=2))
    COMPARISON_MD.write_text(comparison_table(metrics))
    print(f"\nMetrics -> {METRICS_JSON}\nComparison -> {COMPARISON_MD}\nModel -> {MODEL_DIR}")


if __name__ == "__main__":
    main()
