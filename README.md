# ClauseLens — Contract Clause Analyzer

Find risky clauses in commercial contracts. Compare TF-IDF + LR, a fine-tuned transformer, and open-source vs commercial LLMs on macro-F1, latency and cost; then a LangGraph agent reviews a whole contract and every flag is checked against the source text by a validator.

**Status:** in progress (M0 setup).

## Data

[CUAD v1](https://github.com/TheAtticusProject/cuad) — The Atticus Project, CC BY 4.0. 510 commercial contracts, 13k+ expert labels across 41 clause categories. Not committed. Run `python scripts/download_cuad.py` to fetch.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_cuad.py
cp .env.example .env   # fill in API keys only when you reach M4
```

## Layout

```
data/            (gitignored)  CUAD JSON + TXT
scripts/         one-off scripts (download, etc.)
src/data.py      segment contracts → clauses, label by span overlap, split by contract
src/baseline.py  TF-IDF + logistic regression (one-vs-rest)
src/finetune.py  small transformer, multi-label (Colab GPU)
src/llm_eval.py  same prompt + JSON schema across models
src/agent/       LangGraph: segment → classify → explain → validate → report
api/main.py      FastAPI POST /analyze
eval/            results tables, perturbation test
tests/           pytest
```

## Milestones

- [x] M0 — Setup
- [x] M1 — Data (segment, label, split) — 43,589 clauses, 91.8% unlabeled, ~10% span-level noise
- [x] M2 — TF-IDF + LR baseline — **test macro-F1 0.686, macro PR-AUC 0.720**
- [x] M3 — Fine-tuned transformer (LegalBERT) — **test macro-F1 0.752, macro PR-AUC 0.772** (+6.6 F1 vs M2)
- [ ] M4 — Open-source vs commercial LLMs
- [ ] M5 — LangGraph agent + validator + FastAPI
- [ ] M6 — Ship (README, CI, pin)

## Limitations

Not legal advice. CUAD is US SEC-filed commercial contracts; coverage of other jurisdictions / contract types is unknown.
