# M3 vs M2 (test set, thresholds tuned on val)

| Category | Support | M2 F1 | M3 F1 | M2 PR-AUC | M3 PR-AUC |
|---|---:|---:|---:|---:|---:|
| Governing Law | 68 | 0.943 | 0.963 | 0.981 | 0.981 |
| Non-Compete | 31 | 0.462 | 0.613 | 0.489 | 0.556 |
| Exclusivity | 57 | 0.433 | 0.619 | 0.483 | 0.660 |
| Uncapped Liability | 33 | 0.712 | 0.732 | 0.786 | 0.722 |
| Cap On Liability | 93 | 0.758 | 0.800 | 0.800 | 0.828 |
| Termination For Convenience | 33 | 0.607 | 0.698 | 0.685 | 0.736 |
| Change Of Control | 33 | 0.494 | 0.625 | 0.479 | 0.679 |
| Anti-Assignment | 91 | 0.807 | 0.833 | 0.812 | 0.860 |
| Ip Ownership Assignment | 46 | 0.660 | 0.705 | 0.654 | 0.754 |
| Audit Rights | 68 | 0.722 | 0.791 | 0.782 | 0.837 |
| Liquidated Damages | 15 | 0.786 | 0.750 | 0.786 | 0.749 |
| Renewal Term | 34 | 0.853 | 0.896 | 0.907 | 0.907 |
| **Macro** | | **0.686** | **0.752** | **0.720** | **0.772** |

Model: `nlpaueb/legal-bert-base-uncased`, max_len 384, best epoch 2/3, train time 14 min on Tesla T4.
CPU latency (batch 1, 1 threads): p50 276 ms, p95 639 ms per clause.
Truncated clauses: 1.2% of test.
