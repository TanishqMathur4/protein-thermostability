2026-12-24 — Extracted frozen embeddings on Colab T4 instead of locally.
Rejected: optimizing the local loop with length-sorted batching.
Why: 8 GB shared-memory GPU made the local run ~1 hour; Colab is 2-4 min.
Frozen extraction is a one-time read-only pass, so hardware doesn't affect results.

2026-12-26 — Kept Ridge(alpha=1.0) identical across all frozen rows.
Rejected: tuning alpha per model before collecting raw numbers.
Why: with the head and its hyperparameter fixed, the representation is the only variable, so any change in Spearman is attributable to ESM-2 and nothing else. Alpha tuning on valid comes after, applied uniformly to every row including the baseline.