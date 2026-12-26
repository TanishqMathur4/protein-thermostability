2026-12-24 — Extracted frozen embeddings on Colab T4 instead of locally.
Rejected: optimizing the local loop with length-sorted batching.
Why: 8 GB shared-memory GPU made the local run ~1 hour; Colab is 2-4 min.
Frozen extraction is a one-time read-only pass, so hardware doesn't affect results.

