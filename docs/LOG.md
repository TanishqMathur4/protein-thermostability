2026-12-24 — Extracted frozen embeddings on Colab T4 instead of locally.
Rejected: optimizing the local loop with length-sorted batching.
Why: 8 GB shared-memory GPU made the local run ~1 hour; Colab is 2-4 min.
Frozen extraction is a one-time read-only pass, so hardware doesn't affect results.

2026-12-26 — Kept Ridge(alpha=1.0) identical across all frozen rows.
Rejected: tuning alpha per model before collecting raw numbers.
Why: with the head and its hyperparameter fixed, the representation is the only variable, so any change in Spearman is attributable to ESM-2 and nothing else. Alpha tuning on valid comes after, applied uniformly to every row including the baseline.2026-12-26 — Relabelled the README results table to a single structure-similarity split.
Rejected: the original "random" vs "hard" column pair.
Why: SaProtHub re-split this dataset at 70% structure similarity before publishing it,
so the shipped splits are already a structure-dissimilarity benchmark. There was never a
random split to compare against, and every number collected so far belonged in the
"hard" column. Published FLIP human-cell numbers are therefore not directly comparable.

2026-12-26 — Held Ridge(alpha=1.0) identical across all frozen rows for the first pass.
Rejected: tuning alpha per model before collecting raw numbers.
Why: with the head and its hyperparameter fixed, the sequence representation is the only
variable, so any change in Spearman is attributable to ESM-2 and nothing else.

2026-12-27 — Chose alpha on the validation split, uniformly for every row.
Rejected: keeping alpha=1.0 because it happened to score better on test.
Why: alpha=1.0 was arbitrary, and 21 hand-built columns and 640 embedding columns do not
want the same regularization strength. Until alpha is chosen fairly per row, part of the
gap between rows could be "1.0 suited one representation better" rather than a real
difference. Tuned 35M came out marginally below the untuned run (Spearman 0.6249 vs
0.6265, RMSE 4.473 vs 4.44 C); the tuned number is the one reported. A 706-protein
validation set gives a noisy pick, and a 0.0016 Spearman gap is inside that noise — the
task is close to insensitive to alpha. Selecting a hyperparameter by test score is the
practice that validation splits exist to prevent, so the lower honest number stands.

2026-12-28 — Completed alpha selection for all four frozen rows and reported the tuned
numbers. Chosen alpha: 10 (hand features), 3.16 (8M), 10 (35M), 1.0 (150M).
Rejected: reporting the better of the tuned and untuned score per row.
Why: every peak sits in the interior of the logspace(-3, 3, 13) grid with room on both
sides, so the grid is adequate and the picks are trustworthy. Tuning lowered the two
ESM-2 rows that had been measured at alpha=1.0 (8M 0.5863 -> 0.5717, 35M 0.6265 -> 0.6249)
and raised the baseline (0.4347 -> 0.4589), which narrows the headline gap from +0.152 to
+0.113 — a less flattering but defensible comparison. Mixing tuned and untuned numbers in
one table, or picking whichever is higher per row, would be test-set selection by a
different route.

2026-12-28 — Added results/scaling.png and results/alpha_curves.png, embedded in the README.
Rejected: a results table with no figure.
Why: the diminishing-returns shape is the project's finding and a table does not show a
shape. The scaling figure also carries the argument for moving to LoRA rather than to a
larger frozen backbone.
