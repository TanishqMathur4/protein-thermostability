# Protein Thermostability Prediction

Predicting protein melting temperature (Tm) from amino-acid sequence alone, using ESM-2
protein language models. Benchmarks frozen embeddings against LoRA fine-tuning
across model scales.

**Data:** FLIP thermostability task via `SaProtHub/Dataset-Thermostability-FLIP`
(5,310 train / 706 val / 706 test). Labels are min-max normalized to 0-1 from an
original range of 40-67 C; recover degrees with `40 + label * 27`. The published
splits are drawn at **70% structure similarity**, so they are already a
structure-dissimilarity benchmark rather than a random split.

**Metrics:** Spearman correlation (primary), RMSE in degrees Celsius.

## Results

Test split (70% structure similarity). Ridge head with `alpha=1.0` held fixed across
every row, so the sequence representation is the only variable.

| Model | Params | Hidden dim | Spearman | RMSE (C) | Status |
|---|---|---|---|---|---|
| Predict the train median | - | - | n/a | 5.76 | reference point |
| Ridge on length + AA composition | - | 21 | 0.4347 | 5.19 | measured |
| Frozen ESM-2 | 8M | 320 | 0.5863 | 4.63 | measured |
| Frozen ESM-2 | 35M | 480 | 0.6265 | 4.44 | measured |
| Frozen ESM-2 | 150M | 640 | — | — | **not run** |
| LoRA ESM-2 | 35M | 480 | — | — | **not run** |
| LoRA ESM-2 | 150M | 640 | — | — | **not run** |

Every cell marked **not run** is empty on purpose. Nothing in this table is
estimated or carried over from another paper. Spearman is `n/a` for the median
predictor because a constant prediction has no rank ordering.

Frozen ESM-2 embeddings beat hand-built features by +0.15 Spearman at just 8M
parameters, with no fine-tuning. Returns then diminish sharply: a 4.4x increase in
model size (8M to 35M) buys +0.04, roughly a third of the previous jump. Before
running 150M, a prediction of 0.65-0.66 was recorded from that trend — a
**pre-registered guess, not a result**, kept here so the eventual number can be
scored against it.

See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the dataset revision, the exact run
commands, the metric definitions, and the known reproducibility gaps.

## What this shows, and what it does not

**The claim.** On a single structure-dissimilarity split of the FLIP human-cell
thermostability task, frozen ESM-2 mean-pooled embeddings with a fixed Ridge head
beat amino-acid composition features, and the gap widens monotonically with model
scale over the two scales measured (8M → 35M). The RMSE gain is legible rather
than cosmetic: predicting the train median scores 5.76 C, composition features
5.19 C, and frozen 35M embeddings 4.44 C, so roughly a quarter of the trivial
baseline's error is removed by a representation that was never trained on this
task.

**What it does not show.**

- **One split, one seed, no error bars.** Each row is a single run on a single
  706-protein test split. No confidence intervals, no repeats, and no
  cross-validation, so a 0.04 Spearman difference is not established as larger
  than run-to-run noise.
- **`alpha` is untuned.** `Ridge(alpha=1.0)` was fixed by choice, to keep the
  representation the only variable. It was not selected on `valid`, which no
  script currently touches, so no row is at its best achievable score.
- **12% of proteins are truncated.** ESM-2's 1022-token limit cuts 618 of 5,310
  train sequences. Whatever signal lives in their C-terminal residues is absent
  from every embedding row, and the hand-feature baseline does see those residues.
- **Scale is confounded with pretraining depth.** The three checkpoints differ in
  width and layer count together; this measures "bigger ESM-2 is better here", not
  which axis of scale is responsible.
- **Not comparable to published FLIP numbers.** Published ESM-2 and SaProt
  Spearman figures on FLIP human-cell (roughly 0.65-0.70) sit on a different
  split, after a different filtering step, with a trained head rather than a fixed
  Ridge. They are deliberately kept out of the table above; quoting them beside
  these rows would be a false comparison.
- **Sequence only.** The structure tokens that ship with this dataset are
  discarded, so this is not a test of structure-aware modeling.
- **150M and LoRA are unrun.** The headline "scaling" story currently rests on two
  points.

## Pipeline

1. `scripts/data.py` — loads the dataset, decodes the interleaved structure-aware
   sequence format (`protein[::2]`), splits on the `stage` column.
2. `scripts/embed.py` — mean-pools ESM-2 final hidden states over each sequence
   (padding masked out) and caches one `.npy` per model and split. Run on a Colab
   T4; `data/` is gitignored since the cache is regenerable in minutes.
3. `scripts/baseline.py` — Ridge on sequence length plus the 20 amino-acid
   fractions. The floor any language model has to clear.
4. `scripts/head.py` — the same Ridge on the cached embeddings. Set `MODEL` to
   `"8M"`, `"35M"` or `"150M"` and rerun.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Scripts are run from inside `scripts/`. Full procedure in
[docs/REPRODUCE.md](docs/REPRODUCE.md).

## References

Cited because each one is load-bearing for the data or the method here.

- Jarzab, A. *et al.* Meltome atlas — thermal proteome stability across the tree
  of life. *Nature Methods* **17**, 495-503 (2020).
  — the original melting-temperature measurements these labels come from.
- Dallago, C. *et al.* FLIP: Benchmark tasks in fitness landscape inference for
  proteins. *NeurIPS 2021 Datasets and Benchmarks Track*; bioRxiv
  2021.11.09.467890. — defines the thermostability task and the human-cell subset.
- Kučera, T. *et al.* ProteinShake: Building datasets and benchmarks for deep
  learning on protein structures. *NeurIPS 2023 Datasets and Benchmarks Track*.
  — source of the 70% structure-similarity split criterion used by SaProtHub.
- Lin, Z. *et al.* Evolutionary-scale prediction of atomic-level protein structure
  with a language model. *Science* (2023). doi:10.1126/science.ade2574
  — the ESM-2 checkpoints used for every embedding row.
- Hu, E. J. *et al.* LoRA: Low-Rank Adaptation of Large Language Models.
  *ICLR 2022*; arXiv:2106.09685. — the fine-tuning method for the planned rows.
