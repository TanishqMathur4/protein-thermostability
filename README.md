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

Test split (70% structure similarity). Ridge head throughout; `alpha` chosen by grid
search on the validation split, independently for every row, so no row is favoured by an
arbitrary hyperparameter.

![Frozen ESM-2 scaling](results/scaling.png)

| Model | Params | Hidden dim | alpha | Spearman | RMSE (C) |
|---|---|---|---|---|---|
| Predict the median | - | - | - | - | 5.76 |
| Ridge on length + 20 AA fractions | - | 21 | 10 | 0.4589 | 5.27 |
| Frozen ESM-2 | 8M | 320 | 3.16 | 0.5717 | 4.70 |
| Frozen ESM-2 | 35M | 480 | 10 | 0.6249 | 4.47 |
| Frozen ESM-2 | 150M | 640 | 1.0 | **0.6407** | **4.35** |
| LoRA ESM-2 | 35M | 480 | | | |
| LoRA ESM-2 | 150M | 640 | | | |

Frozen embeddings from an 8-million-parameter model beat hand-built sequence features by
+0.113 Spearman with no fine-tuning at all. Returns then diminish by roughly half at each
step: +0.053 from 8M to 35M, +0.016 from 35M to 150M, despite each being a ~4x jump in
parameters. Extrapolating, a 650M backbone would be worth on the order of +0.01 — which is
the argument for spending the next compute on fine-tuning rather than on a larger frozen
model.

### Choosing alpha

![Alpha selection curves](results/alpha_curves.png)

Every representation shows the same shape: flat below alpha = 0.1, a broad peak between 1
and 10, and a collapse past 100. The peak is wide enough that scores within the band differ
by less than 0.01, so the selected value is a plateau rather than a sharp optimum. Larger
models score higher at every alpha, not only at their best one.

Tuning slightly *reduced* the two ESM-2 numbers that had been measured at alpha = 1.0
(8M: 0.5863 -> 0.5717; 35M: 0.6265 -> 0.6249) and raised the hand-feature baseline
(0.4347 -> 0.4589). The validation split is a different, harder sample than the test split,
so its best alpha is not the test-optimal one. The tuned numbers are the ones reported:
selecting a hyperparameter by test score is what a validation split exists to prevent.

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
