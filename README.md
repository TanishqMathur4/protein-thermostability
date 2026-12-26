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

| Model | Params | Hidden dim | Spearman | RMSE (C) |
|---|---|---|---|---|
| Predict the median | - | - | - | 5.76 |
| Ridge on length + AA composition | - | 21 | 0.4347 | 5.19 |
| Frozen ESM-2 | 8M | 320 | 0.5863 | 4.63 |
| Frozen ESM-2 | 35M | 480 | 0.6265 | 4.44 |
| Frozen ESM-2 | 150M | 640 | | |
| LoRA ESM-2 | 35M | 480 | | |
| LoRA ESM-2 | 150M | 640 | | |

Frozen ESM-2 embeddings beat hand-built features by +0.15 Spearman at just 8M
parameters, with no fine-tuning. Returns then diminish sharply: a 4.4x increase in
model size (8M to 35M) buys +0.04, roughly a third of the previous jump.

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
