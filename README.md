# Protein Thermostability Prediction

Predicting protein melting temperature from amino-acid sequence alone, using ESM-2
protein language models. Benchmarks frozen embeddings against LoRA fine-tuning
across model scales, on both random and structure-dissimilarity splits.

**Data:** FLIP thermostability task (5,310 train / 706 val / 706 test).
Labels are melting temperature in degrees Celsius, originally 40-67C.

**Metrics:** Spearman correlation (primary), RMSE in degrees Celsius.

## Results

| Model | Params | Spearman (random) | RMSE C (random) | Spearman (hard) | RMSE C (hard) |
|---|---|---|---|---|---|
| Ridge on AA composition | - | | | | |
| Frozen ESM-2 | 8M | | | | |
| Frozen ESM-2 | 35M | | | | |
| Frozen ESM-2 | 150M | | | | |
| LoRA ESM-2 | 35M | | | | |
| LoRA ESM-2 | 150M | | | | |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
