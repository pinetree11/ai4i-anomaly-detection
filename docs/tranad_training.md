# TranAD Training Guide

This project uses a compact TranAD-style model for AI4I sequence anomaly
detection.

## Important Assumption

AI4I is originally closer to a tabular predictive maintenance dataset than a
true streaming sensor dataset. For TranAD, we explicitly treat `UDI` order as
the time order.

Use this wording in the report:

```text
TranAD was evaluated as a sequence-based experiment by preserving UDI order and
constructing sliding windows.
```

## 1. Create TranAD Sequence Data

```powershell
python -m src.data.preprocess_tranad ^
  --input data/raw/ai4i2020.csv ^
  --output-dir data/processed/tranad ^
  --window-size 16 ^
  --stride 1
```

This creates:

```text
data/processed/tranad/tranad_sequences.npz
```

## 2. Train and Evaluate

```powershell
python -m src.models.run_tranad ^
  --npz-path data/processed/tranad/tranad_sequences.npz ^
  --output-dir results/metrics/tranad ^
  --epochs 30 ^
  --batch-size 128
```

## 3. Output Files

```text
results/metrics/tranad/
  tranad_history.csv
  tranad_test_scores.csv
  tranad_metrics.json
  tranad_model.pt
```

## 4. Notebook

Use this notebook for Colab:

```text
notebooks/time_series/tranad.ipynb
```

## Model Summary

The implementation is a lightweight TranAD-style model:

1. Reconstruct the input window once.
2. Compute residual hint: `abs(x - recon1)`.
3. Reconstruct the input again using the residual hint.
4. Use reconstruction error as anomaly score.

Higher anomaly score means the window is harder to reconstruct as normal.

