# TranAD Preprocessing

TranAD is a sequence-based anomaly detection model, so this preprocessing keeps the
original `UDI` order and does not use stratified shuffle split.

## Key Differences From Row-Level Preprocessing

| Item | Row-level preprocessing | TranAD preprocessing |
| --- | --- | --- |
| Split | Stratified 80:20 split | Order-preserving 80:20 split |
| Shuffle | Allowed | Not allowed |
| Training data | Normal rows only for unsupervised models | Normal windows only |
| Label | Row label | Window label, max label inside window |
| Output | CSV rows | NPZ sequence arrays + row CSVs |

## Run

```powershell
python -m src.data.preprocess_tranad ^
  --input data/raw/ai4i2020.csv ^
  --output-dir data/processed/tranad ^
  --window-size 16 ^
  --stride 1
```

## Outputs

```text
data/processed/tranad/
  tranad_sequences.npz
  tranad_train_rows.csv
  tranad_test_rows.csv
  tranad_metadata.json
```

## NPZ Keys

- `X_train_unsup`: normal-only train windows for unsupervised TranAD training
- `X_train_all`: all train windows, useful for debugging
- `y_train_all`: train window labels
- `X_test`: all test windows
- `y_test`: test window labels
- `flags_test`: ambiguity flags for test windows
- `feature_columns`: feature names
- `label_columns`: label names

## Label Rule

A window is anomalous when at least one row inside the window has
`Machine failure = 1`.

Failure type labels are also aggregated by max:

```text
window_label = max(row_labels_inside_window)
```

