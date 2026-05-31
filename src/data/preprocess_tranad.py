from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_enc",
    "Temp_diff",
    "Power",
    "Strain",
    "Tool_wear_in_warning",
]

LABEL_COLUMNS = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
FLAG_COLUMNS = ["is_unexplained_failure", "is_warning_only"]


def add_label_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Preserve label ambiguity as explicit analysis flags."""
    out = df.copy()
    type_sum = out[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(axis=1)
    out["is_unexplained_failure"] = (
        (out["Machine failure"] == 1) & (type_sum == 0)
    ).astype(int)
    out["is_warning_only"] = (
        (out["Machine failure"] == 0) & (type_sum > 0)
    ).astype(int)
    return out


def add_tranad_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain features while keeping one scalar column per feature."""
    out = df.copy()
    out["Type_enc"] = out["Type"].map({"L": 0, "M": 1, "H": 2}).astype(float)
    out["Temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["Power"] = (
        out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    )
    out["Strain"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    out["Tool_wear_in_warning"] = out["Tool wear [min]"].between(200, 240).astype(int)
    return out


def make_windows(
    x: np.ndarray,
    labels: np.ndarray,
    flags: np.ndarray,
    window_size: int,
    stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build sequence windows and aggregate labels by max within each window."""
    x_windows = []
    y_windows = []
    flag_windows = []
    end_indices = []

    for start in range(0, len(x) - window_size + 1, stride):
        end = start + window_size
        x_windows.append(x[start:end])
        y_windows.append(labels[start:end].max(axis=0))
        flag_windows.append(flags[start:end].max(axis=0))
        end_indices.append(end - 1)

    return (
        np.asarray(x_windows, dtype=np.float32),
        np.asarray(y_windows, dtype=np.int64),
        np.asarray(flag_windows, dtype=np.int64),
        np.asarray(end_indices, dtype=np.int64),
    )


def preprocess_tranad(
    input_path: str | Path,
    output_dir: str | Path,
    split_ratio: float = 0.8,
    window_size: int = 16,
    stride: int = 1,
) -> dict:
    """Create order-preserving train/test sequence arrays for TranAD."""
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)
    df.columns = [col.replace("\ufeff", "") for col in df.columns]
    df = df.sort_values("UDI").reset_index(drop=True)
    df = add_label_flags(add_tranad_features(df))

    split_idx = int(len(df) * split_ratio)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    scaler = StandardScaler()
    x_train_row = scaler.fit_transform(train_df[FEATURE_COLUMNS])
    x_test_row = scaler.transform(test_df[FEATURE_COLUMNS])

    y_train_row = train_df[LABEL_COLUMNS].to_numpy(dtype=np.int64)
    y_test_row = test_df[LABEL_COLUMNS].to_numpy(dtype=np.int64)
    flags_train_row = train_df[FLAG_COLUMNS].to_numpy(dtype=np.int64)
    flags_test_row = test_df[FLAG_COLUMNS].to_numpy(dtype=np.int64)

    x_train_all, y_train_all, flags_train, train_end_idx = make_windows(
        x_train_row, y_train_row, flags_train_row, window_size, stride
    )
    x_test, y_test, flags_test, test_end_idx = make_windows(
        x_test_row, y_test_row, flags_test_row, window_size, stride
    )

    train_normal_mask = y_train_all[:, 0] == 0
    x_train_unsup = x_train_all[train_normal_mask]

    np.savez_compressed(
        output_dir / "tranad_sequences.npz",
        X_train_unsup=x_train_unsup,
        X_train_all=x_train_all,
        y_train_all=y_train_all,
        flags_train=flags_train,
        train_end_idx=train_end_idx,
        X_test=x_test,
        y_test=y_test,
        flags_test=flags_test,
        test_end_idx=test_end_idx,
        feature_columns=np.asarray(FEATURE_COLUMNS),
        label_columns=np.asarray(LABEL_COLUMNS),
        flag_columns=np.asarray(FLAG_COLUMNS),
    )

    train_row_out = train_df[["UDI"] + FEATURE_COLUMNS + LABEL_COLUMNS + FLAG_COLUMNS].copy()
    test_row_out = test_df[["UDI"] + FEATURE_COLUMNS + LABEL_COLUMNS + FLAG_COLUMNS].copy()
    train_row_out[FEATURE_COLUMNS] = x_train_row
    test_row_out[FEATURE_COLUMNS] = x_test_row
    train_row_out.to_csv(output_dir / "tranad_train_rows.csv", index=False)
    test_row_out.to_csv(output_dir / "tranad_test_rows.csv", index=False)

    metadata = {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "split_ratio": split_ratio,
        "split_policy": "order_preserving_by_UDI_no_shuffle",
        "split_idx": split_idx,
        "window_size": window_size,
        "stride": stride,
        "feature_columns": FEATURE_COLUMNS,
        "label_columns": LABEL_COLUMNS,
        "flag_columns": FLAG_COLUMNS,
        "row_shapes": {
            "train_rows": list(train_df.shape),
            "test_rows": list(test_df.shape),
        },
        "sequence_shapes": {
            "X_train_unsup": list(x_train_unsup.shape),
            "X_train_all": list(x_train_all.shape),
            "y_train_all": list(y_train_all.shape),
            "X_test": list(x_test.shape),
            "y_test": list(y_test.shape),
        },
        "failure_rates": {
            "train_row": float(train_df["Machine failure"].mean()),
            "test_row": float(test_df["Machine failure"].mean()),
            "train_window_all": float(y_train_all[:, 0].mean()),
            "test_window": float(y_test[:, 0].mean()),
        },
        "normal_train_window_count": int(train_normal_mask.sum()),
        "anomaly_train_window_count": int((~train_normal_mask).sum()),
    }

    with open(output_dir / "tranad_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess AI4I data for TranAD.")
    parser.add_argument("--input", default="data/raw/ai4i2020.csv")
    parser.add_argument("--output-dir", default="data/processed/tranad")
    parser.add_argument("--split-ratio", type=float, default=0.8)
    parser.add_argument("--window-size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = preprocess_tranad(
        input_path=args.input,
        output_dir=args.output_dir,
        split_ratio=args.split_ratio,
        window_size=args.window_size,
        stride=args.stride,
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

