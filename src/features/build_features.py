import numpy as np
import pandas as pd


BASE_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

TARGET = "Machine failure"
FAILURE_TYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add physics-inspired features for predictive maintenance."""
    out = df.copy()
    out["temp_gap"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_W"] = (
        out["Torque [Nm]"] * out["Rotational speed [rpm]"] * 2 * np.pi / 60
    )
    out["wear_torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out


def build_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build a common row-level tabular feature matrix and binary target."""
    df_features = add_derived_features(df)
    feature_cols = BASE_FEATURES + ["temp_gap", "power_W", "wear_torque", "Type"]
    x = pd.get_dummies(df_features[feature_cols], columns=["Type"], dtype=float)
    y = df_features[TARGET].astype(int)
    return x, y


def make_windows(
    x: np.ndarray,
    y: np.ndarray,
    window_size: int = 16,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding windows for sequence-based anomaly detection."""
    x_windows = []
    y_windows = []

    for start in range(0, len(x) - window_size + 1, stride):
        end = start + window_size
        x_windows.append(x[start:end])
        y_windows.append(int(np.max(y[start:end])))

    return np.asarray(x_windows), np.asarray(y_windows)

