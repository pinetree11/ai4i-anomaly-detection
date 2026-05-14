from pathlib import Path

import pandas as pd


DEFAULT_DATA_PATH = Path("data/raw/ai4i2020.csv")


def load_ai4i(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the AI4I 2020 dataset."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Place ai4i2020.csv under data/raw/ or pass a custom path."
        )

    df = pd.read_csv(path)
    df.columns = [col.replace("\ufeff", "") for col in df.columns]
    return df

