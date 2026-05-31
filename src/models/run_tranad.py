from __future__ import annotations

import argparse
import json

import numpy as np

from src.models.tranad import TranADConfig, run_tranad_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TranAD on AI4I windows.")
    parser.add_argument(
        "--npz-path",
        default="data/processed/tranad/tranad_sequences.npz",
        help="Path to the sequence file created by preprocess_tranad.py.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/metrics/tranad",
        help="Directory for metrics, scores, and model checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arrays = np.load(args.npz_path, allow_pickle=True)
    x_train_unsup = arrays["X_train_unsup"]

    config = TranADConfig(
        window_size=x_train_unsup.shape[1],
        n_features=x_train_unsup.shape[2],
        epochs=args.epochs,
        batch_size=args.batch_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        learning_rate=args.learning_rate,
        patience=args.patience,
    )

    result = run_tranad_experiment(
        npz_path=args.npz_path,
        output_dir=args.output_dir,
        config=config,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
