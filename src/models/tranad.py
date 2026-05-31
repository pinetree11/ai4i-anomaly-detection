from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.metrics.evaluate import evaluate_anomaly_scores


@dataclass
class TranADConfig:
    """Hyperparameters for the compact TranAD-style model.

    This implementation is intentionally small because AI4I has only 10 features
    and 10,000 rows. The goal is to keep the idea of TranAD, not to copy every
    engineering detail from the original benchmark code.
    """

    # Input shape. These values are filled after loading tranad_sequences.npz.
    window_size: int
    n_features: int

    # Transformer hidden size. 64 is enough for a small tabular sensor dataset.
    d_model: int = 64

    # Number of self-attention heads. d_model must be divisible by n_heads.
    n_heads: int = 4

    # Number of Transformer encoder layers.
    n_layers: int = 2

    # Feed-forward network size inside each Transformer layer.
    dim_feedforward: int = 128

    # Dropout helps reduce overfitting on small data.
    dropout: float = 0.1

    # Training settings.
    batch_size: int = 128
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    validation_ratio: float = 0.1
    random_seed: int = 42

    # Early stopping. If validation loss does not improve for this many epochs,
    # training stops.
    patience: int = 5


class PositionalEncoding(nn.Module):
    """Add time-step information to each vector in a window.

    Transformer attention itself does not know whether a row is first, middle, or
    last in the window. Positional encoding injects this order information.
    """

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()

        # pe shape: [1, max_len, d_model], so it can be broadcast over batches.
        pe = torch.zeros(max_len, d_model)
        positions = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [batch, window_size, d_model]
        return x + self.pe[:, : x.size(1)]


class TranADLite(nn.Module):
    """A compact TranAD-style anomaly detector.

    Original TranAD uses self-conditioning and adversarial-style training for
    multivariate time-series anomaly detection. For this project, we keep the
    core idea in a simple form:

    1. First reconstruction pass: reconstruct the normal window.
    2. Compute residual hint: abs(original - first reconstruction).
    3. Second reconstruction pass: reconstruct again while seeing the residual.
    4. Use reconstruction error as anomaly score.

    Why this works for anomaly detection:
    - The model is trained on normal windows only.
    - Normal windows are reconstructed well.
    - Failure windows should produce larger reconstruction errors.
    """

    def __init__(self, config: TranADConfig):
        super().__init__()
        self.config = config

        # We concatenate the raw input and a context tensor.
        # During the first pass, context is zeros.
        # During the second pass, context is abs(x - recon1).
        self.input_projection = nn.Linear(config.n_features * 2, config.d_model)
        self.positional_encoding = PositionalEncoding(
            d_model=config.d_model,
            max_len=config.window_size,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.n_layers,
        )

        # Project hidden vectors back to the original feature dimension.
        self.output_projection = nn.Linear(config.d_model, config.n_features)

    def reconstruct(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct one input window.

        Args:
            x: Tensor shaped [batch, window_size, n_features].
            context: Same shape as x. If None, zeros are used.

        Returns:
            Reconstructed window with the same shape as x.
        """
        if context is None:
            context = torch.zeros_like(x)

        # Concatenating context is the lightweight self-conditioning mechanism.
        model_input = torch.cat([x, context], dim=-1)
        hidden = self.input_projection(model_input)
        hidden = self.positional_encoding(hidden)
        hidden = self.encoder(hidden)
        return self.output_projection(hidden)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return first-pass and second-pass reconstructions."""
        recon1 = self.reconstruct(x)

        # Residual hint tells the second pass where the first pass struggled.
        # detach() prevents the second loss from making the first pass unstable.
        residual_hint = torch.abs(x - recon1).detach()
        recon2 = self.reconstruct(x, context=residual_hint)
        return recon1, recon2


def set_seed(seed: int) -> None:
    """Make experiments more reproducible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_tranad_npz(npz_path: str | Path) -> dict[str, np.ndarray]:
    """Load preprocessed TranAD arrays."""
    data = np.load(npz_path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def make_loaders(
    x_train_unsup: np.ndarray,
    config: TranADConfig,
) -> tuple[DataLoader, DataLoader]:
    """Create train/validation loaders from normal-only windows."""
    tensor = torch.tensor(x_train_unsup, dtype=torch.float32)
    dataset = TensorDataset(tensor)

    val_size = max(1, int(len(dataset) * config.validation_ratio))
    train_size = len(dataset) - val_size

    generator = torch.Generator().manual_seed(config.random_seed)
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )
    return train_loader, val_loader


def tranad_loss(
    x: torch.Tensor,
    recon1: torch.Tensor,
    recon2: torch.Tensor,
    epoch: int,
    total_epochs: int,
) -> torch.Tensor:
    """Two-pass reconstruction loss.

    Early in training, recon1 matters more because the model first needs a stable
    normal reconstruction. Later, recon2 receives more weight because it uses the
    residual hint and becomes the main anomaly scoring path.
    """
    mse = nn.functional.mse_loss
    progress = min(1.0, epoch / max(1, total_epochs))
    first_weight = 1.0 - 0.5 * progress
    second_weight = 0.5 + 0.5 * progress
    return first_weight * mse(recon1, x) + second_weight * mse(recon2, x)


def run_one_epoch(
    model: TranADLite,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run either a training epoch or a validation epoch."""
    is_training = optimizer is not None
    model.train(is_training)

    losses = []
    for (batch,) in loader:
        batch = batch.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        recon1, recon2 = model(batch)
        loss = tranad_loss(batch, recon1, recon2, epoch, total_epochs)

        if is_training:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


def train_tranad(
    x_train_unsup: np.ndarray,
    config: TranADConfig,
    device: str | torch.device | None = None,
) -> tuple[TranADLite, list[dict[str, float]]]:
    """Train the TranAD-style model on normal-only windows."""
    set_seed(config.random_seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = TranADLite(config).to(device)
    train_loader, val_loader = make_loaders(x_train_unsup, config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history = []
    best_state = None
    best_val_loss = float("inf")
    bad_epochs = 0

    for epoch in range(1, config.epochs + 1):
        train_loss = run_one_epoch(
            model, train_loader, optimizer, device, epoch, config.epochs
        )
        with torch.no_grad():
            val_loss = run_one_epoch(
                model, val_loader, None, device, epoch, config.epochs
            )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        if bad_epochs >= config.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history


@torch.no_grad()
def score_windows(
    model: TranADLite,
    x_windows: np.ndarray,
    batch_size: int = 256,
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Compute one anomaly score per window.

    Score definition:
    - Run the two-pass reconstruction.
    - Compute feature-wise squared error.
    - Average over time steps and features.

    Higher score means more anomalous.
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
        model = model.to(device)

    model.eval()
    dataset = TensorDataset(torch.tensor(x_windows, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    scores = []
    for (batch,) in loader:
        batch = batch.to(device)
        recon1, recon2 = model(batch)

        # Use mostly second-pass reconstruction, but keep a small contribution
        # from the first pass for stability.
        error1 = (batch - recon1).pow(2).mean(dim=(1, 2))
        error2 = (batch - recon2).pow(2).mean(dim=(1, 2))
        score = 0.2 * error1 + 0.8 * error2
        scores.append(score.detach().cpu().numpy())

    return np.concatenate(scores)


def run_tranad_experiment(
    npz_path: str | Path = "data/processed/tranad/tranad_sequences.npz",
    output_dir: str | Path = "results/metrics/tranad",
    config: TranADConfig | None = None,
) -> dict:
    """Train, score, evaluate, and save results for TranAD."""
    arrays = load_tranad_npz(npz_path)
    x_train_unsup = arrays["X_train_unsup"]
    x_test = arrays["X_test"]
    y_test = arrays["y_test"][:, 0]

    if config is None:
        config = TranADConfig(
            window_size=x_train_unsup.shape[1],
            n_features=x_train_unsup.shape[2],
        )

    model, history = train_tranad(x_train_unsup, config)
    scores = score_windows(model, x_test, batch_size=config.batch_size)
    metrics = evaluate_anomaly_scores(y_test, scores, k_ratio=float(y_test.mean()))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(output_dir / "tranad_history.csv", index=False)
    pd.DataFrame(
        {
            "window_index": np.arange(len(scores)),
            "machine_failure": y_test,
            "anomaly_score": scores,
        }
    ).to_csv(output_dir / "tranad_test_scores.csv", index=False)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
        },
        output_dir / "tranad_model.pt",
    )

    result = {
        "metrics": metrics,
        "config": asdict(config),
        "history_last": history[-1] if history else {},
    }
    with open(output_dir / "tranad_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result

