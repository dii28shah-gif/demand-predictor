"""
Deep-learning forecasters:
  - LSTM (sequence-to-one)
  - N-BEATS-inspired simple block architecture
Both use PyTorch and produce quantile forecasts.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not installed — LSTM and N-BEATS models will be unavailable")

from src.models.base import BaseForecaster
from src.utils.config import settings


# ═══════════════════════════════════════════════
# Dataset helpers
# ═══════════════════════════════════════════════
if not TORCH_AVAILABLE:
    # Provide stub classes so imports don't break
    class TimeSeriesDataset:
        def __init__(self, *a, **kw): raise ImportError("PyTorch is required for deep learning models. Install with: pip install torch")

    class LSTMForecaster(BaseForecaster):
        def __init__(self, *a, **kw):
            super().__init__(name="lstm")
        def fit(self, *a, **kw): raise ImportError("PyTorch is required. Install with: pip install torch")
        def predict(self, *a, **kw): raise ImportError("PyTorch is required. Install with: pip install torch")

    class NBEATSForecaster(BaseForecaster):
        def __init__(self, *a, **kw):
            super().__init__(name="nbeats")
        def fit(self, *a, **kw): raise ImportError("PyTorch is required. Install with: pip install torch")
        def predict(self, *a, **kw): raise ImportError("PyTorch is required. Install with: pip install torch")

else:
 class TimeSeriesDataset(Dataset):
    """Sliding-window dataset for sequence models."""

    def __init__(self, X: np.ndarray, y: np.ndarray, seq_len: int):
        self.X_windows = []
        self.y_targets = []
        for i in range(len(X) - seq_len):
            self.X_windows.append(X[i : i + seq_len])
            self.y_targets.append(y[i + seq_len])
        self.X_windows = np.array(self.X_windows, dtype=np.float32)
        self.y_targets = np.array(self.y_targets, dtype=np.float32)

    def __len__(self):
        return len(self.X_windows)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_windows[idx]),
            torch.tensor(self.y_targets[idx]),
        )


# ═══════════════════════════════════════════════
# Quantile Loss
# ═══════════════════════════════════════════════
class QuantileLoss(nn.Module):
    """Pinball / quantile loss for multiple quantiles."""

    def __init__(self, quantiles: List[float]):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        preds: (batch, n_quantiles)
        target: (batch,)
        """
        losses = []
        for i, q in enumerate(self.quantiles):
            errors = target - preds[:, i]
            losses.append(torch.max((q - 1) * errors, q * errors).mean())
        return torch.stack(losses).mean()


# ═══════════════════════════════════════════════
# LSTM Model
# ═══════════════════════════════════════════════
class LSTMNet(nn.Module):
    """Multi-quantile LSTM."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        n_quantiles: int,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, n_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LSTMForecaster(BaseForecaster):
    """LSTM-based forecaster with quantile output."""

    def __init__(self, quantiles: List[float] = None):
        super().__init__(name="lstm", quantiles=quantiles)
        cfg = settings.models.lstm
        self.hidden_size = cfg.hidden_size
        self.num_layers = cfg.num_layers
        self.dropout = cfg.dropout
        self.seq_len = cfg.sequence_length
        self.epochs = cfg.epochs
        self.batch_size = cfg.batch_size
        self.lr = cfg.learning_rate
        self._model: Optional[LSTMNet] = None
        self._feature_cols: List[str] = []
        self._scaler_mean: Optional[np.ndarray] = None
        self._scaler_std: Optional[np.ndarray] = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _get_numeric_features(self, df: pd.DataFrame, target_col: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Extract numeric features and target."""
        exclude = {target_col, "date", "item_id", "store_id", "dept_id",
                   "cat_id", "state_id", "week_id", "weather_event",
                   "weather_description"}
        feat_cols = [c for c in df.columns if c not in exclude and np.issubdtype(df[c].dtype, np.number)]
        X = df[feat_cols].fillna(0).values.astype(np.float32)
        y = df[target_col].fillna(0).values.astype(np.float32)
        return X, y, feat_cols

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> "LSTMForecaster":
        X_raw, y_raw, self._feature_cols = self._get_numeric_features(train_df, target_col)

        # Normalize
        self._scaler_mean = X_raw.mean(axis=0)
        self._scaler_std = X_raw.std(axis=0) + 1e-8
        X_norm = (X_raw - self._scaler_mean) / self._scaler_std
        self._y_mean = float(y_raw.mean())
        self._y_std = float(y_raw.std()) + 1e-8
        y_norm = (y_raw - self._y_mean) / self._y_std

        dataset = TimeSeriesDataset(X_norm, y_norm, self.seq_len)
        if len(dataset) == 0:
            logger.warning("Not enough data for LSTM (need > {} rows)", self.seq_len)
            self.is_fitted = False
            return self

        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self._model = LSTMNet(
            input_size=X_norm.shape[1],
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            n_quantiles=len(self.quantiles),
        ).to(self.device)

        criterion = QuantileLoss(self.quantiles)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        logger.info("Training LSTM — {} features, {} sequences, {} epochs",
                     X_norm.shape[1], len(dataset), self.epochs)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                preds = self._model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / max(len(loader), 1)
            scheduler.step(avg_loss)
            if (epoch + 1) % 10 == 0:
                logger.debug("  LSTM epoch {}/{} — loss={:.4f}", epoch + 1, self.epochs, avg_loss)

        self.is_fitted = True
        logger.info("LSTM training complete")
        return self

    def predict(
        self,
        df: pd.DataFrame,
        horizon: int = 12,
        **kwargs,
    ) -> pd.DataFrame:
        if not self.is_fitted or self._model is None:
            raise RuntimeError("LSTM model not fitted")

        X_raw, _, _ = self._get_numeric_features(df, "sales")
        X_norm = (X_raw - self._scaler_mean) / self._scaler_std

        self._model.eval()
        results = []

        # Use the last seq_len window and auto-regress
        window = X_norm[-self.seq_len:].copy()
        with torch.no_grad():
            for step in range(horizon):
                x_tensor = torch.from_numpy(window).unsqueeze(0).to(self.device)
                preds = self._model(x_tensor).cpu().numpy()[0]
                # De-normalize
                preds_real = preds * self._y_std + self._y_mean
                results.append(np.clip(preds_real, 0, None))
                # Shift window (simple recurrence)
                window = np.roll(window, -1, axis=0)
                # Keep last row, update would need the features...
                # For simplicity we keep features constant in auto-regressive mode

        dates = pd.date_range(start=pd.Timestamp.today(), periods=horizon, freq="W-MON")
        result_df = pd.DataFrame(results, columns=[f"p{int(q*100)}" for q in self.quantiles])
        result_df["date"] = dates
        result_df["point_forecast"] = result_df["p50"]
        result_df["model"] = self.name
        return result_df


# ═══════════════════════════════════════════════
# N-BEATS-Inspired Simple Block
# ═══════════════════════════════════════════════
class NBEATSBlock(nn.Module):
    """Simplified N-BEATS-like block."""

    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.backcast = nn.Linear(hidden_size, input_size)
        self.forecast = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor):
        h = self.fc(x)
        return self.backcast(h), self.forecast(h)


class NBEATSNet(nn.Module):
    """Stack of N-BEATS blocks with quantile output."""

    def __init__(self, input_size: int, hidden_size: int, horizon: int, n_blocks: int, n_quantiles: int):
        super().__init__()
        self.blocks = nn.ModuleList([
            NBEATSBlock(input_size, hidden_size, horizon) for _ in range(n_blocks)
        ])
        self.quantile_head = nn.Linear(horizon, horizon * n_quantiles)
        self.horizon = horizon
        self.n_quantiles = n_quantiles

    def forward(self, x: torch.Tensor):
        residual = x
        forecast = torch.zeros(x.size(0), self.horizon, device=x.device)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast

        # Multi-quantile output
        quantile_out = self.quantile_head(forecast).view(-1, self.n_quantiles, self.horizon)
        return quantile_out  # (batch, n_quantiles, horizon)


class NBEATSForecaster(BaseForecaster):
    """N-BEATS-style forecaster."""

    def __init__(self, quantiles: List[float] = None, horizon: int = 12,
                 hidden_size: int = 128, n_blocks: int = 4, epochs: int = 50):
        super().__init__(name="nbeats", quantiles=quantiles)
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.n_blocks = n_blocks
        self.epochs = epochs
        self._model: Optional[NBEATSNet] = None
        self._y_mean = 0.0
        self._y_std = 1.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(
        self,
        train_df: pd.DataFrame,
        target_col: str = "sales",
        feature_cols: Optional[List[str]] = None,
        **kwargs,
    ) -> "NBEATSForecaster":
        y = train_df[target_col].fillna(0).values.astype(np.float32)
        self._y_mean = float(y.mean())
        self._y_std = float(y.std()) + 1e-8
        y_norm = (y - self._y_mean) / self._y_std

        # Create lookback windows
        lookback = self.horizon * 2
        X_list, Y_list = [], []
        for i in range(len(y_norm) - lookback - self.horizon + 1):
            X_list.append(y_norm[i : i + lookback])
            Y_list.append(y_norm[i + lookback : i + lookback + self.horizon])

        if len(X_list) == 0:
            logger.warning("Not enough data for N-BEATS")
            self.is_fitted = False
            return self

        X_arr = np.array(X_list, dtype=np.float32)
        Y_arr = np.array(Y_list, dtype=np.float32)

        self._model = NBEATSNet(
            input_size=lookback,
            hidden_size=self.hidden_size,
            horizon=self.horizon,
            n_blocks=self.n_blocks,
            n_quantiles=len(self.quantiles),
        ).to(self.device)

        criterion = QuantileLoss(self.quantiles)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=0.001)

        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(X_arr), torch.from_numpy(Y_arr),
        )
        loader = DataLoader(dataset, batch_size=64, shuffle=True)

        logger.info("Training N-BEATS — {} windows, {} epochs", len(X_arr), self.epochs)
        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                preds = self._model(X_batch)  # (batch, n_q, horizon)
                # Reshape for loss: need (batch*horizon, n_q) vs (batch*horizon,)
                loss = 0
                for qi in range(len(self.quantiles)):
                    errors = y_batch - preds[:, qi, :]
                    q = self.quantiles[qi]
                    loss += torch.mean(torch.max((q - 1) * errors, q * errors))
                loss = loss / len(self.quantiles)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

        self.is_fitted = True
        logger.info("N-BEATS training complete")
        return self

    def predict(
        self,
        df: pd.DataFrame = None,
        horizon: int = None,
        **kwargs,
    ) -> pd.DataFrame:
        horizon = horizon or self.horizon
        if not self.is_fitted or self._model is None:
            raise RuntimeError("N-BEATS model not fitted")

        # Use last lookback window from the dataframe
        y = df["sales"].fillna(0).values.astype(np.float32) if df is not None else np.zeros(self.horizon * 2)
        lookback = self.horizon * 2
        y_norm = (y - self._y_mean) / self._y_std
        window = y_norm[-lookback:]

        self._model.eval()
        with torch.no_grad():
            x = torch.from_numpy(window).unsqueeze(0).to(self.device)
            preds = self._model(x).cpu().numpy()[0]  # (n_quantiles, horizon)

        # De-normalize
        preds = preds * self._y_std + self._y_mean

        dates = pd.date_range(start=pd.Timestamp.today(), periods=horizon, freq="W-MON")
        result = pd.DataFrame({"date": dates})
        for i, q in enumerate(self.quantiles):
            result[f"p{int(q*100)}"] = np.clip(preds[i, :horizon], 0, None)
        result["point_forecast"] = result["p50"]
        result["model"] = self.name
        return result
