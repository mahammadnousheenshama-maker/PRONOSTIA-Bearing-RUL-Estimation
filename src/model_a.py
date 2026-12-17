"""Compact, causal Fu-style TSDAE + Pathformer-TCLSTM approximation.

This module intentionally does not claim exact reproduction: the adaptive
Pathformer blocks are approximated by causal multiscale convolutions plus a
causal Transformer; TSDAE ranking is fold-local, but XGBoost/grid-search feature
subset evaluation is replaced by a fixed top-k ranking because XGBoost remains
deferred. See documentation/MODEL_A.md.
"""
from __future__ import annotations

import random
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

try:  # Support both `python src/run_model_a_experiments.py` and `import src.model_a`.
    from .pronostia_pipeline import causal_i1_features
except ImportError:  # pragma: no cover - used by direct script execution
    from pronostia_pipeline import causal_i1_features


def augment_i1(matrix: np.ndarray, names: Sequence[str], selected_indices: Sequence[int]) -> tuple[np.ndarray, list[str]]:
    """Append r_t, m_t and cumulative I1 transforms for selected features."""
    selected = np.asarray(matrix[:, selected_indices], dtype=np.float64)
    selected_names = [names[i] for i in selected_indices]
    rows = [{name: float(selected[row, col]) for col, name in enumerate(selected_names)}
            for row in range(len(selected))]
    transformed = causal_i1_features(rows, selected_names, baseline_window=50, rolling_window=10, epsilon=1e-8)
    i1_names = [f"{name}_{suffix}" for name in selected_names
                for suffix in ("relative", "rolling_max", "cumulative")]
    i1_matrix = np.asarray([[transformed[i][name] for name in i1_names] for i in range(len(selected))], dtype=np.float32)
    return np.concatenate((selected.astype(np.float32), i1_matrix), axis=1), selected_names + i1_names


def causal_windows(matrix: np.ndarray, window: int = 10) -> np.ndarray:
    """Build fixed-length current/past windows; left-pad with the first observed row."""
    values = np.asarray(matrix, dtype=np.float32)
    if values.ndim != 2 or not len(values) or window < 1:
        raise ValueError("matrix must be non-empty 2-D data and window must be positive")
    result = np.empty((len(values), window, values.shape[1]), dtype=np.float32)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        segment = values[start:i + 1]
        pad_count = window - len(segment)
        if pad_count:
            result[i, :pad_count] = segment[0]
        result[i, pad_count:] = segment
    return result


class _TemporalDenoisingAutoencoder(nn.Module):
    def __init__(self, feature_count: int, hidden: int = 64):
        super().__init__()
        self.encoder = nn.Linear(feature_count, hidden)
        self.attention = nn.MultiheadAttention(hidden, num_heads=4, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(hidden)
        self.decoder = nn.Linear(hidden, feature_count)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = F.relu(self.encoder(x))
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool, device=x.device), diagonal=1)
        attended, _ = self.attention(hidden, hidden, hidden, attn_mask=mask, need_weights=False)
        hidden = self.norm(hidden + attended)
        return self.decoder(hidden), hidden


def rank_features_tsae(train_windows: np.ndarray, top_k: int, seed: int = 42,
                       epochs: int = 8, batch_size: int = 128, noise_std: float = 0.05,
                       sparsity_weight: float = 1e-4, return_state: bool = False):
    """Fit a fold-local temporal sparse denoising AE and rank input features.

    The encoder's absolute outgoing weight sum is the feature-strength score,
    following the paper's ranking idea. The fixed top-k replaces its XGBoost
    grid search and is therefore an approximation.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x = np.asarray(train_windows, dtype=np.float32)
    if x.ndim != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("train_windows must be finite [samples, time, features]")
    feature_count = x.shape[2]
    if not 1 <= top_k <= feature_count:
        raise ValueError(f"top_k must be between 1 and {feature_count}")
    device = torch.device("cpu")
    model = _TemporalDenoisingAutoencoder(feature_count).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for (clean,) in loader:
            noisy = clean + noise_std * torch.randn_like(clean)
            reconstruction, hidden = model(noisy)
            loss = F.mse_loss(reconstruction, clean) + sparsity_weight * hidden.abs().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    importance = model.encoder.weight.detach().abs().sum(dim=0).cpu().numpy()
    selected = np.argsort(importance)[::-1][:top_k]
    order = np.argsort(importance)[::-1]
    result = (selected.astype(int), importance[order].astype(float))
    if return_state:
        state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        return (*result, state)
    return result


class _MultiScaleCausalBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(width, width, kernel_size=k) for k in (1, 3, 5))
        self.norm_conv = nn.LayerNorm(width)
        self.transformer = nn.TransformerEncoderLayer(d_model=width, nhead=4, dim_feedforward=width * 2,
                                                       dropout=dropout, batch_first=True, norm_first=True)
        self.norm_out = nn.LayerNorm(width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        multi = []
        for conv in self.convs:
            left = conv.kernel_size[0] - 1
            multi.append(conv(F.pad(xt, (left, 0))).transpose(1, 2))
        local = self.norm_conv(x + torch.stack(multi, dim=0).mean(dim=0))
        length = local.shape[1]
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=local.device), diagonal=1)
        global_context = self.transformer(local, src_mask=mask)
        return self.norm_out(local + global_context)


class _CausalTcnBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)
        self.conv2 = nn.Conv1d(width, width, kernel_size=3, dilation=dilation)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def _causal(self, x: torch.Tensor, conv: nn.Conv1d) -> torch.Tensor:
        pad = conv.dilation[0] * (conv.kernel_size[0] - 1)
        return conv(F.pad(x, (pad, 0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._causal(x.transpose(1, 2), self.conv1).transpose(1, 2)
        out = self.dropout(F.relu(self.norm1(out)))
        out = self._causal(out.transpose(1, 2), self.conv2).transpose(1, 2)
        out = self.dropout(F.relu(self.norm2(out)))
        return x + out


class FuApproxRegressor(nn.Module):
    """Causal parallel multiscale-transformer and TCN-LSTM-attention model."""
    def __init__(self, feature_count: int, width: int = 32, dropout: float = 0.2):
        super().__init__()
        self.input_projection = nn.Linear(feature_count, width)
        self.pathformer_approx = nn.ModuleList(_MultiScaleCausalBlock(width, dropout=0.1) for _ in range(3))
        self.tcn = nn.ModuleList((_CausalTcnBlock(width, 1, dropout), _CausalTcnBlock(width, 2, dropout)))
        self.lstm = nn.LSTM(width, hidden_size=16, batch_first=True)
        self.temporal_attention = nn.Linear(16, 1)
        self.head = nn.Sequential(nn.Linear(width + 16, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(windows)
        global_path = x
        for block in self.pathformer_approx:
            global_path = block(global_path)
        local_path = x
        for block in self.tcn:
            local_path = block(local_path)
        long_path, _ = self.lstm(local_path)
        weights = torch.softmax(self.temporal_attention(long_path).squeeze(-1), dim=1)
        context = torch.sum(long_path * weights.unsqueeze(-1), dim=1)
        fused = torch.cat((global_path[:, -1, :], context), dim=1)
        return torch.sigmoid(self.head(fused).squeeze(-1))


def fit_fu_regressor(train_windows: np.ndarray, labels: np.ndarray, seed: int = 42,
                     epochs: int = 20, batch_size: int = 128, learning_rate: float = 1e-3,
                     l1_weight: float = 1e-6, dropout: float = 0.2) -> FuApproxRegressor:
    """Fit a fixed-configuration network on training-fold windows only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    x = np.asarray(train_windows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.float32)
    if x.ndim != 3 or len(x) != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("training arrays must be finite, aligned windows and labels")
    model = FuApproxRegressor(x.shape[2], dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    model.train()
    for _ in range(epochs):
        for batch_x, batch_y in loader:
            prediction = model(batch_x)
            l1 = sum(parameter.abs().sum() for name, parameter in model.named_parameters()
                     if "weight" in name)
            loss = F.mse_loss(prediction, batch_y) + l1_weight * l1
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def predict_fu_regressor(model: FuApproxRegressor, windows: np.ndarray, batch_size: int = 256) -> np.ndarray:
    values = np.asarray(windows, dtype=np.float32)
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            output.extend(model(torch.from_numpy(values[start:start + batch_size])).cpu().numpy().tolist())
    return np.asarray(output, dtype=np.float64)
