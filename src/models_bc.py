"""CPU-sized B/C model approximations and development-only sequence utilities."""
from __future__ import annotations

import random
from typing import Mapping

import numpy as np
import torch
from scipy.signal import stft
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset


def block_average_downsample(signal: np.ndarray, factor: int = 10) -> np.ndarray:
    """Fixed, label-free anti-aliasing reduction of one acceleration snapshot."""
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 1 or len(values) % factor:
        raise ValueError("signal must be 1-D and its length divisible by factor")
    return values.reshape(-1, factor).mean(axis=1).astype(np.float32)


def stft_map(signal: np.ndarray, sample_rate: float = 25_600.0) -> np.ndarray:
    """Return a log-magnitude Hamming STFT image with shape (11 time, 129 freq)."""
    values = np.asarray(signal, dtype=np.float32)
    if values.shape != (2560,) or not np.isfinite(values).all():
        raise ValueError("STFT preprocessing expects one finite 2,560-sample snapshot")
    _, _, z = stft(values, fs=sample_rate, window="hamming", nperseg=256, noverlap=0,
                   nfft=256, boundary="zeros", padded=True)
    image = np.log1p(np.abs(z).T).astype(np.float32)
    if image.shape != (11, 129):
        raise RuntimeError(f"unexpected STFT image shape: {image.shape}")
    return image


def fit_channel_normalizer(data: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel means/scales on the supplied outer-fold training bearings only."""
    if not data:
        raise ValueError("normalizer needs at least one training bearing")
    first = next(iter(data.values()))
    if first.ndim < 3:
        raise ValueError("expected [snapshots, channels, ...] arrays")
    channels = first.shape[1]
    total = np.zeros(channels, dtype=np.float64)
    squares = np.zeros(channels, dtype=np.float64)
    count = 0
    reduce_axes = (0, *range(2, first.ndim))
    per_snapshot = int(np.prod(first.shape[2:]))
    for array in data.values():
        x = np.asarray(array, dtype=np.float64)
        if x.ndim != first.ndim or x.shape[1] != channels or not np.isfinite(x).all():
            raise ValueError("fold data shapes must match and contain only finite values")
        total += x.sum(axis=reduce_axes)
        squares += np.square(x).sum(axis=reduce_axes)
        count += len(x) * per_snapshot
    mean = total / count
    variance = np.maximum(squares / count - mean * mean, 1e-12)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def apply_channel_normalizer(array: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = np.asarray(array, dtype=np.float32)
    shape = (1, len(mean)) + (1,) * (x.ndim - 2)
    result = (x - mean.reshape(shape)) / scale.reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError("normalized model inputs contain non-finite values")
    return result.astype(np.float32)


class SequenceWindowDataset(Dataset):
    """One current/past sequence per snapshot, padded only with that bearing's first row."""
    def __init__(self, features: Mapping[str, np.ndarray], labels: Mapping[str, np.ndarray],
                 bearings: tuple[str, ...] | list[str], window: int = 10):
        self.features, self.labels, self.window = features, labels, window
        if window < 1 or not bearings:
            raise ValueError("window must be positive and bearings non-empty")
        self.rows: list[tuple[str, int]] = []
        for bearing in bearings:
            if bearing not in features or bearing not in labels or len(features[bearing]) != len(labels[bearing]):
                raise ValueError(f"features/labels missing or misaligned for {bearing}")
            self.rows.extend((bearing, index) for index in range(len(labels[bearing])))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int):
        bearing, index = self.rows[item]
        array = self.features[bearing]
        start = max(0, index - self.window + 1)
        sequence = array[start:index + 1]
        pad = self.window - len(sequence)
        if pad:
            padding = np.repeat(sequence[:1], pad, axis=0)
            sequence = np.concatenate((padding, sequence), axis=0)
        return torch.from_numpy(np.ascontiguousarray(sequence, dtype=np.float32)), \
               torch.tensor(float(self.labels[bearing][index]), dtype=torch.float32)


class _ConvLSTM1DCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv1d(input_channels + hidden_channels, 4 * hidden_channels,
                               kernel_size=kernel_size, padding=kernel_size // 2)

    def forward(self, x: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]):
        hidden, cell = state
        i, f, o, g = self.gates(torch.cat((x, hidden), dim=1)).chunk(4, dim=1)
        cell = torch.sigmoid(f) * cell + torch.sigmoid(i) * torch.tanh(g)
        hidden = torch.sigmoid(o) * torch.tanh(cell)
        return hidden, cell


class ModelBConvLSTM(nn.Module):
    """Zhou/ECLSTM-inspired early-fusion 1-D convolution + stacked ConvLSTM."""
    def __init__(self, window: int = 10, hidden_channels: int = 8):
        super().__init__()
        self.window = window
        self.preprocess = nn.Sequential(
            nn.Conv1d(2, 4, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(4, 8, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        )
        self.cells = nn.ModuleList((_ConvLSTM1DCell(8, hidden_channels),
                                    _ConvLSTM1DCell(hidden_channels, hidden_channels)))
        self.head = nn.Sequential(nn.Linear(hidden_channels, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 4 or windows.shape[1] != self.window or windows.shape[2] != 2:
            raise ValueError("Model B expects [batch, 10 snapshots, 2 channels, samples]")
        batch, steps, channels, length = windows.shape
        encoded = self.preprocess(windows.reshape(batch * steps, channels, length))
        encoded = encoded.reshape(batch, steps, encoded.shape[1], encoded.shape[2])
        output = encoded
        for cell in self.cells:
            hidden = output.new_zeros((batch, cell.hidden_channels, output.shape[-1]))
            state = (hidden, torch.zeros_like(hidden))
            sequence = []
            for step in range(steps):
                state = cell(output[:, step], state)
                sequence.append(state[0])
            output = torch.stack(sequence, dim=1)
        pooled = output[:, -1].mean(dim=-1)
        return self.head(pooled).squeeze(-1)


class _CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        maximum = F.adaptive_max_pool2d(x, 1).flatten(1)
        channel = torch.sigmoid(self.mlp(avg) + self.mlp(maximum)).unsqueeze(-1).unsqueeze(-1)
        x = x * channel
        spatial = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.spatial(spatial))


class ModelCSALCNN(nn.Module):
    """Liu SAL-CNN-style per-snapshot STFT-CNN-CBAM followed by temporal LSTM."""
    def __init__(self, window: int = 10, lstm_hidden: int = 32):
        super().__init__()
        self.window = window
        self.convs = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(),
            nn.Conv2d(4, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(4, 6, 3, padding=1), nn.ReLU(),
            nn.Conv2d(6, 6, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 8, 3, padding=1), nn.ReLU(),
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
        )
        self.cbam = _CBAM(8)
        self.compress = nn.Conv2d(8, 1, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((2, 16))
        self.lstm = nn.LSTM(input_size=32, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(lstm_hidden, 32), nn.ReLU(), nn.Linear(32, 1), nn.Sigmoid())

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        if windows.ndim != 5 or windows.shape[1] != self.window or windows.shape[2] != 2:
            raise ValueError("Model C expects [batch, 10 snapshots, 2 STFT channels, 11, 129]")
        batch, steps, channels, height, width = windows.shape
        images = windows.reshape(batch * steps, channels, height, width)
        features = self.cbam(self.convs(images))
        features = self.pool(self.compress(features)).flatten(1)
        sequence = features.reshape(batch, steps, -1)
        recurrent, _ = self.lstm(sequence)
        return self.head(recurrent[:, -1]).squeeze(-1)


def fit_model(model: nn.Module, dataset: SequenceWindowDataset, *, epochs: int, batch_size: int,
              learning_rate: float = 1e-3, loss_name: str = "mse", seed: int = 42) -> nn.Module:
    if epochs < 1 or batch_size < 1 or loss_name not in {"mse", "mae"}:
        raise ValueError("invalid fixed model training configuration")
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss() if loss_name == "mse" else nn.L1Loss()
    model.train()
    for _ in range(epochs):
        for windows, labels in loader:
            prediction = model(windows)
            loss = loss_fn(prediction, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def predict_model(model: nn.Module, dataset: SequenceWindowDataset, batch_size: int = 64) -> np.ndarray:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    values = []
    model.eval()
    with torch.no_grad():
        for windows, _ in loader:
            values.extend(model(windows).cpu().numpy().tolist())
    return np.asarray(values, dtype=np.float64)
