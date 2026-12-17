"""Fu et al. (2025)-inspired wavelet/EMD vibration feature extraction.

This is an explicitly documented approximation. It emits 185 features per
accelerometer channel (five IMF slots x 21 time + 8 frequency + 8
time-frequency features), using fixed conventions where the paper is unclear.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pywt
from PyEMD import EMD
from scipy.stats import kurtosis, skew

IMF_SLOTS = 5
TIME_FEATURES = (
    "mean", "variance", "median", "energy", "rms", "peak_factor", "kurtosis",
    "asinh_mean", "atan_mean", "std", "skewness", "skewness_coefficient",
    "gap_factor", "kurtosis_factor", "maximum", "minimum", "crest_factor",
    "peak_to_peak", "asinh_std", "pulse_factor", "absolute_mean",
)
FREQUENCY_FEATURES = (
    "mean", "kurtosis", "ratio", "coefficient_of_variation", "std",
    "center_of_gravity", "skewness", "rms",
)
TIME_FREQUENCY_FEATURES = (
    "energy", "std", "mean", "maximum", "minimum", "variance", "skewness", "median",
)
FEATURES_PER_IMF = len(TIME_FEATURES) + len(FREQUENCY_FEATURES) + len(TIME_FREQUENCY_FEATURES)
FEATURE_COUNT_PER_CHANNEL = IMF_SLOTS * FEATURES_PER_IMF


def _safe(value: float) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0


def _time_features(x: np.ndarray) -> list[float]:
    eps = 1e-12
    mean = float(np.mean(x))
    variance = float(np.var(x))
    std = math.sqrt(variance)
    abs_mean = float(np.mean(np.abs(x)))
    peak = float(np.max(np.abs(x)))
    rms = math.sqrt(float(np.mean(x * x)))
    centered = x - mean
    skewness = _safe(skew(x, bias=False)) if len(x) > 2 and std > eps else 0.0
    pearson_kurtosis = _safe(kurtosis(x, fisher=False, bias=False)) if len(x) > 3 and std > eps else 3.0
    root_abs_mean = float(np.mean(np.sqrt(np.abs(x))))
    return [
        mean, variance, float(np.median(x)), float(np.sum(x * x)), rms,
        peak / (rms + eps), pearson_kurtosis - 3.0,
        float(np.mean(np.arcsinh(x))), float(np.mean(np.arctan(x))), std,
        skewness, skewness,
        peak / (root_abs_mean * root_abs_mean + eps), pearson_kurtosis,
        float(np.max(x)), float(np.min(x)), peak / (rms + eps),
        float(np.ptp(x)), float(np.std(np.arcsinh(x))), peak / (abs_mean + eps), abs_mean,
    ]


def _frequency_features(x: np.ndarray, sample_rate: float) -> list[float]:
    spectrum = np.abs(np.fft.rfft(x))
    frequencies = np.fft.rfftfreq(len(x), d=1.0 / sample_rate)
    if len(spectrum) > 1:
        spectrum, frequencies = spectrum[1:], frequencies[1:]  # omit DC for spectral-shape statistics
    eps = 1e-12
    mean = float(np.mean(spectrum))
    std = float(np.std(spectrum))
    total = float(np.sum(spectrum))
    normalized = spectrum / (total + eps)
    center = float(np.sum(frequencies * spectrum) / (total + eps))
    return [
        mean, _safe(kurtosis(spectrum, fisher=False, bias=False)) if len(spectrum) > 3 and std > eps else 3.0,
        float(np.max(spectrum) / (total + eps)), std / (mean + eps), std, center,
        _safe(skew(spectrum, bias=False)) if len(spectrum) > 2 and std > eps else 0.0,
        math.sqrt(float(np.mean(spectrum * spectrum))),
    ]


def _time_frequency_features(x: np.ndarray, wavelet: str, level: int) -> list[float]:
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    values = np.concatenate([np.asarray(c, dtype=np.float64).ravel() for c in coeffs])
    std = float(np.std(values))
    skewness = _safe(skew(values, bias=False)) if len(values) > 2 and std > 1e-12 else 0.0
    return [float(np.sum(values * values)), std, float(np.mean(values)), float(np.max(values)),
            float(np.min(values)), float(np.var(values)), skewness, float(np.median(values))]


def denoise_wavelet(signal: Sequence[float], wavelet: str = "db4", level: int = 4,
                    threshold: float = 0.05) -> np.ndarray:
    """Apply the colloquium's db4, level-4, soft threshold setting."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("signal must be a finite, non-empty one-dimensional array")
    coeffs = pywt.wavedec(x, wavelet, level=level, mode="symmetric")
    coeffs[1:] = [pywt.threshold(detail, threshold, mode="soft") for detail in coeffs[1:]]
    reconstructed = pywt.waverec(coeffs, wavelet, mode="symmetric")
    return np.asarray(reconstructed[:len(x)], dtype=np.float64)


def extract_channel_features(signal: Sequence[float], sample_rate: float = 25_600.0,
                             wavelet: str = "db4", level: int = 4,
                             threshold: float = 0.05, imf_slots: int = IMF_SLOTS) -> np.ndarray:
    """Return 37*imf_slots finite features from one sampled vibration channel."""
    if imf_slots < 1:
        raise ValueError("imf_slots must be positive")
    cleaned = denoise_wavelet(signal, wavelet=wavelet, level=level, threshold=threshold)
    emd = EMD()
    imfs = emd.emd(cleaned, max_imf=imf_slots)
    if imfs.size == 0:
        imfs = np.empty((0, len(cleaned)), dtype=np.float64)
    elif imfs.ndim == 1:
        imfs = imfs.reshape(1, -1)
    features: list[float] = []
    for slot in range(imf_slots):
        component = np.asarray(imfs[slot], dtype=np.float64) if slot < len(imfs) else np.zeros_like(cleaned)
        features.extend(_time_features(component))
        features.extend(_frequency_features(component, sample_rate))
        features.extend(_time_frequency_features(component, wavelet, level))
    result = np.asarray([_safe(value) for value in features], dtype=np.float32)
    if result.size != imf_slots * FEATURES_PER_IMF:
        raise RuntimeError(f"internal feature dimension error: expected {imf_slots * FEATURES_PER_IMF}, got {result.size}")
    return result


def extract_two_channel_features(horizontal: Sequence[float], vertical: Sequence[float], **kwargs) -> np.ndarray:
    """Concatenate channel feature vectors; 370 values with the default settings."""
    if len(horizontal) != len(vertical):
        raise ValueError("horizontal and vertical channels must have equal lengths")
    return np.concatenate((extract_channel_features(horizontal, **kwargs),
                           extract_channel_features(vertical, **kwargs)))


def feature_names(channel: str) -> list[str]:
    if channel not in {"h", "v"}:
        raise ValueError("channel must be 'h' or 'v'")
    names = []
    for imf in range(1, IMF_SLOTS + 1):
        names.extend(f"{channel}_imf{imf}_time_{name}" for name in TIME_FEATURES)
        names.extend(f"{channel}_imf{imf}_frequency_{name}" for name in FREQUENCY_FEATURES)
        names.extend(f"{channel}_imf{imf}_time_frequency_{name}" for name in TIME_FREQUENCY_FEATURES)
    return names


FU_FEATURE_NAMES = feature_names("h") + feature_names("v")
