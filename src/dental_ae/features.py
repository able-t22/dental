"""Interpretable time/frequency and inter-sensor features."""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def extract_features(signals: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, list[str]]:
    """Extract one feature vector per event from [events, sensors, samples]."""
    if signals.ndim != 3:
        raise ValueError("signals must have shape [events, sensors, samples]")
    all_features = []
    names: list[str] = []
    n_events, n_sensors, _ = signals.shape
    for sensor in range(n_sensors):
        names.extend([
            f"s{sensor}_rms", f"s{sensor}_peak", f"s{sensor}_crest",
            f"s{sensor}_dominant_hz", f"s{sensor}_spectral_centroid_hz",
            f"s{sensor}_spectral_entropy", f"s{sensor}_energy",
        ])
    for left in range(n_sensors):
        for right in range(left + 1, n_sensors):
            names.append(f"arrival_proxy_s{left}_minus_s{right}")
    for event in range(n_events):
        feats: list[float] = []
        arrivals = []
        for sensor in range(n_sensors):
            x = np.asarray(signals[event, sensor], dtype=float)
            rms = float(np.sqrt(np.mean(x**2)))
            peak = float(np.max(np.abs(x)))
            freqs, power = welch(x, fs=sample_rate_hz, nperseg=min(128, len(x)))
            power_sum = float(power.sum()) + 1e-15
            centroid = float(np.sum(freqs * power) / power_sum)
            dominant = float(freqs[int(np.argmax(power))])
            p = power / power_sum
            entropy = float(-np.sum(p * np.log(p + 1e-15)))
            energy = float(np.sum(x**2))
            feats.extend([rms, peak, peak / (rms + 1e-12), dominant, centroid, entropy, energy])
            env = np.abs(x)
            threshold = max(float(env.max()) * 0.16, 0.035)
            crossings = np.flatnonzero(env >= threshold)
            arrivals.append(float(crossings[0] if len(crossings) else len(x) - 1))
        for left in range(n_sensors):
            for right in range(left + 1, n_sensors):
                feats.append(arrivals[left] - arrivals[right])
        all_features.append(feats)
    return np.asarray(all_features, dtype=np.float32), names
