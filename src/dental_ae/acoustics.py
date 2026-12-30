"""Simplified multi-sensor AE forward model used only for synthetic data."""

from __future__ import annotations

import numpy as np

from .config import SimulationConfig
from .geometry import RemainingStock


def propagation_delays_and_gains(
    source_mm: np.ndarray,
    sensors_mm: np.ndarray,
    stock: RemainingStock,
    config: SimulationConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ray-approximation travel times and attenuation gains.

    A delay and attenuation penalty is applied according to the fraction of
    sampled ray points lying in removed voxels. This is a controllable
    simulation assumption, not a validated model of elastic waves around voids.
    """
    delays = []
    gains = []
    source = np.asarray(source_mm, dtype=float)
    for sensor in np.asarray(sensors_mm, dtype=float):
        distance = float(np.linalg.norm(sensor - source))
        void_fraction = stock.removed_fraction_along_ray(source, sensor)
        delay = distance / config.wave_speed_mm_s + void_fraction * 1.2e-6
        geometric_gain = 1.0 / np.sqrt(max(distance, 1.0))
        material_gain = np.exp(-config.attenuation_per_mm * distance)
        void_gain = np.exp(-2.2 * void_fraction)
        delays.append(delay)
        gains.append(geometric_gain * material_gain * void_gain)
    return np.asarray(delays), np.asarray(gains)


def _pulse(time_s: np.ndarray, onset_s: float, frequency_hz: float, decay_s: float,
           amplitude: float, phase: float = 0.0) -> np.ndarray:
    local_t = time_s - onset_s
    active = local_t >= 0
    signal = np.zeros_like(time_s)
    envelope = np.exp(-np.maximum(local_t[active], 0.0) / decay_s)
    signal[active] = amplitude * envelope * np.sin(
        2.0 * np.pi * frequency_hz * local_t[active] + phase
    )
    return signal


def simulate_multichannel_event(
    source_mm: np.ndarray,
    event_class: str,
    stock: RemainingStock,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate one event at all AE sensors; returns (channels x samples, delays)."""
    delays, gains = propagation_delays_and_gains(
        source_mm, config.sensor_positions, stock, config
    )
    t = config.time_s
    frequency = config.base_frequency_hz * rng.uniform(0.9, 1.1)
    source_amplitude = rng.uniform(0.75, 1.1)
    source_phase = rng.uniform(-np.pi, np.pi)

    if event_class == "tool_contact":
        decay = rng.uniform(38e-6, 62e-6)
        def source_wave(onset: float) -> np.ndarray:
            w = _pulse(t, onset, frequency, decay, source_amplitude, source_phase)
            w += 0.22 * _pulse(t, onset + 11e-6, frequency * 1.7, 22e-6,
                               source_amplitude * 0.25, source_phase / 2)
            return w
    elif event_class == "internal_crack":
        decay = rng.uniform(65e-6, 105e-6)
        crack_frequency = frequency * rng.uniform(1.05, 1.25)
        def source_wave(onset: float) -> np.ndarray:
            w = _pulse(t, onset, crack_frequency, decay, source_amplitude * 1.1, source_phase)
            w += 0.18 * _pulse(t, onset + 7e-6, crack_frequency * 0.65, 35e-6,
                               source_amplitude * 0.35, source_phase + 0.4)
            return w
    elif event_class == "chatter":
        decay = rng.uniform(115e-6, 170e-6)
        modulation_phase = rng.uniform(-np.pi, np.pi)
        def source_wave(onset: float) -> np.ndarray:
            base = _pulse(t, onset, frequency * 0.72, decay, source_amplitude * 0.7,
                          source_phase)
            mod = 1.0 + 0.35 * np.sin(2 * np.pi * 18e3 * np.maximum(t - onset, 0.0)
                                      + modulation_phase)
            return base * mod
    else:
        raise ValueError(f"Unknown event_class: {event_class}")

    channels = []
    for channel_idx, (delay, gain) in enumerate(zip(delays, gains, strict=True)):
        waveform = source_wave(float(delay)) * gain
        channel_gain = rng.uniform(0.94, 1.06)
        waveform *= channel_gain
        fixture = 0.035 * np.sin(2 * np.pi * 28e3 * t + channel_idx * 0.3)
        noise = rng.normal(0.0, config.noise_std, size=config.n_samples)
        channels.append(waveform + fixture + noise)
    return np.asarray(channels, dtype=np.float32), delays
