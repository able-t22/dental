"""Central configuration for the synthetic acoustic-emission experiments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    # Geometry is specified in millimetres; time is specified in seconds.
    length_mm: float = 40.0
    width_mm: float = 30.0
    height_mm: float = 10.0
    nx: int = 41
    ny: int = 31
    nz: int = 11
    sensor_positions_mm: tuple[tuple[float, float, float], ...] = (
        (-2.5, 15.0, 5.0),
        (42.5, 15.0, 5.0),
        (20.0, -2.5, 5.0),
        (20.0, 32.5, 5.0),
        (20.0, 15.0, 12.5),
    )
    wave_speed_mm_s: float = 5.8e6  # illustrative simulation assumption
    sample_rate_hz: float = 2.0e6
    n_samples: int = 512
    base_frequency_hz: float = 180e3
    attenuation_per_mm: float = 0.035
    noise_std: float = 0.008
    seed: int = 42

    @property
    def dt_s(self) -> float:
        return 1.0 / self.sample_rate_hz

    @property
    def time_s(self) -> np.ndarray:
        return np.arange(self.n_samples, dtype=float) * self.dt_s

    @property
    def sensor_positions(self) -> np.ndarray:
        return np.asarray(self.sensor_positions_mm, dtype=float)


EVENT_CLASSES = ("tool_contact", "internal_crack", "chatter")
CLASS_TO_ID = {name: idx for idx, name in enumerate(EVENT_CLASSES)}
