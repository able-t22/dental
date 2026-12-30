"""Independent 3D scalar-acoustic FDTD surrogate for cross-model testing.

This solver is intentionally independent of the straight-ray travel-time
simulator. It numerically advances a heterogeneous scalar wave equation on a
coarse 3D grid. It is NOT an elastic-wave FEM model, is not calibrated to
zirconia, and is not a substitute for physical validation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .geometry import RemainingStock


@dataclass(frozen=True)
class FDTDConfig:
    length_mm: float = 40.0
    width_mm: float = 30.0
    height_mm: float = 10.0
    grid_spacing_mm: float = 2.0
    sample_rate_hz: float = 2.0e6
    n_samples: int = 128
    wave_speed_mm_s: float = 5.8e6
    source_frequency_hz: float = 155e3
    sensor_positions_mm: tuple[tuple[float, float, float], ...] = (
        (-2.5, 15.0, 5.0), (42.5, 15.0, 5.0),
        (20.0, -2.5, 5.0), (20.0, 32.5, 5.0),
        (20.0, 15.0, 12.5),
    )
    noise_std: float = 0.012
    cfl_target: float = 0.40
    sponge_layers: int = 2
    heterogeneity_std: float = 0.018
    seed: int = 31415

    @property
    def x(self) -> np.ndarray:
        return np.arange(-6.0, self.length_mm + 6.0 + self.grid_spacing_mm * 0.5,
                         self.grid_spacing_mm)

    @property
    def y(self) -> np.ndarray:
        return np.arange(-6.0, self.width_mm + 6.0 + self.grid_spacing_mm * 0.5,
                         self.grid_spacing_mm)

    @property
    def z(self) -> np.ndarray:
        return np.arange(-6.0, self.height_mm + 6.0 + self.grid_spacing_mm * 0.5,
                         self.grid_spacing_mm)

    @property
    def n_substeps_per_sample(self) -> int:
        max_dt = self.cfl_target * self.grid_spacing_mm / (
            np.sqrt(3.0) * self.wave_speed_mm_s
        )
        return max(1, int(np.ceil((1.0 / self.sample_rate_hz) / max_dt)))

    @property
    def dt_internal_s(self) -> float:
        return 1.0 / (self.sample_rate_hz * self.n_substeps_per_sample)

    @property
    def cfl_number(self) -> float:
        return (self.wave_speed_mm_s * self.dt_internal_s
                / self.grid_spacing_mm * np.sqrt(3.0))


class ScalarAcousticFDTD:
    """Small 3D variable-coefficient scalar acoustic wave solver."""

    def __init__(self, stock: RemainingStock, config: FDTDConfig,
                 rng: np.random.Generator):
        self.stock, self.config, self.rng = stock, config, rng
        self.dx = config.grid_spacing_mm
        self.x, self.y, self.z = config.x, config.y, config.z
        self.shape = (len(self.x), len(self.y), len(self.z))
        if min(self.shape) < 4:
            raise ValueError("FDTD grid requires at least four cells along each axis")
        if config.cfl_number >= 1.0:
            raise ValueError("Unstable FDTD time step; reduce the CFL target")
        self.c2, self.damping, self.solid = self._build_medium()
        self.sensor_indices = tuple(self._nearest_index(p)
                                    for p in config.sensor_positions_mm)
        if len(set(self.sensor_indices)) != len(self.sensor_indices):
            raise ValueError("FDTD sensors must map to distinct grid cells")

    def _nearest_index(self, point_mm) -> tuple[int, int, int]:
        point = np.asarray(point_mm, dtype=float)
        return tuple(int(np.argmin(np.abs(axis - value)))
                     for axis, value in zip((self.x, self.y, self.z), point))

    def _build_medium(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cfg = self.config
        xx, yy, zz = np.meshgrid(self.x, self.y, self.z, indexing="ij")
        in_blank = ((xx >= 0) & (xx <= cfg.length_mm)
                    & (yy >= 0) & (yy <= cfg.width_mm)
                    & (zz >= 0) & (zz <= cfg.height_mm))
        ix = np.clip(np.rint(xx / cfg.length_mm * (self.stock.nx - 1)).astype(int),
                     0, self.stock.nx - 1)
        iy = np.clip(np.rint(yy / cfg.width_mm * (self.stock.ny - 1)).astype(int),
                     0, self.stock.ny - 1)
        iz = np.clip(np.rint(zz / cfg.height_mm * (self.stock.nz - 1)).astype(int),
                     0, self.stock.nz - 1)
        solid = in_blank & self.stock.occupancy[ix, iy, iz].astype(bool)
        void = in_blank & ~solid
        fixture = ~in_blank

        raw = self.rng.normal(0.0, 1.0, size=self.shape)
        smooth = gaussian_filter(raw, sigma=1.0, mode="nearest")
        smooth /= np.std(smooth) + 1e-12
        heterogeneity = 1.0 + cfg.heterogeneity_std * smooth
        velocity = cfg.wave_speed_mm_s * heterogeneity
        velocity = np.where(fixture, 3.2e6 * heterogeneity, velocity)
        velocity = np.where(void, 0.55e6, velocity)
        c2 = velocity**2

        ii, jj, kk = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]),
                                 np.arange(self.shape[2]), indexing="ij")
        distance = np.minimum.reduce((ii, self.shape[0] - 1 - ii,
                                       jj, self.shape[1] - 1 - jj,
                                       kk, self.shape[2] - 1 - kk)).astype(float)
        sponge = np.clip((cfg.sponge_layers - distance)
                         / max(cfg.sponge_layers, 1), 0.0, 1.0)
        damping = 1.0e4 + 2.5e6 * sponge + void * 2.5e6 + fixture * 1.5e5
        return c2, damping.astype(float), solid

    def _source_waveform(self, event_class: str, rng: np.random.Generator) -> np.ndarray:
        dt = self.config.dt_internal_s
        n = self.config.n_samples * self.config.n_substeps_per_sample
        time = np.arange(n) * dt
        frequency = self.config.source_frequency_hz * rng.uniform(0.92, 1.08)
        centre = 2.2e-6
        tau = time - centre
        if event_class == "internal_crack":
            q = np.pi * frequency * tau
            wave = (1.0 - 2.0 * q**2) * np.exp(-q**2)
        elif event_class == "tool_contact":
            envelope = np.exp(-0.5 * (tau / 2.8e-6)**2)
            wave = envelope * (np.sin(2 * np.pi * frequency * tau)
                                + 0.28 * np.sin(2 * np.pi * 1.7 * frequency * tau + 0.4))
        elif event_class == "chatter":
            active = (time >= centre) & (time <= centre + 28e-6)
            envelope = np.zeros_like(time)
            envelope[active] = np.exp(-(time[active] - centre) / 42e-6)
            modulation = 1.0 + 0.42 * np.sin(2 * np.pi * 19e3 * tau)
            wave = envelope * modulation * np.sin(2 * np.pi * 0.68 * frequency * tau)
        else:
            raise ValueError(f"Unknown event class: {event_class}")
        return wave.astype(float)

    def _spatial_source(self, source_mm: np.ndarray) -> np.ndarray:
        ix, iy, iz = self._nearest_index(source_mm)
        if not self.solid[ix, iy, iz]:
            raise ValueError("Source location maps to removed stock / void")
        grid = np.zeros(self.shape, dtype=float)
        sigma_cells = 0.65
        for i in range(max(0, ix - 2), min(self.shape[0], ix + 3)):
            for j in range(max(0, iy - 2), min(self.shape[1], iy + 3)):
                for k in range(max(0, iz - 2), min(self.shape[2], iz + 3)):
                    if self.solid[i, j, k]:
                        d2 = (i - ix)**2 + (j - iy)**2 + (k - iz)**2
                        grid[i, j, k] = np.exp(-0.5 * d2 / sigma_cells**2)
        grid /= grid.sum() + 1e-12
        return grid

    def _div_c2_grad(self, field: np.ndarray) -> np.ndarray:
        """Conservative flux-form div(c^2 grad(u)) on interior cells."""
        dx = self.dx
        cx = 0.5 * (self.c2[1:, :, :] + self.c2[:-1, :, :])
        cy = 0.5 * (self.c2[:, 1:, :] + self.c2[:, :-1, :])
        cz = 0.5 * (self.c2[:, :, 1:] + self.c2[:, :, :-1])
        fx = cx * (field[1:, :, :] - field[:-1, :, :]) / dx
        fy = cy * (field[:, 1:, :] - field[:, :-1, :]) / dx
        fz = cz * (field[:, :, 1:] - field[:, :, :-1]) / dx
        divx = (fx[1:, 1:-1, 1:-1] - fx[:-1, 1:-1, 1:-1]) / dx
        divy = (fy[1:-1, 1:, 1:-1] - fy[1:-1, :-1, 1:-1]) / dx
        divz = (fz[1:-1, 1:-1, 1:] - fz[1:-1, 1:-1, :-1]) / dx
        return divx + divy + divz

    def simulate(self, source_mm: np.ndarray, event_class: str,
                 rng: np.random.Generator | None = None) -> np.ndarray:
        """Return [sensors, output_samples] pressure-like synthetic waveforms."""
        rng = self.rng if rng is None else rng
        cfg = self.config
        source_wave = self._source_waveform(event_class, rng)
        source_shape = self._spatial_source(np.asarray(source_mm, dtype=float))
        u = np.zeros(self.shape, dtype=float)
        previous = np.zeros_like(u)
        output = np.zeros((len(self.sensor_indices), cfg.n_samples), dtype=float)
        dt, dt2 = cfg.dt_internal_s, cfg.dt_internal_s**2
        n_sub = cfg.n_substeps_per_sample
        source_scale = 1.0e13
        for step, source_value in enumerate(source_wave):
            laplacian = self._div_c2_grad(u)
            centre = u[1:-1, 1:-1, 1:-1]
            prior = previous[1:-1, 1:-1, 1:-1]
            sigma = self.damping[1:-1, 1:-1, 1:-1]
            force = source_scale * source_value * source_shape[1:-1, 1:-1, 1:-1]
            next_u = np.zeros_like(u)
            next_u[1:-1, 1:-1, 1:-1] = (
                2.0 * centre - (1.0 - sigma * dt) * prior
                + dt2 * (laplacian + force)
            ) / (1.0 + sigma * dt)
            previous, u = u, next_u
            if step % n_sub == n_sub - 1:
                sample_idx = step // n_sub
                if sample_idx < cfg.n_samples:
                    for sensor_no, grid_idx in enumerate(self.sensor_indices):
                        output[sensor_no, sample_idx] = u[grid_idx]

        peak = float(np.max(np.abs(output)))
        if peak > 0:
            output = output / peak * rng.uniform(0.75, 1.15)
        gains = rng.uniform(0.94, 1.06, size=(output.shape[0], 1))
        output = output * gains + rng.normal(0.0, cfg.noise_std, size=output.shape)
        return output.astype(np.float32)


def generate_independent_dataset(samples_per_class: int, seed: int = 2026,
                                 fdtd_config: FDTDConfig | None = None):
    """Generate labelled waveforms from the independent 3D scalar-acoustic FDTD model."""
    import pandas as pd
    from .config import CLASS_TO_ID, EVENT_CLASSES

    if samples_per_class < 1:
        raise ValueError("samples_per_class must be positive")
    cfg = fdtd_config or FDTDConfig(seed=seed)
    rng = np.random.default_rng(seed)
    all_signals, rows = [], []
    x_values, y_values, z_values = cfg.x, cfg.y, cfg.z
    for class_name in EVENT_CLASSES:
        for _ in range(samples_per_class):
            progress = float(rng.uniform(4.0, cfg.length_mm - 4.0))
            stock = RemainingStock(length_mm=cfg.length_mm, width_mm=cfg.width_mm,
                height_mm=cfg.height_mm, nx=41, ny=31, nz=11)
            stock.advance(progress)
            tool = stock.tool_contact_position(progress)
            if class_name == "internal_crack":
                candidates = np.asarray([
                    (x, y, z) for x in x_values[2:-2]
                    for y in y_values[2:-2] for z in z_values[1:-1]
                    if stock.contains_solid(np.array([x, y, z]))
                    and np.linalg.norm(np.array([x, y, z]) - tool) > 4.5
                ])
                if len(candidates) == 0:
                    raise RuntimeError("No valid internal source locations in this stock state")
                source = candidates[int(rng.integers(0, len(candidates)))]
            elif class_name == "tool_contact":
                source = tool + rng.normal(0.0, [0.35, 0.35, 0.25])
                source[2] = min(source[2], stock.pocket_floor_z_mm - 1.0)
                source = np.clip(source, [2, 2, 2],
                                 [cfg.length_mm - 2, cfg.width_mm - 2, cfg.height_mm - 2])
            else:
                source = tool + rng.normal(0.0, [1.3, 1.0, 0.5])
                source[2] = min(source[2], stock.pocket_floor_z_mm - 1.0)
                source = np.clip(source, [2, 2, 2],
                                 [cfg.length_mm - 2, cfg.width_mm - 2, cfg.height_mm - 2])
            local_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
            solver = ScalarAcousticFDTD(stock, cfg, local_rng)
            signal = solver.simulate(source, class_name, local_rng)
            all_signals.append(signal)
            rows.append({
                "event_id": len(rows), "event_class": class_name,
                "class_id": CLASS_TO_ID[class_name],
                "toolpath_x_mm": float(tool[0]), "toolpath_y_mm": float(tool[1]),
                "toolpath_z_mm": float(tool[2]),
                "toolpath_progress_x_mm": progress,
                "source_x_mm": float(source[0]), "source_y_mm": float(source[1]),
                "source_z_mm": float(source[2]),
                "simulation_model": "independent_3d_scalar_acoustic_fdtd",
                "simulation_only": True,
            })
    order = rng.permutation(len(rows))
    signals = np.asarray(all_signals, dtype=np.float32)[order]
    metadata = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
    return signals, metadata, cfg
