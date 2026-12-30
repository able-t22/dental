"""Synthetic-only dataset generation with explicit labels and source ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .acoustics import simulate_multichannel_event
from .config import CLASS_TO_ID, EVENT_CLASSES, SimulationConfig
from .geometry import RemainingStock


def make_toolpath_stage(progress_x_mm: float, stock: RemainingStock) -> tuple[RemainingStock, np.ndarray]:
    stage_stock = RemainingStock(
        length_mm=stock.length_mm, width_mm=stock.width_mm, height_mm=stock.height_mm,
        nx=stock.nx, ny=stock.ny, nz=stock.nz, pocket_y_mm=stock.pocket_y_mm,
        pocket_radius_mm=stock.pocket_radius_mm, pocket_floor_z_mm=stock.pocket_floor_z_mm,
    )
    stage_stock.advance(progress_x_mm)
    return stage_stock, stage_stock.tool_contact_position(progress_x_mm)


def _sample_source(event_class: str, tool_position: np.ndarray, stock: RemainingStock,
                   rng: np.random.Generator) -> np.ndarray:
    if event_class == "tool_contact":
        source = tool_position + rng.normal(0.0, [0.7, 0.55, 0.45], size=3)
        source[0] = np.clip(source[0], 0.5, stock.length_mm - 0.5)
        source[1] = np.clip(source[1], 0.5, stock.width_mm - 0.5)
        source[2] = np.clip(source[2], 0.5, stock.height_mm - 0.5)
        return source
    if event_class == "internal_crack":
        for _ in range(100):
            candidate = np.array([
                rng.uniform(3.0, stock.length_mm - 3.0),
                rng.uniform(3.0, stock.width_mm - 3.0),
                rng.uniform(1.0, stock.height_mm - 1.0),
            ])
            if stock.contains_solid(candidate) and np.linalg.norm(candidate - tool_position) > 4.0:
                return candidate
        return np.array([stock.length_mm * 0.5, 5.0, stock.height_mm * 0.45])
    source = tool_position + rng.normal(0.0, [1.2, 1.0, 0.7], size=3)
    source[0] = np.clip(source[0], 0.5, stock.length_mm - 0.5)
    source[1] = np.clip(source[1], 0.5, stock.width_mm - 0.5)
    source[2] = np.clip(source[2], 0.5, stock.height_mm - 0.5)
    return source


def generate_dataset(n_samples: int, config: SimulationConfig, seed: int | None = None
                     ) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Generate synthetic signals, metadata, and physical arrival-time labels."""
    if n_samples < 30:
        raise ValueError("n_samples must be at least 30 to represent all event classes.")
    rng = np.random.default_rng(config.seed if seed is None else seed)
    base_stock = RemainingStock(
        length_mm=config.length_mm, width_mm=config.width_mm, height_mm=config.height_mm,
        nx=config.nx, ny=config.ny, nz=config.nz,
    )
    signals = np.zeros((n_samples, len(config.sensor_positions_mm), config.n_samples), dtype=np.float32)
    delay_labels = np.zeros((n_samples, len(config.sensor_positions_mm)), dtype=np.float32)
    rows: list[dict[str, float | int | str]] = []

    for i in range(n_samples):
        event_class = EVENT_CLASSES[i % len(EVENT_CLASSES)]
        progress = float(rng.uniform(2.0, config.length_mm - 2.0))
        stock, tool_position = make_toolpath_stage(progress, base_stock)
        source = _sample_source(event_class, tool_position, stock, rng)
        waveforms, delays = simulate_multichannel_event(source, event_class, stock, config, rng)
        signals[i] = waveforms
        delay_labels[i] = delays
        rows.append({
            "event_id": i, "event_class": event_class, "class_id": CLASS_TO_ID[event_class],
            "toolpath_progress_x_mm": progress,
            "toolpath_x_mm": float(tool_position[0]),
            "toolpath_y_mm": float(tool_position[1]),
            "toolpath_z_mm": float(tool_position[2]),
            "source_x_mm": float(source[0]), "source_y_mm": float(source[1]),
            "source_z_mm": float(source[2]), "stock_removed_progress_mm": progress,
            "simulation_only": True,
        })
    return signals, pd.DataFrame(rows), delay_labels
