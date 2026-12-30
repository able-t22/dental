#!/usr/bin/env python3
"""Run leave-one-sensor-out 3D localisation sensitivity on saved synthetic events."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dental_ae.config import SimulationConfig
from dental_ae.dataset import make_toolpath_stage
from dental_ae.geometry import RemainingStock
from dental_ae.localisation_uncertainty import leave_one_sensor_out_sensitivity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="research_outputs_v2")
    parser.add_argument("--events", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(args.input)
    arrays = np.load(root / "synthetic_ae_dataset.npz")
    signals = arrays["signals"]
    metadata = pd.read_csv(root / "synthetic_event_metadata.csv")
    ids = metadata.index[metadata.event_class == "internal_crack"].to_numpy()[:args.events]
    config = SimulationConfig(seed=args.seed)
    records = []
    base = RemainingStock(length_mm=config.length_mm, width_mm=config.width_mm,
        height_mm=config.height_mm, nx=config.nx, ny=config.ny, nz=config.nz)
    for event_id in ids:
        row = metadata.iloc[int(event_id)]
        stock, tool = make_toolpath_stage(float(row.toolpath_progress_x_mm), base)
        result = leave_one_sensor_out_sensitivity(
            signals[int(event_id)], stock, config,
            grid_shape=(7, 5, 3), refinement_levels=1,
            exclude_center_mm=tool, exclude_radius_mm=4.0,
        )
        records.append({
            "event_id": int(event_id),
            "known_simulated_source_mm": [
                float(row.source_x_mm), float(row.source_y_mm), float(row.source_z_mm)
            ],
            "result": result,
        })
    (root / "sensor_subset_sensitivity.json").write_text(json.dumps({
        "evidence_type": "synthetic-only sensor-subset sensitivity; not calibrated uncertainty",
        "events": records,
        "limitations": [
            "Every input waveform and coordinate is generated synthetically.",
            "Leave-one-sensor-out spread is a sensitivity diagnostic, not a confidence interval.",
            "Only five virtual sensor channels are available in the current simulation.",
            "The simplified acoustic propagation surrogate is not validated FEM.",
        ],
    }, indent=2), encoding="utf-8")
    rows = []
    for record in records:
        result = record["result"]
        rows.append({
            "event_id": record["event_id"],
            "known_x_mm": record["known_simulated_source_mm"][0],
            "known_y_mm": record["known_simulated_source_mm"][1],
            "known_z_mm": record["known_simulated_source_mm"][2],
            "mean_subset_x_std_mm": result.get("coordinate_std_mm", [None] * 3)[0],
            "mean_subset_y_std_mm": result.get("coordinate_std_mm", [None] * 3)[1],
            "mean_subset_z_std_mm": result.get("coordinate_std_mm", [None] * 3)[2],
            "p90_subset_spread_mm": result.get("p90_distance_from_full_estimate_mm"),
            "max_subset_spread_mm": result.get("max_distance_from_full_estimate_mm"),
        })
    pd.DataFrame(rows).to_csv(root / "sensor_subset_sensitivity.csv", index=False)
    print(f"Wrote sensitivity analysis for {len(records)} synthetic events to {root}")


if __name__ == "__main__":
    main()
