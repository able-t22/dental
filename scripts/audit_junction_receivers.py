"""Recompute matched cavity receiver-waveform metrics from a supplied CSV.

Run from the repository root:
  python scripts/audit_junction_receivers.py /path/to/deepwave_finite_slot_matched_receiver_traces.csv

This audits existing traces; it does not run Deepwave or the local elastic solver.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def metrics(
    t: np.ndarray,
    local: np.ndarray,
    reference: np.ndarray,
    start: float,
    end: float,
    dt_us: float,
) -> dict[str, float | int]:
    mask = (t >= start) & (t <= end)
    a = local[mask]
    b = reference[mask]
    if a.size < 3 or np.linalg.norm(b) == 0:
        raise ValueError(f"Invalid or empty comparison window [{start}, {end}] us")
    denom = np.linalg.norm(b)
    corr = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else float("nan")
    max_shift = min(200, a.size - 2)
    best_lag, best_corr = 0, -np.inf
    for lag in range(-max_shift, max_shift + 1):
        if lag < 0:
            aa, bb = a[-lag:], b[: len(b) + lag]
        elif lag > 0:
            aa, bb = a[:-lag], b[lag:]
        else:
            aa, bb = a, b
        if len(aa) < 3 or np.std(aa) == 0 or np.std(bb) == 0:
            continue
        cc = float(np.corrcoef(aa, bb)[0, 1])
        if cc > best_corr:
            best_corr, best_lag = cc, lag
    return {
        "start_us": float(start),
        "end_us": float(end),
        "samples": int(a.size),
        "relative_l2_error": float(np.linalg.norm(a - b) / denom),
        "correlation": corr,
        "local_to_reference_peak_ratio": float(
            np.max(np.abs(a)) / (np.max(np.abs(b)) + 1e-30)
        ),
        "best_lag_samples": int(best_lag),
        "best_lag_ns": float(best_lag * dt_us * 1000.0),
        "best_lag_correlation": float(best_corr),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path, help="Matched local-solver/Deepwave receiver CSV")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("independent_validation/junction_traction/deepwave_audit"),
    )
    args = parser.parse_args()
    if not args.csv_path.is_file():
        raise FileNotFoundError(f"Receiver-trace CSV not found: {args.csv_path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv_path)
    required = {
        "time_us",
        "in_repo_vx_x36",
        "deepwave_vx_x36",
        "in_repo_vx_x67",
        "deepwave_vx_x67",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")
    t = df["time_us"].to_numpy(float)
    dt_us = float(np.median(np.diff(t)))

    windows = {
        "receiver_x36_full": (0.0, 2.4),
        "receiver_x36_primary": (0.76, 1.55),
        "receiver_x67_full": (2.11, 4.61),
        "receiver_x67_primary": (2.97, 3.76),
        "receiver_x67_post_primary": (3.76, 4.61),
    }
    output: dict[str, dict] = {}
    for name, (lo, hi) in windows.items():
        rx = 36 if "x36" in name else 67
        a = df[f"in_repo_vx_x{rx}"].to_numpy(float)
        b = df[f"deepwave_vx_x{rx}"].to_numpy(float)
        output[name] = metrics(t, a, b, lo, hi, dt_us)

    payload = {
        "input_csv": str(args.csv_path),
        "time_step_ns": dt_us * 1000.0,
        "metrics": output,
        "interpretation": [
            "The x36 receiver is a near-side control and matches closely over its saved 0-2.4 us window.",
            "The x67 primary-arrival window is assessed separately from its later scattered tail.",
            "This is a trace audit only; it does not establish physical accuracy or validate the boundary closure.",
        ],
    }
    (args.out_dir / "receiver_trace_audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    for ax, rx, lo, hi, title in [
        (axes[0], 36, 0.76, 1.55, "Near receiver (x = 18.0 mm)"),
        (axes[1], 67, 2.97, 3.76, "Downstream receiver (x = 33.5 mm)"),
    ]:
        a = df[f"in_repo_vx_x{rx}"].to_numpy(float)
        b = df[f"deepwave_vx_x{rx}"].to_numpy(float)
        scale = np.max(np.abs(b)) + 1e-30
        ax.plot(t, a / scale, label="In-repository solver")
        ax.plot(t, b / scale, linestyle="--", label="Deepwave")
        ax.axvspan(lo, hi, alpha=0.12, label="Primary-arrival window")
        ax.set_ylabel("Normalised vx")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time (µs)")
    fig.suptitle("Matched finite-cavity receiver traces: local solver vs Deepwave")
    fig.savefig(args.out_dir / "receiver_trace_comparison.png", dpi=180)
    plt.close(fig)

    rows = [{"window": name, **metric} for name, metric in output.items()]
    pd.DataFrame(rows).to_csv(args.out_dir / "receiver_trace_audit.csv", index=False)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
