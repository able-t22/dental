#!/usr/bin/env python3
"""Run cross-forward-model validation with an independent scalar-acoustic FDTD solver."""
from __future__ import annotations

import argparse
import json

from dental_ae.independent_validation import run_cross_model_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="independent_validation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--ray-samples", type=int, default=900)
    parser.add_argument("--fdtd-per-class", type=int, default=8)
    parser.add_argument("--skip-waveform-inversion", action="store_true")
    args = parser.parse_args()
    result = run_cross_model_validation(
        args.output, args.seed, args.ray_samples, args.fdtd_per_class,
        run_waveform_inversion=not args.skip_waveform_inversion,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
