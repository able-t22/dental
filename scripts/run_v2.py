#!/usr/bin/env python3
"""Run the v2 synthetic-only zirconia dental milling AE research pipeline."""
from __future__ import annotations

import argparse
import json

from dental_ae.experiment_v2 import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=900)
    parser.add_argument("--localisation-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="research_outputs_v2")
    args = parser.parse_args()
    result = run_experiment(args.samples, args.output, args.seed, args.localisation_samples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
