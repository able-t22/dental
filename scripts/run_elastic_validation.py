#!/usr/bin/env python3
"""Run the synthetic 3-D elastic-wave cross-condition study."""
from __future__ import annotations

import argparse
import json

from dental_ae.elastic_validation import run_elastic_validation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="elastic_validation")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--train-per-class", type=int, default=4)
    parser.add_argument("--test-per-class", type=int, default=3)
    args = parser.parse_args()
    result = run_elastic_validation(
        output_dir=args.output,
        seed=args.seed,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
