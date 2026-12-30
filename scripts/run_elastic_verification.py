#!/usr/bin/env python3
"""Run analytical plane-wave and independent staggered-grid elastic verification."""
from __future__ import annotations

import argparse
import json

from dental_ae.elastic_verification import run_elastic_verification


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="elastic_verification")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    result = run_elastic_verification(args.output, args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
