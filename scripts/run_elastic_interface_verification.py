#!/usr/bin/env python3
"""Run 3-D staggered-grid interface, mode-conversion and free-surface checks."""
from __future__ import annotations

import argparse
import json

from dental_ae.elastic_interface_verification import run_3d_interface_verification


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="elastic_interface_verification")
    args=parser.parse_args()
    result=run_3d_interface_verification(args.output)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
