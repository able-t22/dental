#!/usr/bin/env python3
"""Run the optional third-party Deepwave 3-D elastic reference comparison."""
from __future__ import annotations

import argparse
import json

from dental_ae.deepwave_reference import run_deepwave_interface_reference


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",default="deepwave_reference")
    parser.add_argument("--dx-mm",type=float,default=0.5)
    parser.add_argument("--nt",type=int,default=1400)
    parser.add_argument("--dt-ns",type=float,default=10.0)
    parser.add_argument("--accuracy",type=int,choices=(2,4,6,8),default=4)
    parser.add_argument("--pml-width",type=int,default=8)
    args=parser.parse_args()
    result=run_deepwave_interface_reference(
        output_dir=args.output,dx_mm=args.dx_mm,nt=args.nt,dt_ns=args.dt_ns,
        accuracy=args.accuracy,pml_width=args.pml_width
    )
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
