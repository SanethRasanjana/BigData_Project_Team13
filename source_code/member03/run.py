"""Run the six stages together or resume at a numbered stage."""

import argparse
from pathlib import Path
from pipeline import ROOT, SOURCE, prepare, session
from modelling import train_models, evaluate


def main(stage=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["guide", "weekly"], default="guide")
    parser.add_argument("--input", type=Path, help="CSV file or directory of CSV files")
    parser.add_argument("--step", type=int, choices=range(1, 7), default=stage)
    args = parser.parse_args()
    guide = args.mode == "guide"
    root = ROOT / "member03_runs" / args.mode
    src = (args.input or (SOURCE if guide else ROOT / "dataset/monthly")).resolve()
    steps = [args.step] if args.step else range(1, 7)
    if 1 in steps and not src.exists():
        parser.error(f"Missing input {src}")
    if root.resolve() in src.parents or src == root.resolve():
        parser.error("Keep input files outside generated output folders.")
    # Invalidate stale dashboard results before recomputing any stage.
    (root / "results/metrics.json").unlink(missing_ok=True)
    if 6 not in steps or 5 in steps:
        (root / "results/training.json").unlink(missing_ok=True)
    spark = session()
    try:
        for i in steps:
            print(f"Step {i} of 6 | {args.mode}", flush=True)
            if i <= 4:
                prepare(spark, root / "data", root / "results", src, guide, i)
            elif i == 5:
                train_models(spark, root, guide)
            else:
                evaluate(spark, root, guide)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
