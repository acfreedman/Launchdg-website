"""Run every simulated scenario through the engine and report detection performance.

Usage:  python scripts/evaluate.py [--seeds 5] [--days 28]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cardiosignal.evaluation import evaluate_scenarios  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--days", type=int, default=28)
    args = ap.parse_args()
    table = evaluate_scenarios(seeds=range(args.seeds), days=args.days)
    import pandas as pd
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
