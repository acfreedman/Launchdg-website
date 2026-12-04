"""Check rhythm-irregularity detection against expert labels on real ECGs.

Streams segments of the MIT-BIH Atrial Fibrillation Database from PhysioNet.
Usage:  python scripts/validate_afdb.py [--records 04015 04043 ...]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from cardiosignal.evaluation import validate_afdb  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="*")
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--out", help="optional CSV for the per-window results")
    a = ap.parse_args()
    res = validate_afdb(a.records, threshold=a.threshold,
                        progress=lambda k, n, r: print(f"[{k + 1}/{n}] {r}", flush=True))
    w = res.pop("windows")
    if a.out:
        w.to_csv(a.out, index=False)
    for k, v in res.items():
        print(f"{k:22s} {v:.3f}" if isinstance(v, float) else f"{k:22s} {v}")
