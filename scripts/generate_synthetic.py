#!/usr/bin/env python3
"""Generate the synthetic test set (11 images + ground-truth text) into data/synthetic/.

    python scripts/generate_synthetic.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from textrec.synth import build_dataset, save_dataset  # noqa: E402

if __name__ == "__main__":
    out = os.path.join(ROOT, "data", "synthetic")
    ds = build_dataset(seed=42)
    save_dataset(ds, out)
    print(f"Saved {len(ds)} images + ground truth to {out}")
