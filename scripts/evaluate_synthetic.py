#!/usr/bin/env python3
"""
Experiment 1 - synthetic degradations (exact ground truth).

For each of the 11 test images: OCR the raw image, the preprocessed image, and
the confidence-selected result, and compute CER / WER against ground truth.
Then sweep each degradation over a range of strengths (robustness curves).

    python scripts/evaluate_synthetic.py
Outputs: results/synthetic_results.csv, results/synthetic_summary.json,
         results/fig_synthetic_accuracy.png, results/fig_robustness_curves.png
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from textrec.preprocess import preprocess, rotate  # noqa: E402
from textrec.recognize import ocr_text, recognize  # noqa: E402
from textrec.regions import isolate_sign_text  # noqa: E402
from textrec.metrics import cer, wer  # noqa: E402
from textrec import synth  # noqa: E402

OUT = os.path.join(ROOT, "results")


def evaluate_images():
    folder = os.path.join(ROOT, "data", "synthetic")
    if not os.path.isdir(folder):
        synth.save_dataset(synth.build_dataset(), folder)
    ds = synth.load_dataset(folder)
    rows = []
    for name, (img, gt_lines) in ds.items():
        gt = "\n".join(gt_lines)
        psm = 6 if "receipt" in name else 3            # tabular receipt -> one uniform block
        raw = ocr_text(img, psm=3)                       # baseline: default Tesseract settings
        if "scene_sign" in name:                         # scene text: localise the sign first
            pre = ocr_text(isolate_sign_text(img)[0], psm=6)
            steps = "HSV sign segmentation -> invert"
        else:
            bw, st = preprocess(img)
            pre = ocr_text(bw, psm=psm)
            steps = " -> ".join(st)
        sel = recognize(img, psm=psm, strategy="select")
        rows.append(dict(image=name, steps=steps,
                         raw_CER=cer(raw, gt), pre_CER=cer(pre, gt), select_CER=cer(sel.text, gt),
                         raw_WER=wer(raw, gt), pre_WER=wer(pre, gt), select_WER=wer(sel.text, gt),
                         select_source=sel.source))
        print(f"{name:24s} raw {rows[-1]['raw_CER']:6.1%}  pre {rows[-1]['pre_CER']:6.1%}  "
              f"select {rows[-1]['select_CER']:6.1%} ({sel.source})")
    return pd.DataFrame(rows)


def robustness_curves():
    """CER vs degradation strength, raw vs preprocessed."""
    np.random.seed(7)
    clean = synth.render_text(synth.DOC_TEXT, "sans", 34)
    gt = "\n".join(synth.DOC_TEXT)
    sweeps = {
        "Gaussian noise sigma": ([0, 15, 30, 45, 60, 75], lambda v: synth.add_noise(clean, v) if v else clean),
        "Blur sigma (px)": ([0, 1, 2, 3, 4, 5], lambda v: cv2.GaussianBlur(clean, (0, 0), v) if v else clean),
        "Rotation (deg)": ([0, 3, 6, 9, 12, 15], lambda v: rotate(clean, v)),
        "Scale factor": ([1.0, 0.6, 0.4, 0.3, 0.22, 0.18], lambda v: synth.low_res(clean, v)),
    }
    rows = []
    for title, (levels, make) in sweeps.items():
        for v in levels:
            img = make(v)
            rows.append(dict(sweep=title, level=v, raw_CER=cer(ocr_text(img), gt),
                             pre_CER=cer(ocr_text(preprocess(img)[0]), gt)))
    return pd.DataFrame(rows)


def plot_accuracy(df):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(df))
    w = 0.38
    raw_acc = (1 - df.raw_CER.clip(upper=1)) * 100
    pre_acc = (1 - df.pre_CER.clip(upper=1)) * 100
    ax.bar(x - w / 2, raw_acc, w, label="Raw image", color="#b0b7c3")
    ax.bar(x + w / 2, pre_acc, w, label="OpenCV preprocessed", color="#2f6fdf")
    for i, v in enumerate(pre_acc):
        ax.text(i + w / 2, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df.image.str[3:], rotation=30, ha="right")
    ax.set_ylabel("Character accuracy (%) = 1 - CER")
    ax.set_ylim(0, 108)
    ax.set_title("Synthetic test set: Tesseract character accuracy, raw vs preprocessed")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_synthetic_accuracy.png"), dpi=150)


def plot_curves(cv):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (title, g) in zip(axes, cv.groupby("sweep", sort=False)):
        ax.plot(g.level, g.raw_CER * 100, "o-", color="#8a93a3", label="raw")
        ax.plot(g.level, g.pre_CER * 100, "o-", color="#2f6fdf", label="preprocessed")
        ax.set_title(title)
        ax.set_ylabel("CER (%)")
        ax.set_ylim(-3, 103)
        if "Scale" in title:
            ax.invert_xaxis()
        ax.grid(alpha=.3)
    axes[0].legend()
    fig.suptitle("Robustness curves: OCR error as each degradation gets stronger", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_robustness_curves.png"), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    df = evaluate_images()
    df.to_csv(os.path.join(OUT, "synthetic_results.csv"), index=False)
    plot_accuracy(df)
    cv = robustness_curves()
    cv.to_csv(os.path.join(OUT, "robustness_curves.csv"), index=False)
    plot_curves(cv)
    summary = {k: float(df[k].mean()) for k in
               ["raw_CER", "pre_CER", "select_CER", "raw_WER", "pre_WER", "select_WER"]}
    summary["raw_char_accuracy"] = float((1 - df.raw_CER.clip(upper=1)).mean())
    summary["pre_char_accuracy"] = float((1 - df.pre_CER.clip(upper=1)).mean())
    summary["select_char_accuracy"] = float((1 - df.select_CER.clip(upper=1)).mean())
    json.dump(summary, open(os.path.join(OUT, "synthetic_summary.json"), "w"), indent=2)
    print("\nMean character accuracy  raw {raw_char_accuracy:.1%}  preprocessed {pre_char_accuracy:.1%}  "
          "selected {select_char_accuracy:.1%}".format(**summary))
    print(cv.to_string(index=False))
