#!/usr/bin/env python3
"""
Experiment 2 - real scanned receipts (ICDAR 2019 SROIE).

Two tasks on a random, fixed sample of receipts (seed 0). The 15 receipts used
while developing the extraction rules (seed 123) are excluded from the sample.

  A. Line recognition: each annotated text line is cropped and recognised
     (PSM 7) three ways - raw, adaptive preprocessing, confidence-guided
     selection - and scored with case-insensitive CER and exact-line accuracy.
  B. Key-information extraction: the whole receipt is recognised (PSM 6) and the
     DATE and TOTAL are extracted with regular expressions and compared with
     the dataset's labels.

    python scripts/download_sroie.py          # once
    python scripts/evaluate_sroie.py --n 100  # ~10-20 min on a laptop

Outputs in results/: sroie_lines.csv, sroie_pages.csv, sroie_summary.json,
fig_sroie_cer.png, fig_char_confusion.png, fig_sroie_examples.png
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from textrec import sroie  # noqa: E402
from textrec.preprocess import to_gray  # noqa: E402
from textrec.recognize import recognize  # noqa: E402
from textrec.metrics import cer, char_confusions  # noqa: E402
from textrec.extract import (extract_date, extract_total,  # noqa: E402
                             normalise_label_date, normalise_label_total)

DATA = os.path.join(ROOT, "data", "sroie")
OUT = os.path.join(ROOT, "results")


def pick(raw, pre):
    """Confidence-guided selection."""
    return pre if pre.confidence > raw.confidence else raw


def process_receipt(rid):
    img = sroie.load_image(DATA, rid)
    gray = to_gray(img)
    lines = []
    for box in sroie.load_lines(DATA, rid):
        crop = sroie.crop_line(gray, box)
        if crop.size == 0 or min(crop.shape) < 5:
            continue
        gt = box[4]
        raw = recognize(crop, psm=7, strategy="raw")
        padded = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
        pre = recognize(padded, psm=7, strategy="preprocessed")
        sel = pick(raw, pre)
        lines.append(dict(rid=rid, gt=gt, raw=raw.text, pre=pre.text, sel=sel.text,
                          raw_conf=raw.confidence, pre_conf=pre.confidence, sel_source=sel.source,
                          raw_CER=cer(raw.text, gt, True), pre_CER=cer(pre.text, gt, True),
                          sel_CER=cer(sel.text, gt, True), box=box[:4]))

    keys = sroie.load_keys(DATA, rid)
    label_date, label_total = normalise_label_date(keys.get("date")), normalise_label_total(keys.get("total"))
    page = dict(rid=rid, label_date=str(label_date), label_total=label_total)
    raw = recognize(img, psm=6, strategy="raw")
    pre = recognize(img, psm=6, strategy="preprocessed")
    for name, res in [("raw", raw), ("pre", pre), ("sel", pick(raw, pre))]:
        d, t = extract_date(res.text), extract_total(res.text)
        page[f"{name}_date"], page[f"{name}_total"] = str(d), t
        page[f"{name}_date_ok"] = d is not None and d == label_date
        page[f"{name}_total_ok"] = t is not None and t == label_total
    page["sel_source"] = pick(raw, pre).source
    return lines, page


def make_figures(L, P):
    # 1) CER comparison and distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    names = ["raw", "pre", "sel"]
    labels = ["Raw", "Preprocessed", "Confidence-select"]
    colours = ["#b0b7c3", "#7fa7ea", "#2f6fdf"]
    means = [L[f"{n}_CER"].mean() * 100 for n in names]
    exact = [(L[f"{n}_CER"] == 0).mean() * 100 for n in names]
    axes[0].bar(labels, means, color=colours)
    for i, v in enumerate(means):
        axes[0].text(i, v + .2, f"{v:.1f}%", ha="center")
    axes[0].set_title("Line CER (lower is better)")
    axes[0].set_ylabel("mean CER (%)")
    axes[1].bar(labels, exact, color=colours)
    for i, v in enumerate(exact):
        axes[1].text(i, v + .5, f"{v:.1f}%", ha="center")
    axes[1].set_title("Lines read perfectly (higher is better)")
    axes[1].set_ylim(0, 100)
    bins = [0, .001, .05, .1, .2, .4, .7, 1.01, 10]
    tick = ["0", "<5", "5-10", "10-20", "20-40", "40-70", "70-100", ">100"]
    for n, lab, c in zip(names, labels, colours):
        h, _ = np.histogram(L[f"{n}_CER"].clip(upper=9), bins=bins)
        axes[2].plot(range(len(h)), h / len(L) * 100, "o-", color=c, label=lab)
    axes[2].set_xticks(range(len(tick)))
    axes[2].set_xticklabels(tick)
    axes[2].set_xlabel("line CER (%)")
    axes[2].set_ylabel("% of lines")
    axes[2].set_title("Distribution of line errors")
    axes[2].legend()
    fig.suptitle(f"SROIE real receipts: {len(L)} text lines from {L.rid.nunique()} receipts", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sroie_cer.png"), dpi=150, bbox_inches="tight")

    # 2) Character confusion matrix (selected output)
    conf = Counter()
    for _, r in L.iterrows():
        conf.update(char_confusions(r["sel"], r["gt"]))
    subs = {k: v for k, v in conf.items() if k[0] and k[1]}
    top = sorted(subs.items(), key=lambda kv: -kv[1])[:25]
    chars_true = sorted({k[0] for k, _ in top})
    chars_pred = sorted({k[1] for k, _ in top})
    M = np.zeros((len(chars_true), len(chars_pred)), int)
    for (a, b), v in top:
        M[chars_true.index(a), chars_pred.index(b)] = v
    fig, ax = plt.subplots(figsize=(max(6, len(chars_pred) * .45), max(4, len(chars_true) * .42)))
    ax.imshow(M, cmap="Blues")
    ax.set_xticks(range(len(chars_pred)))
    show = lambda c: "space" if c == " " else c
    ax.set_xticklabels([show(c) for c in chars_pred], rotation=0)
    ax.set_yticks(range(len(chars_true)))
    ax.set_yticklabels([show(c) for c in chars_true])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, M[i, j], ha="center", va="center",
                        color="white" if M[i, j] > M.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted character")
    ax.set_ylabel("true character")
    ax.set_title("Most frequent character substitutions (SROIE)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_char_confusion.png"), dpi=150)
    dels = sum(v for k, v in conf.items() if not k[1])
    ins = sum(v for k, v in conf.items() if not k[0])
    return top, sum(subs.values()), dels, ins


def make_examples(L):
    """Visual success / failure examples (distinct texts, readable crops)."""
    L = L[L["gt"].str.len() >= 8].drop_duplicates("gt")
    def spread(df, positions):           # pick rows at these positions, if the sample is big enough
        return df.iloc[[p for p in positions if p < len(df)]]
    good = spread(L[L.sel_CER == 0].sort_values("gt", key=lambda s: -s.str.len()), [0, 5, 10])
    fixed = L[(L.raw_CER - L.sel_CER > 0.25) & (L.sel_CER < 0.1)].head(3)
    bad = spread(L[L.sel_CER > 0.6].sort_values("sel_CER", ascending=False), [0, 3, 6])
    groups = [("Correct", good), ("Fixed by preprocessing + selection", fixed), ("Failure", bad)]
    rows = sum(len(g) for _, g in groups)
    if rows == 0:
        return
    fig, axes = plt.subplots(rows, 1, figsize=(9, 0.95 * rows), squeeze=False)
    axes = axes[:, 0]
    k = 0
    for title, g in groups:
        for _, r in g.iterrows():
            gray = to_gray(sroie.load_image(DATA, r["rid"]))
            x0, y0, x1, y1 = r["box"]
            crop = gray[max(y0 - 4, 0):y1 + 4, max(x0 - 4, 0):x1 + 4]
            ax = axes[k]
            ax.imshow(crop, cmap="gray", aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            raw_note = "" if r["raw"] == r["sel"] else f"   (raw OCR: {r['raw']})"
            ax.set_title(f"[{title}]  truth: {r['gt']}   |   OCR: {r['sel']}{raw_note}", fontsize=7.5, loc="left")
            k += 1
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sroie_examples.png"), dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="number of receipts to evaluate")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--figures-only", action="store_true", help="redraw figures from saved CSVs")
    args = ap.parse_args()
    if args.figures_only:
        import ast
        L = pd.read_csv(os.path.join(OUT, "sroie_lines.csv"), keep_default_na=False)
        for c in ["raw_CER", "pre_CER", "sel_CER"]:
            L[c] = L[c].astype(float)
        L["box"] = L["box"].apply(ast.literal_eval)
        make_figures(L, None)
        make_examples(L)
        print("figures redrawn")
        sys.exit(0)
    if not os.path.isdir(os.path.join(DATA, "img")):
        sys.exit("SROIE not found - run: python scripts/download_sroie.py")
    os.makedirs(OUT, exist_ok=True)

    ids = sroie.list_ids(DATA)
    dev = set(random.Random(123).sample(ids, 15))           # used while writing extract.py
    pool_ids = [i for i in ids if i not in dev]
    sample = sorted(random.Random(0).sample(pool_ids, min(args.n, len(pool_ids))))

    t0 = time.time()
    with Pool(args.workers) as pool:
        results = []
        for k, res in enumerate(pool.imap_unordered(process_receipt, sample), 1):
            results.append(res)
            if k % 10 == 0:
                print(f"  {k}/{len(sample)} receipts  ({time.time() - t0:.0f}s)", flush=True)
    L = pd.DataFrame([l for lines, _ in results for l in lines]).sort_values(["rid"]).reset_index(drop=True)
    P = pd.DataFrame([p for _, p in results]).sort_values("rid").reset_index(drop=True)
    L.to_csv(os.path.join(OUT, "sroie_lines.csv"), index=False)
    P.to_csv(os.path.join(OUT, "sroie_pages.csv"), index=False)

    top, n_sub, n_del, n_ins = make_figures(L, P)
    make_examples(L)
    summary = dict(
        receipts=int(len(P)), lines=int(len(L)), seconds=round(time.time() - t0, 1),
        line_CER={n: float(L[f"{n}_CER"].mean()) for n in ["raw", "pre", "sel"]},
        line_CER_median={n: float(L[f"{n}_CER"].median()) for n in ["raw", "pre", "sel"]},
        line_exact={n: float((L[f"{n}_CER"] == 0).mean()) for n in ["raw", "pre", "sel"]},
        selected_preprocessed_share=float((L.sel_source == "preprocessed").mean()),
        date_accuracy={n: float(P[f"{n}_date_ok"].mean()) for n in ["raw", "pre", "sel"]},
        total_accuracy={n: float(P[f"{n}_total_ok"].mean()) for n in ["raw", "pre", "sel"]},
        errors=dict(substitutions=n_sub, deletions=n_del, insertions=n_ins),
        top_confusions=[[a, b, v] for (a, b), v in top[:15]],
    )
    json.dump(summary, open(os.path.join(OUT, "sroie_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))
