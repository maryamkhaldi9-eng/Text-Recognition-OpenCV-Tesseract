"""
Loader for the ICDAR 2019 SROIE scanned-receipt dataset (real data).

Expected layout (created by scripts/download_sroie.py):
    data/sroie/img/000.jpg      receipt scan
    data/sroie/box/000.csv      one text line per row: x1,y1,x2,y2,x3,y3,x4,y4,TEXT
    data/sroie/key/000.json     {"company", "date", "address", "total"}

Labels are upper-case, so SROIE scoring is case-insensitive. A few labels contain
annotation errors (e.g. "SDN BND" for "SDN BHD"); these count against every
method equally.
"""
import json
import os

import cv2


def list_ids(root):
    return sorted(f[:-4] for f in os.listdir(os.path.join(root, "img")) if f.endswith(".jpg"))


def load_image(root, rid):
    return cv2.imread(os.path.join(root, "img", f"{rid}.jpg"))


def load_lines(root, rid):
    """List of (x0, y0, x1, y1, text) axis-aligned boxes for each annotated line."""
    out = []
    with open(os.path.join(root, "box", f"{rid}.csv"), encoding="utf-8", errors="ignore") as fh:
        for row in fh:
            parts = row.rstrip("\n").split(",", 8)
            if len(parts) < 9 or not parts[8].strip():
                continue
            try:
                xs = [int(v) for v in parts[0:8:2]]
                ys = [int(v) for v in parts[1:8:2]]
            except ValueError:
                continue
            out.append((min(xs), min(ys), max(xs), max(ys), parts[8].strip()))
    return out


def load_keys(root, rid):
    with open(os.path.join(root, "key", f"{rid}.json"), encoding="utf-8", errors="ignore") as fh:
        return json.load(fh)


def crop_line(gray, box, pad=4):
    x0, y0, x1, y1, _ = box
    h, w = gray.shape[:2]
    return gray[max(y0 - pad, 0):min(y1 + pad, h), max(x0 - pad, 0):min(x1 + pad, w)]
