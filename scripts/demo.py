#!/usr/bin/env python3
"""
Live demo: recognise text in NEW images or from a webcam.

Examples
    python scripts/demo.py photo.jpg                 # one image (window + console output)
    python scripts/demo.py data/samples/             # every image in a folder
    python scripts/demo.py --webcam                  # live camera: SPACE = read text, Q = quit
    python scripts/demo.py photo.jpg --psm 6 --strategy preprocessed --no-gui

For every input the demo prints the preprocessing steps applied, which result
was kept (raw or preprocessed) and its confidence, the recognised text, the
predicted document type and any date / total found. An annotated image (word
boxes: green = confident, red = uncertain) is saved to results/demo/.
"""
import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from textrec.recognize import recognize, draw_word_boxes, correct_orientation  # noqa: E402
from textrec.extract import extract_date, extract_total  # noqa: E402
from textrec.classify import train_default  # noqa: E402

OUT = os.path.join(ROOT, "results", "demo")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def side_by_side(left, right, height=700):
    """Input and annotated result next to each other, scaled to a common height."""
    def fit(im):
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) if im.ndim == 2 else im
        s = height / im.shape[0]
        return cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    a, b = fit(left), fit(right)
    gap = np.full((height, 12, 3), 255, np.uint8)
    return np.hstack([a, gap, b])


def process(img, args, clf, name="frame"):
    t0 = time.time()
    if args.osd:
        img, r = correct_orientation(img)
        if r:
            print(f"  orientation corrected by {r} degrees")
    res = recognize(img, psm=args.psm, lang=args.lang, strategy=args.strategy)
    dt = time.time() - t0
    vis = draw_word_boxes(res.image, res.words)

    print("=" * 72)
    print(f"{name}   ({dt:.2f} s)")
    if res.steps:
        print("  preprocessing :", " -> ".join(res.steps))
    print(f"  kept result   : {res.source}  (mean word confidence {res.confidence:.1f}%, {len(res.words)} words)")
    if res.text.strip():
        proba = clf.predict_proba([res.text])[0]
        print(f"  document type : {clf.classes_[proba.argmax()]} ({proba.max():.0%})")
        d, t = extract_date(res.text), extract_total(res.text)
        if d:
            print(f"  date found    : {d[0]:02d}/{d[1]:02d}/{d[2]}")
        if t:
            print(f"  total found   : {t}")
    print("-" * 72)
    print(res.text.strip() or "(no text found)")

    os.makedirs(OUT, exist_ok=True)
    stem = os.path.splitext(os.path.basename(name))[0]
    cv2.imwrite(os.path.join(OUT, f"{stem}_boxes.png"), vis)
    with open(os.path.join(OUT, f"{stem}.txt"), "w", encoding="utf-8") as fh:
        fh.write(res.text)
    return side_by_side(img, vis)


def run_files(paths, args, clf):
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            print("cannot read", p)
            continue
        view = process(img, args, clf, p)
        if not args.no_gui:
            cv2.imshow("Text recognition - press any key for next, Q to quit", view)
            if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


def run_webcam(args, clf):
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Cannot open webcam")
    print("Webcam: hold text in front of the camera. SPACE = recognise, Q = quit")
    result_view, n = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        preview = frame.copy()
        cv2.putText(preview, "SPACE: read text   Q: quit", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2)
        cv2.imshow("Camera", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            n += 1
            result_view = process(frame, args, clf, f"webcam_{n:02d}.png")
            cv2.imshow("Result", result_view)
        elif key in (ord("q"), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="OpenCV + Tesseract text recognition demo")
    ap.add_argument("inputs", nargs="*", help="image files or folders")
    ap.add_argument("--webcam", action="store_true", help="use the camera instead of files")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--psm", type=int, default=3, help="Tesseract page segmentation mode (3 page, 6 block, 7 line)")
    ap.add_argument("--lang", default="eng", help="Tesseract language(s), e.g. eng or eng+fra")
    ap.add_argument("--strategy", default="select", choices=["select", "raw", "preprocessed"])
    ap.add_argument("--osd", action="store_true", help="auto-correct 90/180/270 degree rotation")
    ap.add_argument("--no-gui", action="store_true", help="console output only (no windows)")
    args = ap.parse_args()

    clf = train_default()
    if args.webcam:
        run_webcam(args, clf)
        return
    paths = []
    for p in args.inputs:
        if os.path.isdir(p):
            paths += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(IMG_EXT))
        else:
            paths.append(p)
    if not paths:
        ap.error("give at least one image/folder, or --webcam")
    run_files(paths, args, clf)


if __name__ == "__main__":
    main()
