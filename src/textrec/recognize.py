"""
Tesseract recognition helpers and the confidence-guided selection strategy.

Confidence-guided selection (this project's own addition):
    Preprocessing rescues damaged images but can slightly hurt images that are
    already clean (resampling and thresholding remove detail Tesseract would
    have used). We therefore OCR BOTH the raw and the preprocessed image and keep
    the result whose mean word confidence is higher. On the real SROIE receipts
    this beat both "always raw" and "always preprocess" (see report, Sec. 6).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import pandas as pd
import pytesseract
from pytesseract import Output

from .preprocess import preprocess, to_gray, rotate, binarize, remove_shadow


def tess_config(psm=3, oem=3, extra=""):
    """Build the Tesseract command-line config string."""
    return f"--oem {oem} --psm {psm} {extra}".strip()


def ocr_text(img, psm=3, lang="eng", oem=3, extra=""):
    """Plain text output of Tesseract."""
    return pytesseract.image_to_string(img, lang=lang, config=tess_config(psm, oem, extra))


def ocr_words(img, psm=3, lang="eng", oem=3):
    """Word-level results as a DataFrame: word, conf, x, y, w, h, block, line."""
    d = pytesseract.image_to_data(img, lang=lang, config=tess_config(psm, oem), output_type=Output.DICT)
    rows = []
    for i, word in enumerate(d["text"]):
        conf = float(d["conf"][i])
        if word.strip() and conf >= 0:           # conf = -1 marks layout rows, not words
            rows.append(dict(word=word, conf=conf, x=d["left"][i], y=d["top"][i],
                             w=d["width"][i], h=d["height"][i],
                             block=d["block_num"][i], line=d["line_num"][i]))
    return pd.DataFrame(rows, columns=["word", "conf", "x", "y", "w", "h", "block", "line"])


def words_to_text(words):
    """Rebuild text from ocr_words(): words joined by spaces, one line per (block, line)."""
    if words.empty:
        return ""
    lines = words.groupby(["block", "line"], sort=True)["word"].apply(" ".join)
    return "\n".join(lines)


@dataclass
class OCRResult:
    text: str
    confidence: float                     # mean word confidence, 0-100
    source: str                           # "raw" or "preprocessed"
    image: np.ndarray                     # the image that produced `text`
    words: pd.DataFrame
    steps: list = field(default_factory=list)


def _run(img, psm, lang, source, steps):
    words = ocr_words(img, psm=psm, lang=lang)
    conf = float(words.conf.mean()) if not words.empty else 0.0
    return OCRResult(words_to_text(words), conf, source, img, words, steps)


def recognize(img, psm=3, lang="eng", strategy="select"):
    """Full recognition.

    strategy = "raw"          OCR the input as is
             = "preprocessed" OCR the adaptive-preprocessed image
             = "select"       run both, keep the higher mean confidence (default)
    """
    if strategy not in ("raw", "preprocessed", "select"):
        raise ValueError(strategy)
    raw = pre = None
    if strategy in ("raw", "select"):
        raw = _run(to_gray(img), psm, lang, "raw", [])
    if strategy in ("preprocessed", "select"):
        bw, steps = preprocess(img)
        pre = _run(bw, psm, lang, "preprocessed", steps)
    if strategy == "raw":
        return raw
    if strategy == "preprocessed":
        return pre
    return pre if pre.confidence > raw.confidence else raw


def draw_word_boxes(img, words, min_conf=60):
    """Green box = confident word, red box = below `min_conf`; confidence printed above."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for _, r in words.iterrows():
        colour = (0, 170, 0) if r.conf >= min_conf else (0, 0, 230)
        cv2.rectangle(vis, (r.x, r.y), (r.x + r.w, r.y + r.h), colour, 2)
        cv2.putText(vis, str(int(r.conf)), (r.x, max(r.y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1)
    return vis


def correct_orientation(img):
    """Use Tesseract OSD to undo 90/180/270-degree page rotation.
    Returns (upright_image, detected_rotation_degrees)."""
    # OSD is fragile on shadows/noise, so it runs on a cleaned binary copy
    clean = binarize(remove_shadow(cv2.medianBlur(to_gray(img), 3)))
    try:
        osd = pytesseract.image_to_osd(clean, output_type=Output.DICT)
    except pytesseract.TesseractError:     # too little text for OSD
        return img, 0
    r = int(osd.get("rotate", 0))
    if r == 0:
        return img, 0
    return rotate(img, -r), r
