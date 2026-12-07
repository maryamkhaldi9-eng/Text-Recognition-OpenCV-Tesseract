"""
Locating text before recognising it.

detect_text_regions(): classical morphological text localisation for documents,
posters and forms (no deep network needed):
    morphological gradient -> Otsu -> remove long ruled lines / frames
    -> horizontal closing (joins characters into lines) -> contours
    -> geometric filtering -> drop boxes that enclose other boxes.

isolate_sign_text(): scene-text helper for a coloured sign: segment the sign in
HSV, keep the bright text pixels inside it and invert to dark-on-white.
"""
import cv2
import numpy as np

from .preprocess import to_gray, binarize
from .recognize import ocr_text


def detect_text_regions(img, min_w=40, min_h=10, close_width=31, line_len=80):
    """Return (sorted list of (x, y, w, h) text-line boxes, edge mask, merged mask)."""
    g = to_gray(img)
    grad = cv2.morphologyEx(g, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Long straight lines (table rules, frames) are not text: find them with
    # directional openings and subtract them before merging characters into lines.
    h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)))
    v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len)))
    bw = cv2.subtract(bw, cv2.dilate(h_lines | v_lines, np.ones((3, 3), np.uint8)))

    connected = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (close_width, 1)))
    contours, _ = cv2.findContours(connected, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    cand = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        fill = cv2.countNonZero(bw[y:y + h, x:x + w]) / float(w * h)
        if w >= min_w and h >= min_h and w > h and h < g.shape[0] / 4 and 0.15 < fill < 0.95:
            cand.append((x, y, w, h))

    def inside(a, b):                    # is box a inside box b (2 px tolerance)?
        return (a != b and a[0] >= b[0] - 2 and a[1] >= b[1] - 2
                and a[0] + a[2] <= b[0] + b[2] + 2 and a[1] + a[3] <= b[1] + b[3] + 2)

    boxes = sorted(set(b for b in cand if not any(inside(o, b) for o in cand)))
    return sorted(boxes, key=lambda b: (b[1] // 20, b[0])), bw, connected


def ocr_regions(img, boxes, pad=6, scale=1.5):
    """Recognise each detected line separately (PSM 7 = single text line)."""
    out = []
    for (x, y, w, h) in boxes:
        crop = img[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        crop = binarize(cv2.resize(to_gray(crop), None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        out.append(ocr_text(crop, psm=7).strip())
    return out


def isolate_sign_text(img, inset=15, pad=20):
    """Red sign with white lettering -> dark text on white, ready for Tesseract.
    Returns (text_image, sign_bounding_box, red_mask)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = (cv2.inRange(hsv, (0, 120, 80), (10, 255, 255))          # red wraps around hue 0
           | cv2.inRange(hsv, (170, 120, 80), (180, 255, 255)))
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    roi = img[y + inset:y + h - inset, x + inset:x + w - inset]
    white = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (0, 0, 200), (180, 60, 255))
    text_img = cv2.copyMakeBorder(255 - white, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    return text_img, (x, y, w, h), red
