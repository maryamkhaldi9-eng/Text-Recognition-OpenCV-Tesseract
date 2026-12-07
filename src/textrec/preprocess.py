"""
Adaptive OpenCV preprocessing for OCR.

Tesseract reads best when text is dark on a clean white background, upright,
and roughly 25-35 px tall. Each function below fixes one problem. `preprocess()`
measures the image first and applies a step only when the measurement says it
is needed, so clean images are left almost untouched.

Decision rules (thresholds were tuned on the synthetic test set, see report):
    rescale        always measured: median glyph height -> ~32 px
    shadow removal background brightness std > 12
    denoise        Laplacian noise estimate > 3, or > 1 % impulse pixels
    CLAHE          5-95 percentile intensity range < 120
    sharpen        variance of Laplacian < 300
    binarise       always (Otsu)
    speck removal  always (components < 6 px)
    deskew         |estimated angle| > 0.3 degrees
"""
import cv2
import numpy as np


# --------------------------------------------------------------------------- basic helpers
def to_gray(img):
    """BGR or gray -> single-channel uint8 copy."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()


def rotate(img, angle, border=255):
    """Rotate about the centre by `angle` degrees (positive = counter-clockwise),
    enlarging the canvas so no corner is cut off. New area is filled with `border`."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += new_w / 2 - w / 2          # shift so the result stays centred
    M[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, M, (new_w, new_h), borderValue=(border,) * 3)


# --------------------------------------------------------------------------- individual steps
def rescale(gray, target_h=32):
    """Resize so the median character height is about `target_h` pixels.

    Character height is estimated from connected components of an Otsu mask;
    components that are tiny (noise) or huge (lines, borders) are ignored.
    Returns (image, scale_factor)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    heights = heights[(heights > 4) & (heights < gray.shape[0] / 3)]
    if len(heights) == 0:
        return gray, 1.0
    f = float(np.clip(target_h / np.median(heights), 0.5, 4.0))
    if abs(f - 1) < 0.15:                 # close enough: avoid needless resampling
        return gray, 1.0
    return cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC), f


def estimate_background(gray):
    """Paper background: dilation erases dark text, a large median smooths the rest."""
    return cv2.medianBlur(cv2.dilate(gray, np.ones((7, 7), np.uint8)), 31)


def remove_shadow(gray):
    """Divide by the estimated background -> uniform illumination (I / B * 255)."""
    bg = estimate_background(gray)
    return cv2.normalize(cv2.divide(gray, bg, scale=255), None, 0, 255, cv2.NORM_MINMAX)


def noise_level(gray):
    """Return 0 for a clean image, otherwise an approximate noise sigma.

    Gaussian noise: Immerkaer's fast estimator, made robust with the median
    (sigma ~ 1.4826 * median|L| * sqrt(pi/2) / 6, L = Laplacian-difference mask).
    Impulse noise: share of pixels that differ from their 3x3 median by > 100."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(gray.astype(np.float32), -1, k))
    sigma = np.median(r) * np.sqrt(np.pi / 2) / 6 * 1.4826
    impulse = np.mean(np.abs(gray.astype(np.int16) - cv2.medianBlur(gray, 3)) > 100)
    if sigma > 3 or impulse > 0.01:
        return max(sigma, 20.0 if impulse > 0.01 else 0.0)
    return 0.0


def denoise(gray, strength=10):
    """3x3 median (removes salt & pepper) followed by non-local means (Gaussian noise)."""
    med = cv2.medianBlur(gray, 3)
    return cv2.fastNlMeansDenoising(med, None, h=strength, templateWindowSize=7, searchWindowSize=21)


def apply_clahe(gray):
    """Contrast Limited Adaptive Histogram Equalisation for faded text."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def sharpen(gray):
    """Unsharp mask: 1.8 * I - 0.8 * GaussianBlur(I)."""
    return cv2.addWeighted(gray, 1.8, cv2.GaussianBlur(gray, (0, 0), 3), -0.8, 0)


def binarize(gray, method="otsu"):
    """Otsu (global) or adaptive Gaussian threshold. Always returns dark text on white."""
    if method == "otsu":
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    if np.mean(bw) < 127:                 # mostly black -> polarity is inverted
        bw = 255 - bw
    return bw


def clean_specks(bw, min_area=6):
    """Remove ink components smaller than `min_area` pixels (left-over noise)."""
    inv = 255 - bw
    _, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    keep = np.where(stats[:, cv2.CC_STAT_AREA] >= min_area)[0]
    keep = keep[keep != 0]                # label 0 is the background
    return 255 - (np.isin(labels, keep).astype(np.uint8) * 255)


def estimate_skew(bw):
    """Estimate the text-line angle (degrees) of a binary page.

    Words are merged into line blobs with a wide dilation; for each long blob the
    minimum-area rectangle is found and the direction of its LONG edge is used.
    (Using the long edge instead of the raw minAreaRect angle makes the result
    independent of OpenCV's angle convention, which changed in OpenCV 4.5.)"""
    inv = 255 - bw
    lines = cv2.dilate(inv, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles = []
    for c in contours:
        rect = cv2.minAreaRect(c)
        if max(rect[1]) < 80:             # ignore short blobs (single words, specks)
            continue
        pts = cv2.boxPoints(rect)
        edges = [pts[(i + 1) % 4] - pts[i] for i in range(2)]
        dx, dy = max(edges, key=lambda e: np.hypot(*e))
        a = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90     # -> (-90, 90]
        if abs(a) <= 45:
            angles.append(a)
    return float(np.median(angles)) if angles else 0.0


# --------------------------------------------------------------------------- full pipeline
def preprocess(img, return_steps=True):
    """Adaptive pipeline. Returns (binary_image, list_of_applied_steps)."""
    steps = []
    g = to_gray(img)
    noisy = noise_level(g)                # measured on ORIGINAL pixels: resizing hides noise
    g, f = rescale(g)
    steps.append(f"rescale x{f:.2f}")

    if np.std(estimate_background(g)) > 12:
        g = remove_shadow(g)
        steps.append("shadow removal")
    if noisy:
        h = 25 if noisy > 15 else 10      # filter strength follows the noise level
        g = denoise(g, strength=h)
        steps.append(f"denoise (h={h})")
    if np.percentile(g, 95) - np.percentile(g, 5) < 120:
        g = apply_clahe(g)
        steps.append("CLAHE")
    if cv2.Laplacian(g, cv2.CV_64F).var() < 300:
        g = sharpen(g)
        steps.append("sharpen")

    bw = binarize(g, "otsu")
    steps.append("Otsu binarise")
    bw = clean_specks(bw)
    steps.append("speck removal")

    angle = estimate_skew(bw)
    if abs(angle) > 0.3:
        bw = rotate(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR), angle)[..., 0]
        bw = binarize(bw)
        steps.append(f"deskew {angle:+.1f} deg")
    return (bw, steps) if return_steps else bw
