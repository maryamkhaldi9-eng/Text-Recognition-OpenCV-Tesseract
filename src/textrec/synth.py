"""
Synthetic test set with exact ground truth.

Printed text is rendered with real fonts (bundled in assets/fonts, so results are
the same on Windows, macOS and Linux), then degraded the way phone cameras and
scanners degrade documents. Because the true text is known exactly, OCR accuracy
can be measured without manual labelling. Generation is deterministic (seed 42).
"""
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .preprocess import rotate

FONT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "assets", "fonts")
FONTS = {
    "sans": "DejaVuSans.ttf",
    "serif": "DejaVuSerif.ttf",
    "mono": "DejaVuSansMono.ttf",
    "lib": "LiberationSans-Regular.ttf",
    "bold": "DejaVuSans-Bold.ttf",
}

DOC_TEXT = [
    "Optical Character Recognition converts images",
    "of typed or printed text into machine-encoded",
    "text. OpenCV prepares the image and Tesseract",
    "recognises the characters using an LSTM network.",
    "Accuracy depends heavily on image quality.",
]
RECEIPT_TEXT = [
    "CITY MART SUPERSTORE",
    "Invoice No: INV-20481",
    "Date: 27/11/2026  Time: 16:42",
    "Milk 1L            2 x 280.00",
    "Bread                  150.00",
    "Eggs (12)              420.00",
    "Subtotal              1130.00",
    "GST 18%                203.40",
    "TOTAL                 1333.40",
    "Thank you for shopping!",
]
SIGN_TEXT = ["NO PARKING", "TOW AWAY ZONE"]


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, FONTS[name]), size)


def render_text(lines, font_name="sans", size=34, pad=40, line_gap=14, bg=255, fg=0, width=None):
    """Draw lines of text on a plain page; returns a BGR image."""
    f = font(font_name, size)
    w = width or max(f.getbbox(l)[2] for l in lines) + 2 * pad
    h = pad * 2 + len(lines) * (size + line_gap)
    img = Image.new("L", (w, h), bg)
    d = ImageDraw.Draw(img)
    y = pad
    for line in lines:
        d.text((pad, y), line, font=f, fill=fg)
        y += size + line_gap
    return cv2.cvtColor(np.array(img), cv2.COLOR_GRAY2BGR)


# --------------------------------------------------------------------------- degradations
def add_noise(img, sigma=35):
    """Additive Gaussian noise N(0, sigma^2)."""
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.04):
    """Set `amount` of the pixels to pure white or black."""
    out = img.copy()
    h, w = out.shape[:2]
    n = int(amount * h * w)
    ys, xs = np.random.randint(0, h, n), np.random.randint(0, w, n)
    out[ys[: n // 2], xs[: n // 2]] = 255
    out[ys[n // 2:], xs[n // 2:]] = 0
    return out


def add_shadow(img):
    """Uneven illumination: dark-to-light gradient plus a soft shadow blob."""
    h, w = img.shape[:2]
    X, Y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    light = 0.30 + 0.70 * X
    light *= 1 - 0.45 * np.exp(-(((X - .7) ** 2) / .02 + ((Y - .6) ** 2) / .05))
    return np.clip(img.astype(np.float32) * light[..., None], 0, 255).astype(np.uint8)


def low_contrast(img):
    """Compress intensities: text ~140, paper ~178."""
    return (img.astype(np.float32) * 0.15 + 140).astype(np.uint8)


def low_res(img, f=0.38):
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


def make_sign():
    """Scene text: white lettering on a red sign over a textured background."""
    bg = np.random.randint(60, 140, (520, 900, 3), np.uint8)
    bg = cv2.GaussianBlur(bg, (15, 15), 0)
    cv2.rectangle(bg, (150, 130), (770, 390), (30, 30, 200), -1)
    cv2.rectangle(bg, (165, 145), (755, 375), (255, 255, 255), 6)
    sign = Image.fromarray(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(sign)
    d.text((215, 175), "NO PARKING", font=font("bold", 66), fill=(255, 255, 255))
    d.text((232, 280), "TOW AWAY ZONE", font=font("bold", 48), fill=(255, 255, 255))
    return cv2.cvtColor(np.array(sign), cv2.COLOR_RGB2BGR)


def build_dataset(seed=42):
    """Return {name: (image, ground_truth_lines)}. The random calls happen in a
    fixed order, so the same seed always gives byte-identical images."""
    np.random.seed(seed)
    clean = render_text(DOC_TEXT, "sans", 34)
    ds = {
        "01_clean_document": (clean, DOC_TEXT),
        "02_serif_font": (render_text(DOC_TEXT, "serif", 34), DOC_TEXT),
        "03_gaussian_noise": (add_noise(clean, 45), DOC_TEXT),
        "04_salt_pepper": (add_salt_pepper(clean, 0.05), DOC_TEXT),
        "05_heavy_blur": (cv2.GaussianBlur(clean, (15, 15), 4.0), DOC_TEXT),
        "06_skewed_7deg": (rotate(clean, 7), DOC_TEXT),
        "07_uneven_shadow": (add_shadow(clean), DOC_TEXT),
        "08_low_contrast_noisy": (add_noise(low_contrast(clean), 12), DOC_TEXT),
        "09_low_resolution": (low_res(clean, 0.22), DOC_TEXT),
        "10_receipt": (add_noise(rotate(render_text(RECEIPT_TEXT, "mono", 28), -3), 18), RECEIPT_TEXT),
    }
    ds["11_scene_sign"] = (make_sign(), SIGN_TEXT)
    return ds


def save_dataset(ds, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, (img, gt) in ds.items():
        cv2.imwrite(os.path.join(out_dir, f"{name}.png"), img)
        with open(os.path.join(out_dir, f"{name}.gt.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(gt))


def load_dataset(folder):
    """Read a saved dataset folder back as {name: (image, ground_truth_lines)}."""
    ds = {}
    for f in sorted(os.listdir(folder)):
        if f.endswith(".png"):
            name = f[:-4]
            gt_path = os.path.join(folder, name + ".gt.txt")
            if os.path.exists(gt_path):
                ds[name] = (cv2.imread(os.path.join(folder, f)),
                            open(gt_path, encoding="utf-8").read().splitlines())
    return ds
