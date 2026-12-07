"""textrec: text recognition with OpenCV preprocessing and Tesseract OCR (CV Project 31)."""
from .preprocess import preprocess, to_gray, binarize, remove_shadow, estimate_skew, rotate
from .recognize import ocr_text, ocr_words, recognize, draw_word_boxes, correct_orientation, OCRResult
from .metrics import cer, wer, levenshtein, normalise, char_confusions

__all__ = [
    "preprocess", "to_gray", "binarize", "remove_shadow", "estimate_skew", "rotate",
    "ocr_text", "ocr_words", "recognize", "draw_word_boxes", "correct_orientation", "OCRResult",
    "cer", "wer", "levenshtein", "normalise", "char_confusions",
]
