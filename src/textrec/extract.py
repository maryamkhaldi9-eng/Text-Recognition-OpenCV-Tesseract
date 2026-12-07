"""
Structured information extraction from OCR text with regular expressions.

extract_fields():        the synthetic receipt (invoice no, date, time, subtotal, tax, total)
extract_date(), extract_total(): SROIE-style real receipts, compared with the
                         dataset's key-information labels.
"""
import re

FIELD_PATTERNS = {
    "invoice_no": r"Invoice\s*No[:.]?\s*([A-Z]{2,4}-?\d+)",
    "date": r"(\d{2}/\d{2}/\d{4})",
    "time": r"Time[:.]?\s*(\d{1,2}:\d{2})",
    "subtotal": r"Subtotal\s+([\d,]+\.\d{2})",
    "tax": r"GST\s*\d+%?\s+([\d,]+\.\d{2})",
    "total": r"TOTAL\s+([\d,]+\.\d{2})",
}


def extract_fields(text, patterns=FIELD_PATTERNS):
    """Return {field: value or None}."""
    out = {}
    for k, p in patterns.items():
        m = re.search(p, text)
        out[k] = m.group(1) if m else None
    return out


def receipt_is_consistent(fields):
    """Sanity check: subtotal + tax == total (to the cent)."""
    try:
        return abs(float(fields["subtotal"]) + float(fields["tax"]) - float(fields["total"])) < 0.01
    except (TypeError, ValueError, KeyError):
        return None


# --------------------------------------------------------------------------- SROIE receipts
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}

_DATE_PATTERNS = [
    r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b",                 # 25/12/2018, 25-12-18, 25.12.2018
    r"\b(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})\b",                    # 2018-12-25
    r"\b(\d{1,2})\s*[-/ ]?\s*([A-Z]{3})[A-Z]*\s*[-/ ]?\s*(\d{2,4})\b",  # 25 DEC 2018, 25-Dec-18
]


def _norm_date(d, m, y):
    """-> (day, month, 4-digit year) or None if implausible."""
    try:
        d, y = int(d), int(y)
        m = MONTHS.get(str(m).upper()[:3]) if not str(m).isdigit() else int(m)
    except (TypeError, ValueError):
        return None
    if m is None:
        return None
    if y < 100:
        y += 2000
    if 1 <= d <= 31 and 1 <= m <= 12 and 1990 <= y <= 2035:
        return (d, m, y)
    return None


def extract_date(text):
    """First plausible date in the text, normalised to (day, month, year)."""
    t = text.upper()
    for i, p in enumerate(_DATE_PATTERNS):
        for m in re.finditer(p, t):
            a, b, c = m.groups()
            nd = _norm_date(c, b, a) if i == 1 else _norm_date(a, b, c)
            if nd:
                return nd
    return None


def normalise_label_date(label):
    """The dataset's date label -> (day, month, year), same format as extract_date()."""
    return extract_date(label or "")


# amount like 1,333.40 / 9.20 / "28 .05" (OCR sometimes inserts a space before the point)
_AMOUNT = r"(\d{1,3}(?:,\d{3})*\s?\.\s?\d{2}|\d+\s?\.\s?\d{2})"


def _to_float(a):
    return float(re.sub(r"[,\s]", "", a))


def extract_total(text):
    """Receipt total: the largest amount on a line that mentions TOTAL (but not
    SUBTOTAL/TOTAL QTY/ITEMS), falling back to the largest amount on the receipt.
    Returned as a string with two decimals, e.g. '9.00'."""
    best = None
    for line in text.upper().splitlines():
        if "TOTAL" in line and not re.search(r"SUB\s*TOTAL|TOTAL\s*(QTY|QUANTITY|ITEM)", line):
            for a in re.findall(_AMOUNT, line):
                v = _to_float(a)
                best = v if best is None else max(best, v)
    if best is None:
        amounts = [_to_float(a) for a in re.findall(_AMOUNT, text)]
        best = max(amounts) if amounts else None
    return f"{best:.2f}" if best is not None else None


def normalise_label_total(label):
    """'RM28.05' / '$9.20' / '1,234.50' -> '28.05' / '9.20' / '1234.50'."""
    try:
        return f"{float(re.sub(r'[^0-9.]', '', str(label))):.2f}"
    except ValueError:
        return None
