"""
Evaluation metrics.

    CER = (S + D + I) / N_chars      (Levenshtein distance on characters)
    WER = (S + D + I) / N_words      (Levenshtein distance on word sequences)
where S, D, I are the substitutions, deletions and insertions needed to turn the
prediction into the ground truth. Character accuracy = 1 - CER (clipped at 0).
"""
import re
from collections import Counter


def normalise(text, case_insensitive=False):
    """Collapse all whitespace to single spaces; optionally upper-case."""
    t = re.sub(r"\s+", " ", text).strip()
    return t.upper() if case_insensitive else t


def levenshtein(a, b):
    """Edit distance between two sequences (strings or lists), O(len(a)*len(b))."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,              # deletion
                           cur[j - 1] + 1,           # insertion
                           prev[j - 1] + (ca != cb)))  # substitution / match
        prev = cur
    return prev[-1]


def cer(pred, gt, case_insensitive=False):
    p, g = normalise(pred, case_insensitive), normalise(gt, case_insensitive)
    return levenshtein(p, g) / max(len(g), 1)


def wer(pred, gt, case_insensitive=False):
    p, g = normalise(pred, case_insensitive).split(), normalise(gt, case_insensitive).split()
    return levenshtein(p, g) / max(len(g), 1)


def char_confusions(pred, gt, case_insensitive=True):
    """Align prediction to ground truth and count (true_char -> predicted_char)
    substitutions; deletions are recorded as (c -> '') and insertions as ('' -> c).
    Used for the character confusion analysis."""
    p, g = normalise(pred, case_insensitive), normalise(gt, case_insensitive)
    n, m = len(g), len(p)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (g[i - 1] != p[j - 1]))
    counts, i, j = Counter(), n, m
    while i > 0 or j > 0:                          # backtrace the optimal alignment
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (g[i - 1] != p[j - 1]):
            if g[i - 1] != p[j - 1]:
                counts[(g[i - 1], p[j - 1])] += 1
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            counts[(g[i - 1], "")] += 1
            i -= 1
        else:
            counts[("", p[j - 1])] += 1
            j -= 1
    return counts
