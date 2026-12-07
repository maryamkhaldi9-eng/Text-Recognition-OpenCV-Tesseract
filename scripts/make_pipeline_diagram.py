#!/usr/bin/env python3
"""Draws docs/figures/fig_system_pipeline.png (system diagram used in the report and slides).
    python scripts/make_pipeline_diagram.py
"""
import os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig, ax = plt.subplots(figsize=(14, 6.2)); ax.set_xlim(0, 14); ax.set_ylim(0, 6.6); ax.axis('off')
C = dict(io='#e8eef9', pre='#dff1e6', ocr='#fdf1d8', out='#f3e6f7', edge='#33415c')
def box(x, y, w, h, text, col, fs=9.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04,rounding_size=0.12', fc=col, ec=C['edge'], lw=1.2))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs, weight='bold' if bold else 'normal', wrap=True)
def arrow(x1, y1, x2, y2, label=None):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle='-|>', color=C['edge'], lw=1.4))
    if label: ax.text((x1+x2)/2, (y1+y2)/2 + .12, label, ha='center', fontsize=8, color='#555')
# input
box(0.2, 2.7, 1.6, 0.9, 'Input image\n(photo, scan,\nwebcam frame)', C['io'], bold=True)
arrow(1.8, 3.15, 2.3, 3.15)
# preprocessing block
ax.add_patch(FancyBboxPatch((2.3, 0.35), 5.0, 5.55, boxstyle='round,pad=0.05,rounding_size=0.2', fc='#f6fbf8', ec='#6aa57f', lw=1.2, ls='--'))
ax.text(4.8, 5.6, 'Adaptive OpenCV preprocessing (measure → fix only if needed)', ha='center', fontsize=9.5, weight='bold', color='#2d6b45')
steps = [('Grayscale + noise estimate', 'always'), ('Rescale glyphs to ~32 px', 'median glyph height'),
         ('Shadow removal  I / B', 'background std > 12'), ('Denoise: median + NL-means', 'noise σ > 3'),
         ('CLAHE contrast', 'range < 120'), ('Unsharp mask', 'Laplacian var < 300'),
         ('Otsu binarise + speck removal', 'always'), ('Deskew (minAreaRect)', '|angle| > 0.3°')]
y = 4.95
for s, cond in steps:
    box(2.5, y, 2.9, 0.47, s, C['pre'], fs=8.6)
    ax.text(5.5, y + .235, cond, va='center', fontsize=8, color='#2d6b45', style='italic')
    if y < 4.9: pass
    y -= 0.6
for k in range(len(steps) - 1):
    yy = 4.95 - k * 0.6
    arrow(3.95, yy, 3.95, yy - 0.13)
# OCR
box(7.9, 3.75, 2.2, 0.85, 'Tesseract LSTM\non RAW image', C['ocr'], bold=True)
box(7.9, 1.75, 2.2, 0.85, 'Tesseract LSTM\non PREPROCESSED', C['ocr'], bold=True)
arrow(1.0, 3.6, 1.0, 6.35); ax.plot([1.0, 9.0], [6.35, 6.35], color=C['edge'], lw=1.4); arrow(9.0, 6.35, 9.0, 4.6); ax.text(5.0, 6.45, 'raw image (unchanged)', ha='center', fontsize=8, color='#555')
arrow(5.4, 0.62, 7.6, 0.62); ax.plot([7.6, 9.0], [0.62, 0.62], color=C['edge'], lw=1.4); arrow(9.0, 0.62, 9.0, 1.75)
box(10.6, 2.75, 1.6, 0.95, 'Confidence-\nguided\nselection', '#ffe1c2', bold=True)
arrow(10.1, 4.17, 10.6, 3.45); arrow(10.1, 2.17, 10.6, 3.0); ax.text(10.55, 4.05, 'conf', fontsize=8, color='#555'); ax.text(10.55, 2.25, 'conf', fontsize=8, color='#555')
ax.text(11.4, 2.45, 'keep higher mean\nword confidence', ha='center', fontsize=7.8, color='#7a4a12')
# outputs
outs = [(5.0, 'Text + word boxes\n+ confidences'), (3.75, 'Field extraction\n(date, total: regex)'),
        (2.5, 'Document type\n(TF-IDF + LogReg)'), (1.25, 'Evaluation\nCER / WER')]
for yy, t in outs:
    box(12.55, yy, 1.35, 0.85, t, C['out'], fs=7.8)
    arrow(12.2, 3.22, 12.55, yy + .42)
ax.text(9.0, 3.17, 'PSM 3 page · 6 block · 7 line', ha='center', fontsize=8, color='#7a5a12')
plt.tight_layout(); plt.savefig('docs/figures/fig_system_pipeline.png', dpi=170, bbox_inches='tight')
