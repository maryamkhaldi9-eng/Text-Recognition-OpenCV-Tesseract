# Text Recognition using OpenCV and Tesseract (OCR)

**Computer Vision course project 31 (Category 7: Miscellaneous)**

A complete OCR system that reads printed text from photos, scans and webcam frames. OpenCV prepares the image, and the
Tesseract 5 LSTM engine recognises the characters. The system then extracts fields (date, total) and classifies the
document type. It is evaluated on a synthetic test set with exact ground truth and on **real scanned receipts (ICDAR 2019 SROIE)**.

![System pipeline](docs/figures/fig_system_pipeline.png)

## Key results

| Experiment | Raw Tesseract | + OpenCV preprocessing | + confidence-guided selection (ours) |
|---|---|---|---|
| Synthetic degradations, 11 images: mean character accuracy | 79.2 % | 98.5 % | **98.7 %** |
| SROIE real receipts, 5,664 lines: mean line CER (lower is better) | 13.5 % | 19.2 % | **12.5 %** |
| SROIE: lines read exactly | 59.3 % | 46.5 % | **60.0 %** |
| SROIE: date extracted correctly (100 receipts) | **79 %** | 69 % | 77 % |
| SROIE: total extracted correctly (100 receipts) | **67 %** | 53 % | 61 % |

* **Damaged images** (shadow, noise, rotation, low resolution, faded print): adaptive preprocessing fixes most failures.
* **Clean real scans**: always preprocessing *hurts*. Choosing per line between the raw and preprocessed result by
  Tesseract's own word confidence gives the best result on both datasets.
* **Whole-receipt field extraction**: page-level confidence does not predict whether the few digits of a field are
  right, so raw is slightly better there. This is analysed in the report.

## Repository structure

```
├── README.md
├── requirements.txt
├── src/textrec/              # the OCR package (modular, commented)
│   ├── preprocess.py         # adaptive OpenCV preprocessing (rescale, shadow, denoise, CLAHE, sharpen, Otsu, deskew)
│   ├── recognize.py          # Tesseract wrappers, word boxes, OSD, confidence-guided selection
│   ├── regions.py            # morphological text-region detection, scene-sign isolation
│   ├── metrics.py            # CER, WER, Levenshtein, character-confusion alignment
│   ├── extract.py            # regex field extraction (receipt fields, SROIE date/total)
│   ├── classify.py           # TF-IDF + Logistic Regression document-type classifier
│   ├── synth.py              # deterministic synthetic test-set generator
│   └── sroie.py              # SROIE dataset loader
├── scripts/
│   ├── generate_synthetic.py # -> data/synthetic/
│   ├── evaluate_synthetic.py # Experiment 1 -> results/
│   ├── download_sroie.py     # fetch the real dataset -> data/sroie/
│   ├── evaluate_sroie.py     # Experiment 2 -> results/
│   ├── demo.py               # LIVE DEMO on new images / webcam
│   └── make_pipeline_diagram.py
├── notebooks/Text_Recognition_OCR.ipynb   # full walk-through, all cells executed with outputs
├── data/synthetic/  data/samples/          # generated test set, demo samples (data/sroie/ is downloaded)
├── results/                                # CSVs, JSON summaries and figures of both experiments
├── assets/fonts/                           # bundled fonts so the synthetic set is identical on every OS
└── docs/figures/                           # system diagram
```

## Setup

**1. Install the Tesseract program** (pytesseract is only a Python wrapper around it):

| OS | Command |
|---|---|
| Windows | Install from https://github.com/UB-Mannheim/tesseract/wiki (default path `C:\Program Files\Tesseract-OCR`) and tick *Additional language data* if you want French/German/Spanish. |
| Ubuntu / Debian | `sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-deu tesseract-ocr-spa` |
| macOS | `brew install tesseract tesseract-lang` |

Check it works: `tesseract --version` (we used **5.3.4**).
On Windows, if `tesseract` is not on PATH, add this line before using pytesseract:
`pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"`

**2. Install the Python packages** (Python 3.9+; we used 3.13 with OpenCV 5.0):
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
**Evaluation Dataset (100 receipts)**

The SROIE dataset subset used in our evaluation is available for download here:

[Download SROIE_100_receipts.zip](https://github.com/maryamkhaldi9-eng/Text-Recognition-OpenCV-Tesseract/releases)

Extract the dataset into `data/sroie/` before running the evaluation.

**3. Download the real dataset** (SROIE, 626 receipts, ~345 MB, needs `git`):
```bash
python scripts/download_sroie.py
```
This sparse-clones the dataset folder of https://github.com/zzzDavid/ICDAR-2019-SROIE into `data/sroie/`
(`img/*.jpg`, `box/*.csv` line annotations, `key/*.json` field labels).
Alternatively, download it from Kaggle (https://www.kaggle.com/datasets/urbikn/sroie-datasetv2) and put the
`img`, `box` and `key` folders in `data/sroie/`.

## Reproduce all results

```bash
python scripts/generate_synthetic.py           # 11 test images + ground truth  (seconds)
python scripts/evaluate_synthetic.py           # Experiment 1: table, accuracy chart, robustness curves (~30 s)
python scripts/evaluate_sroie.py --n 100       # Experiment 2: 100 real receipts (~10-20 min, uses all CPU cores)
jupyter notebook notebooks/Text_Recognition_OCR.ipynb   # full walk-through (Run All, ~1-2 min)
```
Outputs (already included in `results/`):

| File | Content |
|---|---|
| `synthetic_results.csv`, `synthetic_summary.json` | per-image CER/WER, raw vs preprocessed vs selected |
| `fig_synthetic_accuracy.png`, `fig_robustness_curves.png` | accuracy chart; CER vs noise / blur / rotation / scale |
| `sroie_lines.csv`, `sroie_pages.csv`, `sroie_summary.json` | every line and receipt result; summary metrics |
| `fig_sroie_cer.png`, `fig_char_confusion.png`, `fig_sroie_examples.png` | real-data metrics, character confusion matrix, success/failure examples |

The synthetic images are generated deterministically (seed 42, bundled fonts). Numbers can differ slightly with a
different Tesseract version, because the LSTM models are updated between releases.

## Live demo

```bash
python scripts/demo.py data/samples/receipt_unseen.jpg --psm 6     # a receipt not used in the evaluation
python scripts/demo.py data/samples/upside_down_page.png --osd     # rotated 180 deg: auto-corrected
python scripts/demo.py path/to/your_photo.jpg                      # any NEW image
python scripts/demo.py --webcam                                    # camera: SPACE = read text, Q = quit
```
For each input the demo prints the preprocessing steps, which result was kept (raw or preprocessed) and its
confidence, the text, the predicted document type and any date or total found. It also opens a window with word
boxes (green = confident, red = uncertain) and saves it to `results/demo/`.
Useful options: `--psm 6` for receipts and blocks, `--psm 7` for a single line, `--lang eng+fra`, `--no-gui`.

## Method in brief

1. **Measure, then fix only what is wrong.** Glyph height leads to rescaling to about 32 px. Uneven background leads to division
   by an estimated background. A noise estimate (Immerkaer) triggers median and non-local-means filtering. Low contrast triggers CLAHE, and blur triggers an unsharp mask.
   Every image is then Otsu-binarised and cleaned of specks, and deskewed using the long edge of `minAreaRect` around text lines.
2. **Recognise** with Tesseract 5 (LSTM, `--oem 3`), with the page segmentation mode chosen by layout (3 page, 6 block, 7 line).
3. **Confidence-guided selection.** Recognise both the raw and the preprocessed image and keep the result with the higher
   mean word confidence.
4. **Downstream:** regex extraction of the date and total, morphological text-region detection, OSD rotation fix, and a
   TF-IDF (word and character n-grams) + Logistic Regression document-type classifier.

## Acknowledgements and sources

* Tesseract OCR: R. Smith, "An Overview of the Tesseract OCR Engine," ICDAR 2007. https://github.com/tesseract-ocr/tesseract
* OpenCV: https://opencv.org
* SROIE dataset: Z. Huang et al., "ICDAR2019 Competition on Scanned Receipt OCR and Information Extraction," ICDAR 2019.
  Copy used: https://github.com/zzzDavid/ICDAR-2019-SROIE (MIT licence).
* Techniques in notebook Section 13 follow the course's related link *Python OCR Tutorial: Tesseract, Pytesseract, and
  OpenCV* (https://nanonets.com/blog/ocr-with-tesseract/). The classifier follows the course's related link *Text
  Classification: All Tips and Tricks from 5 Kaggle Competitions* (neptune.ai). The code in this repository was
  written for this project.
* Fonts: DejaVu (Bitstream Vera licence) and Liberation (SIL OFL); licences are in `assets/fonts/`.

## Team

| Member | Assigned code responsibilities | Main files |
|---|---|---|
| Lyan Alsomait | Synthetic dataset generation, data preparation, and baseline OCR | `synth.py`, `sroie.py` |
| Lamar Albusaei | Adaptive image preprocessing and confidence-guided OCR selection | `preprocess.py`, `recognize.py` |
| Rasma Al Alharith | Performance evaluation, CER/WER, robustness testing, and results visualization | `metrics.py`, `evaluate_synthetic.py`, `evaluate_sroie.py` |
| Maryam Alkhaldi | Text region detection, structured information extraction, and document classification | `regions.py`, `extract.py`, `classify.py` |

Shared responsibilities: live demo (`demo.py`), system integration, and testing.

Licence: MIT (see `LICENSE`).
