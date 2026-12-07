# Project 31 - Presentation script and speaker notes

Timing target: 12-14 minutes + 5 minutes Q&A. Every member presents one part and must be ready to answer questions on ANY part.

## Slide 1: Text Recognition using OpenCV and Tesseract
**All members**

Speaker 1 opens. Introduce the team in one sentence each (name and the part you built). Then: "Our project reads printed text from photos and scans. The main question is when image preprocessing actually helps the OCR engine, and when it hurts." Keep this under 30 seconds.

## Slide 2: Text is everywhere in images, and real photos break OCR
**Speaker 1**

Speaker 1. Motivation: most documents we meet are images. Tesseract is the standard open-source engine because it runs offline on a laptop, but its accuracy depends heavily on image quality. A phone photo is not a scanner image. Our goal was to make Tesseract reliable on such images using classical computer vision only, so no GPU and no training. (About 1 minute.)

## Slide 3: Four questions we set out to answer
**Speaker 1**

Speaker 1. Read the four questions; the rest of the talk answers them in order. Mention that question 2 has a surprising answer: preprocessing can make things worse. Then name the contributions, and point out the second one, confidence-guided selection, which is our own idea. Hand over to Speaker 2 after the related-work slide.

## Slide 4: What exists, and the gap we address
**Speaker 1**

Speaker 1, brief (about 1 minute). Deep models are more accurate on hard text but need data and GPUs. Classical filters are cheap, but tutorials apply all of them to every image. Nobody tells you when preprocessing helps. That is the gap we address. Hand over: "Speaker 2 will show our method."

## Slide 5: Two paths into Tesseract, then keep the more confident result
**Speaker 2**

Speaker 2. Walk the diagram left to right. The input goes two ways. Top: straight to Tesseract. Middle: our adaptive preprocessing, eight steps, each with a trigger condition shown in green italics, so a step runs only if the measurement says it is needed. Both versions are read by Tesseract's LSTM, and confidence-guided selection keeps the more confident one. The output feeds the text with word boxes, field extraction with regex, a document-type classifier, and our evaluation. Page segmentation mode is chosen by layout: 3 page, 6 block, 7 line.

## Slide 6: Measure the image, fix only what is wrong
**Speaker 2**

Speaker 2. The figure shows a page with shadow, noise and a 5-degree tilt. Top right: plain Otsu thresholding fails because half the page is dark. Background division fixes the light: dilation erases the thin dark text, a big median gives the paper's brightness, and dividing by it makes the paper uniform. We measure noise on the original pixels, because resizing hides noise. Otsu picks the threshold that best separates ink from paper. For deskew we use the long edge of the rectangle around each text line. We first used OpenCV's angle directly, and it rotated upright pages by 90 degrees because OpenCV changed its angle convention. Be ready to explain any formula.

## Slide 7: Confidence-guided selection
**Speaker 2**

Speaker 2. This is our own idea. Preprocessing is a trade-off: it removes shadows and noise, but resizing and thresholding also remove detail. Tesseract gives a confidence for every word, so we run it twice and keep the reading with the higher average confidence. It needs no labels, so it works on any new image, and it costs only a second pass. Hand over to Speaker 3 for data and results.

## Slide 8: Two test sets: controlled damage, and real receipts
**Speaker 3**

Speaker 3. Two datasets, for two reasons. Synthetic images give exact ground truth and let us control each kind of damage. Real receipts tell us whether it works outside the lab. SROIE comes from the ICDAR 2019 competition; we download it from a public GitHub copy with one script. Important for Q and A: we tuned our rules on 15 separate receipts, never on the 100 test receipts. CER is edit distance divided by the number of true characters, and it is case-insensitive for SROIE because its labels are upper-case.

## Slide 9: Preprocessing fixes almost every damaged image
**Speaker 3**

Speaker 3. Grey is raw Tesseract, blue is after our preprocessing. Average character accuracy went from 79.2 to 98.5 percent. Each big jump matches a specific defect we measured: the shadow defeats Tesseract's single threshold; faded contrast gives no threshold at all; tiny letters are below the size the network was trained on. The one failure is heavy blur: sharpening raises contrast but cannot recreate detail that is gone. This is a limitation, not a bug.

## Slide 10: Raw OCR falls off a cliff; preprocessing moves the cliff
**Speaker 3**

Speaker 3. Here each damage gets stronger from left to right in every panel. Raw Tesseract (grey) does not degrade slowly: it works, then suddenly reads nothing. That is because if the layout step does not find text lines, the recogniser never runs. Preprocessing keeps the blue line flat across these ranges. Blur is different: both lines rise together, which tells us blur destroys information. Note for Q and A: 6 degrees failed but 7 degrees worked in the earlier test; Tesseract's own tolerance is inconsistent, which is why we deskew explicitly.

## Slide 11: On clean real scans, always preprocessing hurts
**Speaker 3**

Speaker 3. This is the key finding. On real receipts the result flips: these scans are already flat and evenly lit, and resizing plus thresholding breaks the thin strokes of thermal and dot-matrix print. So always preprocessing makes error worse, 13.5 to 19.2 percent. Our selection is best for reading lines: 12.5 percent CER and 60 percent of lines perfect. It chose the preprocessed version for 30 percent of lines, the faded ones. Be honest about the last two columns: for whole-receipt date and total, raw was slightly better, because one confidence for a whole page of 50 words does not notice a few wrong digits. Even an ideal chooser would only reach 82 and 70 percent, so most of those errors are misreads in both versions.

## Slide 12: Where it still fails, and why
**Speaker 4**

Speaker 4. Left: a confusion matrix of the most common character swaps on real receipts. Most errors are look-alike glyphs: zero and O, period and comma, one and I. Period-to-comma matters because it changes money amounts. Lines containing digits are worse than letter-only lines, because Tesseract's language model helps with words but not with numbers. Right: real examples. Top lines are read perfectly; one number was fixed by our selection; the bottom three are failures: dot-matrix print, where the dots never join into strokes, and a smudged date. Fixing these would need a closing filter tuned to the dot spacing, or fine-tuning Tesseract.

## Slide 13: From text to useful output
**Speaker 4**

Speaker 4. Besides reading text, the system finds where text is: morphological gradient, remove ruled lines, then join characters into lines; all five lines are found, even inside the frame. Tesseract's orientation detection fixes sideways and upside-down pages. Regular expressions extract dates and totals. A small classifier, following the course's Kaggle text-classification link, labels the document type; character n-grams make it robust to OCR spelling errors. We also covered everything in the course's Nanonets tutorial link: whitelists, digits only, template matching, multiple languages. Hand over to Speaker 5 for the live demo.

## Slide 14: Reading text from new images, live
**Speaker 5**

Speaker 5. Switch to the laptop now. Before the session: install everything, run each command once, open a terminal in the repository folder, and keep a short backup screen recording of steps 1 to 4 in case of a technical failure. Live steps: (1) ask someone to hold up a printed page, take a phone photo, copy it to the laptop and run demo.py on it; explain the green and red boxes (confident and uncertain words) and the line saying whether the raw or preprocessed reading was kept. (2) Webcam, press SPACE. (3) data/samples/upside_down_page.png with --osd. (4) data/samples/receipt_unseen.jpg with --psm 6: date and total are printed. This receipt actually shows a misread total (9.60 instead of 9.00), a real failure to point out. (5) Show a blurry photo and explain why it fails. Aim for 3 to 4 minutes.

## Slide 15: Preprocessing must be conditional, and verified
**Speaker 5**

Speaker 5. Answer the four questions from the start, one line each. Main lesson: measure the image, fix only what is wrong, and let the recogniser's confidence decide. Future work follows directly from our failures: field-level selection targets the date and total gap; the dot-matrix fix and post-correction target the top confusions we found. Then invite questions.

## Slide 16: Questions?
**All members**

All members answer; anyone may be asked about any part. Likely questions and short answers. Why not deep learning? Tesseract runs offline on a CPU without training data, and our point is when preprocessing helps. Why does preprocessing hurt on SROIE? Resizing and Otsu thresholding break thin thermal and dot-matrix strokes the LSTM could still read in grey. Is selection cheating? No: it uses Tesseract's own confidence, no labels, and the 100 test receipts were never used to tune anything. Why CER and not accuracy? It counts every character edit and is comparable across line lengths. What is Otsu? The threshold that maximises the variance between the ink and paper classes. Why case-insensitive? SROIE labels are upper-case, as in the official protocol. What would you do with more time? Field-level selection and dot-matrix handling.
