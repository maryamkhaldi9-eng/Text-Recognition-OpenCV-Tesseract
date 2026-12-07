"""
Document-type classification of OCR output (the project brief's related link 2:
"Text Classification: All Tips and Tricks from 5 Kaggle Competitions").

Baseline recommended there: TF-IDF features + a linear model. We combine WORD
n-grams (1-2) with CHARACTER n-grams (2-5); character n-grams still match when
OCR misspells a word (e.g. 'T0TAL' shares 'TAL', 'OTA'... with 'TOTAL').

TF-IDF weight of term t in document d:   tfidf(t, d) = (1 + log tf(t, d)) * idf(t)
                                          idf(t) = ln((1 + N) / (1 + df(t))) + 1
The classifier is multinomial Logistic Regression: P(c | x) = softmax(W x + b).

The training texts below are a small hand-written illustrative set (24 texts,
4 classes); they demonstrate the pipeline and are not a benchmark.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

TRAINING_TEXTS = [
    ("receipt", "SUPER STORE invoice no date time subtotal tax GST total cash change thank you for shopping"),
    ("receipt", "Bill no 4471 items qty price amount total payable card visa thank you visit again"),
    ("receipt", "Grocery receipt milk bread eggs subtotal 450.00 sales tax 17% total 526.50"),
    ("receipt", "Cafe order latte 2 x 350 muffin 200 service charge total amount 950 paid"),
    ("receipt", "Pharmacy invoice tablets syrup subtotal discount GST total change due"),
    ("receipt", "Fuel station receipt litres rate amount total date time pump 4"),
    ("notice", "NO PARKING tow away zone"),
    ("notice", "DANGER high voltage keep out"),
    ("notice", "EXIT emergency exit only keep door closed"),
    ("notice", "NO SMOKING fine applicable"),
    ("notice", "CAUTION wet floor"),
    ("notice", "STOP road closed diversion ahead"),
    ("event", "Seminar on machine learning venue main hall time 11:00 AM speaker"),
    ("event", "Workshop topic deep learning speaker department of electrical engineering venue lab 3"),
    ("event", "Annual sports gala date venue ground time 9 AM all students invited"),
    ("event", "Guest lecture topic cyber security speaker venue auditorium Friday 2 PM"),
    ("event", "Conference on computer vision venue hall A registration time 10:00"),
    ("event", "Career fair venue convention centre time 10 AM companies invited"),
    ("article", "Neural networks learn representations of data through layers of weights trained by gradient descent"),
    ("article", "Image processing transforms pixels using filters to improve quality or extract features"),
    ("article", "Optical systems capture light and convert it into digital signals for analysis"),
    ("article", "Machine translation converts text from one language into another using sequence models"),
    ("article", "Computer vision enables machines to interpret images and video of the real world"),
    ("article", "Speech recognition converts spoken audio into written text using acoustic models"),
]


def build_classifier(char_ngrams=True):
    """Word (+ optional character) n-gram TF-IDF -> Logistic Regression."""
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True)
    if char_ngrams:
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True)
        features = make_union(word, char)
    else:
        features = word
    return make_pipeline(features, LogisticRegression(max_iter=2000, C=10))


def train_default(char_ngrams=True):
    labels, texts = zip(*TRAINING_TEXTS)
    clf = build_classifier(char_ngrams)
    clf.fit(texts, labels)
    return clf
