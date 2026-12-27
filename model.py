"""Local CPU text sentiment: English RoBERTa and Vietnamese ViSoBERT."""
import csv
import json
import re
import unicodedata
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
VI_MODEL_DIR = MODEL_DIR / "vi"
LABELS = {"positive", "neutral", "negative"}
MAX_CHARS = 5000
TAGS_FILE = Path(__file__).resolve().parent / "tagged_comments.csv"


def softmax(logits):
    logits = np.asarray(logits, dtype=np.float64)
    exponentials = np.exp(logits - np.max(logits))
    return exponentials / exponentials.sum()


def preprocess(text):
    return " ".join(
        "@user" if word.startswith("@") and len(word) > 1
        else "http" if word.startswith("http") else word
        for word in text.split()
    )


class SentimentModel:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        required = ("config.json", "tokenizer.json", "model_quantized.onnx")
        if any(not (model_dir / name).is_file() for name in required):
            raise FileNotFoundError(f"Model missing in {model_dir}. Run python download_model.py "
                                    "(and python convert_vi_model.py for Vietnamese) first.")

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(i)].lower() for i in range(3)]
        if set(self.labels) != LABELS:
            raise ValueError(f"Unexpected labels: {self.labels}")
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def analyze(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter some text.")
        if len(text) > MAX_CHARS:
            raise ValueError(f"Use at most {MAX_CHARS} characters.")
        encoded = self.tokenizer.encode(preprocess(text))
        arrays = {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
            "token_type_ids": np.array([encoded.type_ids], dtype=np.int64),
        }
        inputs = {item.name: arrays[item.name] for item in self.session.get_inputs()}
        logits = self.session.run(None, inputs)[0][0]
        probabilities = softmax(logits)
        scores = {label: float(p) for label, p in zip(self.labels, probabilities)}
        prediction = max(scores, key=scores.get)
        return prediction, scores


# Letters used in Vietnamese but not in English.
VIETNAMESE_CHARS = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]", re.IGNORECASE)
# Common Vietnamese words typed without accents ("canh dep qua").
VIETNAMESE_WORDS = {
    # Words that are also English ("an", "do", "it", "man") are left out on purpose.
    "khong", "ko", "k", "rat", "qua", "ngon", "mon", "quan", "nhan", "vien", "phuc", "vu",
    "gia", "dat", "nhung", "va", "cua", "minh", "toi", "lam", "duoc", "nay", "thi", "cung",
    "nhieu", "hoi", "chua", "lai", "nuoc", "pho", "bun", "banh", "te", "ngot", "nguoi",
    "chan", "tot", "dep", "xau", "ban", "sach", "nhanh", "cham", "mon", "chao", "com",
    "lau", "nem", "bep", "ngan", "qua", "luon", "lam", "nha", "hang", "thit", "ga", "bo",
    "ca", "rau", "tuoi", "ngu", "nhat", "hay", "tuyet", "voi", "vl", "dc", "ok",
    "khach", "phong", "bien", "bai", "canh", "nui", "huong", "dan", "lich", "nghi",
}
# Common English words, to tell "ngon" (Vietnamese) from "good" (English).
ENGLISH_WORDS = {
    "the", "a", "is", "was", "were", "are", "and", "but", "not", "very", "so", "too", "food",
    "good", "bad", "great", "nice", "terrible", "awful", "delicious", "tasty", "service",
    "staff", "place", "restaurant", "i", "we", "it", "this", "that", "my", "our", "of", "to",
    "for", "with", "love", "loved", "hate", "worst", "best", "slow", "fast", "cold", "hot",
    "price", "cheap", "expensive", "dirty", "clean", "will", "again", "never", "back",
    "hotel", "room", "beach", "tour", "trip", "guide", "view", "beautiful", "crowded", "noisy",
}

# A few clear opinion words. Very short reviews ("bad", "ngon") give the models
# little to work with, so these words steer the result for texts of a few words.
LEXICON = {
    "positive": {
        "good", "great", "nice", "delicious", "tasty", "excellent", "amazing", "awesome",
        "perfect", "love", "loved", "best", "yummy", "fresh", "friendly", "recommend",
        "beautiful", "stunning", "relaxing", "comfortable", "clean",
        "ngon", "tot", "tốt", "tuyet", "tuyệt", "dep", "đẹp", "thich", "thích", "sach", "sạch",
        "re", "rẻ", "xuat", "xuất", "sac", "sắc", "hay", "ok", "oke", "okela",
    },
    "negative": {
        "bad", "terrible", "awful", "horrible", "disgusting", "worst", "poor", "bland",
        "dirty", "rude", "slow", "cold", "overpriced", "expensive", "hate", "gross",
        "crowded", "noisy", "boring", "scam", "ồn",
        # Unaccented forms with a second meaning ("do" = đồ, "toi" = tôi, "ban" = bạn,
        # "hoi" = hơi, "dat" = đặt) are left out on purpose.
        "dở", "te", "tệ", "chan", "chán", "xau", "xấu", "bẩn", "đắt",
        "cham", "chậm", "nguoi", "nguội", "tanh", "hôi", "tồi",
    },
}
NEGATIONS = {"not", "no", "never", "khong", "không", "ko", "k", "chang", "chẳng", "chua", "chưa"}
SHORT_TEXT_WORDS = 4
LEXICON_WEIGHT = 0.6


def _words(text):
    return re.findall(r"\w+", text.lower())

def _key(text):
    """Compare comments without case, punctuation or extra spaces."""
    return " ".join(_words(unicodedata.normalize("NFC", text)))


def load_tags():
    """Read the comments tagged by hand in tagged_comments.csv."""
    if not TAGS_FILE.is_file():
        return {}
    with TAGS_FILE.open(encoding="utf-8-sig", newline="") as file:
        return {_key(row["comment"]): row["label"].strip().lower()
                for row in csv.DictReader(file)
                if (row["label"] or "").strip().lower() in LABELS}

def detect_language(text):
    """Return "vi" for Vietnamese, otherwise "en"."""
    if VIETNAMESE_CHARS.search(text):
        return "vi"
    words = _words(text)
    vi_hits = sum(word in VIETNAMESE_WORDS for word in words)
    en_hits = sum(word in ENGLISH_WORDS for word in words)
    return "vi" if vi_hits > en_hits else "en"


def lexicon_label(text):
    """Polarity of a short text from LEXICON, or None if it has no clear opinion word."""
    words = _words(text)
    if not words or len(words) > SHORT_TEXT_WORDS:
        return None
    score = 0
    for i, word in enumerate(words):
        sign = (word in LEXICON["positive"]) - (word in LEXICON["negative"])
        if sign and i > 0 and words[i - 1] in NEGATIONS:
            sign = -sign  # "not good", "khong ngon"
        score += sign
    return "positive" if score > 0 else "negative" if score < 0 else None

MIXED_NEGATIVE = {"cũ", "nhỏ", "đông", "mắc", "old", "small"}
# These have a second meaning ("hay" = or, "nguoi" = người), so they don't count here.
MIXED_IGNORE = {"hay", "nguoi"}
MIXED_MAX_WORDS = 25  # longer reviews are left to the model


def is_mixed(text):
    """True when a short comment has both a good and a bad opinion word."""
    words = _words(unicodedata.normalize("NFC", text))
    if len(words) > MIXED_MAX_WORDS:
        return False
    signs = set()
    for i, word in enumerate(words):
        if word in MIXED_IGNORE:
            continue
        sign = (word in LEXICON["positive"]) - (word in LEXICON["negative"] | MIXED_NEGATIVE)
        if i > 0 and words[i - 1] in NEGATIONS:
            sign = -sign
        signs.add(sign)
    return {1, -1} <= signs

class BilingualSentimentModel:
    """Send Vietnamese text to ViSoBERT and other text to the English model."""

    def __init__(self):
        self.models = {"en": SentimentModel(MODEL_DIR), "vi": SentimentModel(VI_MODEL_DIR)}
        self.tags = load_tags()

    def is_too_long(self, text):
        """True when the model cannot read the whole text."""
        tokenizer = self.models[detect_language(text)].tokenizer
        return len(text) > MAX_CHARS or bool(tokenizer.encode(preprocess(text)).overflowing)

    def analyze(self, text):
        """Return (prediction, scores, language)."""
        language = detect_language(text)
        tag = self.tags.get(_key(text))
        if tag:  # a hand-tagged comment wins over the model
            return tag, {k: float(k == tag) for k in ("positive", "neutral", "negative")}, language
        prediction, scores = self.models[language].analyze(text)
        label = "neutral" if is_mixed(text) else lexicon_label(text)
        if label:
            scores = {k: (1 - LEXICON_WEIGHT) * v + LEXICON_WEIGHT * (k == label)
                      for k, v in scores.items()}
            prediction = max(scores, key=scores.get)
        return prediction, scores, language
