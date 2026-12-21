"""Local CPU zero-shot image sentiment with CLIP, plus text + image fusion."""
import json
from pathlib import Path

import numpy as np

from model import softmax

CLIP_DIR = Path(__file__).resolve().parent / "models" / "clip-b16"
LABEL_ORDER = ("positive", "neutral", "negative")

# Several descriptions per label; CLIP compares the photo with each one.
# Edit these to fit your tourism data.
PROMPTS = {
    "positive": [
        "a photo of beautiful, breathtaking scenery",
        "a photo of a clean beach with clear blue water",
        "a photo of a clean, comfortable and elegant hotel room",
        "a photo of a luxury resort with a swimming pool",
        "a photo of happy tourists enjoying their vacation",
    ],
    "neutral": [
        "a photo of a plain, ordinary hotel room",
        "a photo of a tourist map or an information sign",
        "a photo of a hotel entrance or an ordinary street",
        "a photo of an airport, a bus or a train station",
        "a photo of a ticket or a receipt",
    ],
    "negative": [
        "a photo of a polluted beach covered with garbage",
        "a photo of a dirty, messy hotel room",
        "a photo of a moldy wall or a filthy bathroom",
        "a photo of an overcrowded tourist attraction with a long queue",
        "a photo of a broken, run-down, abandoned building",
    ],
}

# Base weight of each signal. Typed text usually carries the opinion; text
# read from the photo (OCR) next; the photo itself only supports them.
WEIGHTS = {"text": 1.0, "ocr": 0.6, "image": 0.4}
CLIP_LOGIT_SCALE = 100.0


class ImageSentimentModel:
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        required = ("tokenizer.json", "preprocessor_config.json",
                    "text_model_quantized.onnx", "vision_model_quantized.onnx")
        if any(not (CLIP_DIR / name).is_file() for name in required):
            raise FileNotFoundError("CLIP model missing. Run python download_model.py first.")

        config = json.loads((CLIP_DIR / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.size = config["crop_size"]["height"]
        self.mean = np.array(config["image_mean"], dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(config["image_std"], dtype=np.float32).reshape(3, 1, 1)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.vision = ort.InferenceSession(str(CLIP_DIR / "vision_model_quantized.onnx"),
                                           sess_options=options, providers=providers)
        text_session = ort.InferenceSession(str(CLIP_DIR / "text_model_quantized.onnx"),
                                            sess_options=options, providers=providers)
        tokenizer = Tokenizer.from_file(str(CLIP_DIR / "tokenizer.json"))

        # Embed the prompts once; average each label's prompts into one vector.
        label_vectors = []
        for label in LABEL_ORDER:
            vectors = []
            for prompt in PROMPTS[label]:
                ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
                vectors.append(_normalize(text_session.run(None, {"input_ids": ids})[0][0]))
            label_vectors.append(_normalize(np.mean(vectors, axis=0)))
        self.label_vectors = np.stack(label_vectors)

    def preprocess(self, image):
        """Resize shortest side, center crop, scale and normalize (CLIP recipe)."""
        from PIL import Image

        image = image.convert("RGB")
        width, height = image.size
        scale = self.size / min(width, height)
        image = image.resize((max(self.size, round(width * scale)),
                              max(self.size, round(height * scale))), Image.BICUBIC)
        left = (image.width - self.size) // 2
        top = (image.height - self.size) // 2
        image = image.crop((left, top, left + self.size, top + self.size))
        pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return ((pixels - self.mean) / self.std)[np.newaxis].astype(np.float32)

    def analyze(self, image):
        """Return (prediction, scores) for a PIL image."""
        embedding = self.vision.run(None, {"pixel_values": self.preprocess(image)})[0][0]
        similarities = self.label_vectors @ _normalize(embedding)
        probabilities = softmax(CLIP_LOGIT_SCALE * similarities)
        scores = {label: float(p) for label, p in zip(LABEL_ORDER, probabilities)}
        return max(scores, key=scores.get), scores


def confidence(scores):
    """0 when the three labels are tied, 1 when one label has all the weight."""
    return (max(scores.values()) - 1 / 3) / (2 / 3)


def combine(text_scores=None, image_scores=None, ocr_scores=None):
    """Weighted average of the available scores; returns (prediction, scores).

    Each signal's weight grows with how sure it is, so a confident signal is
    not outvoted by an unsure one (an unsure photo barely moves a clear text).
    """
    signals = {"text": text_scores, "ocr": ocr_scores, "image": image_scores}
    parts = [(s, WEIGHTS[name] * (0.25 + confidence(s))) for name, s in signals.items() if s]
    if not parts:
        raise ValueError("Provide text, an image, or both.")
    total = sum(w for _, w in parts)
    scores = {label: sum(s[label] * w for s, w in parts) / total for label in LABEL_ORDER}
    return max(scores, key=scores.get), scores


def _normalize(vector):
    return vector / np.linalg.norm(vector)
