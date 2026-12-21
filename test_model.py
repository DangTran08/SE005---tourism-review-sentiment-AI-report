"""Small smoke test: real model inference after downloading weights."""
from model import SentimentModel

model = SentimentModel()
examples = [
    ("I absolutely love this product!", "positive"),
    ("The meeting starts at 9 AM.", "neutral"),
    ("This was a terrible experience.", "negative"),
]
for text, expected in examples:
    prediction, scores = model.analyze(text)
    assert set(scores) == {"positive", "neutral", "negative"}
    assert abs(sum(scores.values()) - 1) < 1e-6
    assert all(0 <= p <= 1 for p in scores.values())
    print(f"{prediction:8} (expected {expected:8}): {text}")
    print(scores)
print("Inference smoke test completed. Review predictions for semantic accuracy.")

# Image model + fusion smoke test on synthetic images (no real photos needed).
from PIL import Image

from image_model import ImageSentimentModel, combine

image_model = ImageSentimentModel()
for color in ("red", "white", "black"):
    prediction, scores = image_model.analyze(Image.new("RGB", (640, 480), color))
    assert set(scores) == {"positive", "neutral", "negative"}
    assert abs(sum(scores.values()) - 1) < 1e-6
    print(f"image {color:5}: {prediction:8} {scores}")

text_scores = model.analyze("The food was amazing!")[1]
image_scores = image_model.analyze(Image.new("RGB", (300, 300), "white"))[1]
prediction, scores = combine(text_scores, image_scores)
assert abs(sum(scores.values()) - 1) < 1e-6
assert all(abs(combine(text_scores, None)[1][k] - text_scores[k]) < 1e-9 for k in text_scores)
print(f"combined: {prediction} {scores}")
print("Image + fusion smoke test completed.")

# Vietnamese model + language routing.
from model import BilingualSentimentModel, detect_language

assert detect_language("món ăn này ngon quá") == "vi"
assert detect_language("mon an ngon qua") == "vi"
assert detect_language("The food was amazing!") == "en"
bilingual = BilingualSentimentModel()
for text, expected in [("món ăn này ngon quá", "positive"),
                       ("phở nguội và quá mặn", "negative"),
                       ("The food was amazing!", "positive")]:
    prediction, scores, language = bilingual.analyze(text)
    assert abs(sum(scores.values()) - 1) < 1e-6
    print(f"{language} {prediction:8} (expected {expected:8}): {text}")
print("Bilingual smoke test completed.")

# Parallel local pipeline (text + OCR + photo) and confidence-weighted fusion.
from local_pipeline import analyze_local
import ocr

result = analyze_local("phở nguội và quá mặn", Image.new("RGB", (300, 300), "white"),
                       bilingual, image_model)
assert result["overall"] == "negative", result
assert abs(sum(result["scores"].values()) - 1) < 1e-6
print("pipeline:", result["overall"], "| OCR available:", ocr.available())
print("Pipeline smoke test completed.")

# Short reviews and Vietnamese typed without accents.
for text, expected in [("bad", "negative"), ("good", "positive"), ("ngon", "positive"),
                       ("do an ngon", "positive"), ("khong ngon", "negative"),
                       ("not good", "negative"), ("tệ", "negative")]:
    prediction, _, language = bilingual.analyze(text)
    assert prediction == expected, (text, prediction, language)
print("Short-text test completed.")

# Tourism reviews: hotels, attractions, tours.
for text, expected in [("The hotel was spotless and our tour guide was excellent!", "positive"),
                       ("The room was dirty and we waited an hour to check in.", "negative"),
                       ("We arrived on Tuesday evening and stayed for two nights.", "neutral"),
                       ("Cảnh đẹp, hướng dẫn viên rất nhiệt tình.", "positive"),
                       ("Phòng bẩn và ồn, chờ cả tiếng mới nhận được phòng.", "negative"),
                       ("Tôi ở khách sạn hai đêm.", "neutral"),
                       ("canh dep", "positive"), ("khach san rat te", "negative"),
                       ("beautiful beach", "positive"), ("too crowded", "negative")]:
    prediction, scores, language = bilingual.analyze(text)
    assert prediction == expected, (text, prediction, language)
    print(f"{language} {prediction:8} (expected {expected:8}): {text}")
print("Tourism test completed.")
