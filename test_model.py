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

# Pipeline: typed text and screenshot text are rated separately.
from PIL import Image

from local_pipeline import analyze_local
import ocr

result = analyze_local("phở nguội và quá mặn", Image.new("RGB", (300, 300), "white"),
                       bilingual)
assert result["text"][0] == "negative", result
assert result["ocr"] is None, result
print("pipeline:", result["text"][0], "| OCR available:", ocr.available())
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
