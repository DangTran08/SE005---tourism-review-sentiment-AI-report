"""Online engine: Claude reads the review text and photo together.

Claude understands Vietnamese and English, sarcasm and mixed opinions, and
reads any text inside the photo (a screenshot of a review, a ticket, a sign),
so no separate OCR step is needed here. Needs an ANTHROPIC_API_KEY.
"""
import base64
import io
import json
import os

MODEL = "claude-opus-5-5"
LABELS = ("positive", "neutral", "negative")
MAX_IMAGE_SIDE = 1568  # larger images are downscaled by the API anyway

SYSTEM_PROMPT = """You classify tourism reviews as positive, neutral or negative.

A review can have typed text, a photo, or both. Judge the reviewer's overall
opinion of the travel experience: a hotel, attraction, beach, tour, guide,
transport or local food (scenery, service, price, cleanliness, safety, crowds).
- The typed text usually states the opinion; give it the most weight.
- Read any text visible in the photo (a screenshot of a review, a sign, a ticket,
  a bill, a handwritten note) and treat written opinions in it like typed text.
- Use the photo itself as evidence: beautiful scenery, clean rooms or happy
  travelers support positive; litter, dirty or run-down rooms, or overcrowding
  support negative.
- Watch for sarcasm ("great, waited only two hours"), mixed opinions, and
  Vietnamese typed without accents.
- Neutral means facts with no opinion, or an opinion that is truly balanced.
- Write `reason` in the same language as the review (Vietnamese or English),
  one or two short sentences."""

SCHEMA = {
    "type": "object",
    "properties": {
        "overall": {"type": "string", "enum": list(LABELS)},
        "scores": {
            "type": "object",
            "description": "Probability of each label for the whole review; they sum to 1.",
            "properties": {label: {"type": "number"} for label in LABELS},
            "required": list(LABELS),
            "additionalProperties": False,
        },
        "text_sentiment": {"type": "string", "enum": [*LABELS, "none"],
                           "description": "Sentiment of the typed text, or none if there is no typed text."},
        "image_sentiment": {"type": "string", "enum": [*LABELS, "none"],
                            "description": "Sentiment shown by the photo, or none if there is no photo."},
        "text_in_image": {"type": "string",
                          "description": "Text read from the photo, empty string if none."},
        "language": {"type": "string", "enum": ["vi", "en", "other"]},
        "reason": {"type": "string"},
    },
    "required": ["overall", "scores", "text_sentiment", "image_sentiment",
                 "text_in_image", "language", "reason"],
    "additionalProperties": False,
}


def find_api_key():
    """ANTHROPIC_API_KEY from the environment or Streamlit secrets, else None."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file
        return None


def _image_block(image):
    image = image.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    data = base64.standard_b64encode(buffer.getvalue()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}}


class ClaudeReviewModel:
    def __init__(self, api_key=None):
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key or find_api_key())

    def analyze(self, text="", image=None):
        """Return a dict with the fields in SCHEMA (scores normalized to sum to 1)."""
        content = []
        if image is not None:
            content.append(_image_block(image))
        typed = text.strip() if text else ""
        content.append({"type": "text", "text": f"Typed review text:\n{typed}" if typed
                        else "There is no typed text; judge from the photo only."})

        response = self.client.beta.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": "medium",
                           "format": {"type": "json_schema", "schema": SCHEMA}},
            # If a safety check declines on this model, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError("Claude declined to analyze this review.")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("Claude's answer was cut off; please try again.")

        raw = next(block.text for block in response.content if block.type == "text")
        result = json.loads(raw)
        total = sum(max(result["scores"][label], 0.0) for label in LABELS) or 1.0
        result["scores"] = {label: max(result["scores"][label], 0.0) / total for label in LABELS}
        return result
