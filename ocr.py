"""Local OCR with Tesseract: read text inside a review photo.

Needs the tesseract program (with the Vietnamese language pack). Docker and
Streamlit Cloud install it from the Dockerfile / packages.txt. Where it is
missing (for example a plain Windows setup), OCR is skipped.
"""
import re
import shutil

MIN_WORDS = 3  # shorter results are usually noise, not a written review


def available():
    return shutil.which("tesseract") is not None


def read_text(image):
    """Return the text found in a PIL image, or "" when there is none."""
    if not available():
        return ""
    import pytesseract

    try:
        languages = pytesseract.get_languages(config="")
    except Exception:
        languages = []
    lang = "+".join(code for code in ("vie", "eng") if code in languages) or "eng"
    text = pytesseract.image_to_string(image.convert("RGB"), lang=lang)
    text = re.sub(r"\s+", " ", text).strip()
    words = re.findall(r"\w{2,}", text)
    return text if len(words) >= MIN_WORDS else ""
