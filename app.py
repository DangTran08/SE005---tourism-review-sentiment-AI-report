"""Tourism review sentiment web app: OCR + RoBERTa/ViSoBERT + CLIP, all local."""
import subprocess
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

import download_model
import ocr
from image_model import ImageSentimentModel
from local_pipeline import analyze_local
from model import VI_MODEL_DIR, BilingualSentimentModel

st.set_page_config(page_title="Tourism Review AI", page_icon="🏖️", layout="centered")

EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞", "none": "➖"}
LANGUAGE = {"vi": "Vietnamese", "en": "English", "other": "Other"}


@st.cache_resource(show_spinner=False)
def ensure_models():
    """Fetch any missing model files. Docker images already have them, so this
    only does work on hosts without a build step, such as Streamlit Cloud."""
    download_model.download()
    if not (VI_MODEL_DIR / "model_quantized.onnx").is_file():
        # Separate process, so the memory torch uses is freed when it ends.
        script = Path(__file__).resolve().parent / "convert_vi_model.py"
        subprocess.run([sys.executable, str(script)], check=True)
    return True


if not (VI_MODEL_DIR / "model_quantized.onnx").is_file():
    with st.spinner("First start: downloading the AI models. This takes a few minutes..."):
        ensure_models()
else:
    ensure_models()


@st.cache_resource
def load_text_model():
    return BilingualSentimentModel()


@st.cache_resource
def load_image_model():
    return ImageSentimentModel()


def show_scores(scores):
    for label in ("positive", "neutral", "negative"):
        st.progress(scores[label], text=f"{label.title()}: {scores[label]:.1%}")


def show_overall(prediction, scores):
    st.subheader("Overall result")
    box = {"positive": st.success, "negative": st.error}.get(prediction, st.info)
    box(f"{EMOJI[prediction]} {prediction.title()}")
    st.metric("Confidence", f"{scores[prediction]:.1%}")
    show_scores(scores)


def show_part(title, result, extra=None):
    """One column of the local breakdown: (prediction, scores[, language])."""
    st.markdown(f"**{title}:** {EMOJI[result[0]]} {result[0].title()}")
    if extra:
        st.caption(extra)
    show_scores(result[1])


st.title("🏖️ Tourism Review AI")
st.caption("Vietnamese & English text + photo (with OCR)")
st.write("Find out whether a tourism review (hotel, attraction, tour, beach, transport) "
         "sounds positive, neutral, or negative. "
         "Add the review text, a photo, or both. Text inside the photo (a screenshot "
         "of a review, a ticket, a sign) is read too.")

if not ocr.available():
    st.caption("OCR is off here: the tesseract program is not installed.")

with st.form("sentiment_form"):
    text = st.text_area("Review text", height=150, max_chars=1000,
                        placeholder="Biển đẹp, khách sạn sạch sẽ! / The beach was amazing!")
    photo = st.file_uploader("Review photo (optional)", type=["jpg", "jpeg", "png", "webp"])
    submitted = st.form_submit_button("Analyze review", type="primary", use_container_width=True)

if submitted:
    image = None
    if photo is not None:
        try:
            image = Image.open(photo)
            image.load()
        except (UnidentifiedImageError, OSError):
            st.error("That file is not a readable image.")
            st.stop()

    if not text.strip() and image is None:
        st.warning("Please enter some text or upload a photo.")
    else:
        try:
            with st.spinner("Analyzing review (text, OCR and photo in parallel)..."):
                result = analyze_local(text, image, load_text_model(), load_image_model())
            show_overall(result["overall"], result["scores"])

            parts = [p for p in ("text", "ocr", "image") if result[p]]
            if len(parts) > 1 or result["ocr"]:
                st.caption("Each part's weight grows with how sure it is.")
            columns = st.columns(len(parts)) if parts else []
            for column, part in zip(columns, parts):
                with column:
                    if part == "text":
                        show_part("Text", result["text"],
                                  f"Language: {LANGUAGE[result['text'][2]]}")
                    elif part == "ocr":
                        show_part("Text in photo (OCR)", result["ocr"],
                                  f"Language: {LANGUAGE[result['ocr'][2]]}")
                    else:
                        show_part("Photo", result["image"])
            if image is not None:
                st.image(image, use_container_width=True)
            if result["ocr_text"]:
                st.markdown("**Text read from the photo (OCR):**")
                st.text(result["ocr_text"])
        except Exception as exc:
            st.error(f"Unable to analyze review: {exc}")

with st.expander("Example inputs"):
    st.write("Positive: The hotel was spotless and our tour guide was excellent!")
    st.write("Neutral: We arrived on Tuesday evening and stayed for two nights.")
    st.write("Negative: The room was dirty and we waited an hour to check in.")
    st.write("Tích cực: Cảnh đẹp, hướng dẫn viên rất nhiệt tình.")
    st.write("Trung lập: Tôi ở khách sạn hai đêm.")
    st.write("Tiêu cực: Phòng bẩn và ồn, chờ cả tiếng mới nhận được phòng.")

st.divider()
st.caption("Models (all run on this server, no API key): 5CD-AI ViSoBERT (Vietnamese text), CardiffNLP Twitter RoBERTa "
           "(English text), OpenAI CLIP ViT-B/16 (photo, zero-shot), Tesseract (OCR). "
           "Predictions may be wrong, especially for sarcasm, mixed opinions, or photos "
           "that do not show the place clearly.")
