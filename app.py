"""Tourism review sentiment web app: OCR + RoBERTa/ViSoBERT, all local."""

import subprocess
import sys
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, UnidentifiedImageError
import download_model
import ocr
from local_pipeline import analyze_local
from model import MAX_CHARS, VI_MODEL_DIR, BilingualSentimentModel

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


#@st.cache_resource
#def load_image_model():
#    return ImageSentimentModel()


def show_scores(scores):
    for label in ("positive", "neutral", "negative"):
        st.progress(scores[label], text=f"{label.title()}: {scores[label]:.1%}")


#def show_overall(prediction, scores):
#    st.subheader("Overall result")
#    box = {"positive": st.success, "negative": st.error}.get(prediction, st.info)
#    box(f"{EMOJI[prediction]} {prediction.title()}")
#    st.metric("Confidence", f"{scores[prediction]:.1%}")
#    show_scores(scores)


def show_part(title, result, extra=None):
    """One column of the local breakdown: (prediction, scores[, language])."""
    st.markdown(f"**{title}:** {EMOJI[result[0]]} {result[0].title()}")
    if extra:
        st.caption(extra)
    show_scores(result[1])


st.title("🏖️ Tourism Review AI")
st.caption("Vietnamese & English review text + screenshots (OCR)")
st.write("Find out whether a tourism review (hotel, attraction, tour, beach, transport) "
         "sounds positive, neutral, or negative. "
         "Add the review text, a screenshot of a comment, or both. "
         "The text in the screenshot is read and rated separately.")

if not ocr.available():
    st.caption("OCR is off here: the tesseract program is not installed.")


#st.session_state.setdefault("pasted", {})
#st.session_state.setdefault("paste_round", 0)


#def clear_pasted():
#    st.session_state.pasted = {}
#    st.session_state.paste_round += 1  # a new key resets the paste button


#paste = paste_image_button("📋 Paste screenshot", key=f"paste_{st.session_state.paste_round}",
#                           errors="raise")
#if paste.image_data is not None:
#    digest = hashlib.md5(paste.image_data.tobytes()).hexdigest()
#    st.session_state.pasted[digest] = paste.image_data

#if st.session_state.pasted:
#    for number, pasted in enumerate(st.session_state.pasted.values(), 1):
#        st.image(pasted, caption=f"Pasted screenshot {number}", width=250)
#    st.button("Clear pasted screenshots", on_click=clear_pasted)


# Runs in the browser: Ctrl+V with an image on the clipboard adds it to the upload box.
PASTE_SCRIPT = """
<script>
const page = window.parent.document;

function onPaste(event) {
  const images = [...event.clipboardData.files].filter(f => f.type.startsWith("image/"));
  const input = page.querySelector('[data-testid="stFileUploader"] input[type="file"]');
  if (!images.length || !input) return;  // plain text: paste as usual
  event.preventDefault();

  const list = new window.parent.DataTransfer();
  images.forEach((image, i) => {
    const name = `pasted-${Date.now()}-${i + 1}.${image.type.split("/")[1]}`;
    list.items.add(new window.parent.File([image], name, {type: image.type}));
  });
  input.files = list.files;
  input.dispatchEvent(new window.parent.Event("change", {bubbles: true}));
}

page.removeEventListener("paste", page.pasteImages);  // never listen twice
page.pasteImages = onPaste;
page.addEventListener("paste", onPaste);
</script>
"""


@st.dialog("Text too long")
def warn_too_long(names):
    st.write("Only the first part of this was rated:")
    for name in names:
        st.write(f"- {name}")

with st.form("sentiment_form"):
    text = st.text_area("Review text", height=150,
                        placeholder="Biển đẹp, khách sạn sạch sẽ! / The beach was amazing!")
    photo = st.file_uploader("Review photo (optional)", type=["jpg", "jpeg", "png", "webp"], accept_multiple_files = True)
    submitted = st.form_submit_button("Analyze review", type="primary", use_container_width=True)

components.html(PASTE_SCRIPT, height = 0)

if submitted:
    images = []
    for picture in photo:
        try:
            img = Image.open(picture)
            img.load()
            images.append((picture.name, img))
        except (UnidentifiedImageError, OSError):
            st.error(f"'{picture.name}' is not a readable image.")
            st.stop()

    for number, pasted in enumerate(st.session_state.pasted.values(), 1):
        images.append((f"Pasted screenshot {number}", pasted))
    else:
        try:
            model = load_text_model()
            too_long = []
            with st.spinner("Analyzing review (text and screenshots)..."):
                if text.strip():
                    if model.is_too_long(text.strip()):
                        too_long.append("Typed text")
                    text_result = analyze_local(text.strip()[:MAX_CHARS], None, model)
                    if text_result["text"]:
                        part = text_result["text"]
                        show_part("Typed text", part, f"Language: {LANGUAGE[part[2]]}")
                        st.markdown("**Typed review text:**")
                        st.text(text.strip())

                for filename, img in images:
                    st.divider()
                    result = analyze_local("", img, model)
                    if result ["ocr_text"] and model.is_too_long(result["ocr_text"]):
                        too_long.append(filename)
                    if result["ocr"]:
                        part = result["ocr"]
                        show_part(f"Screenshot text ({filename})", part, f"Language: {LANGUAGE[part[2]]}")
                    else:
                        st.warning(f"No readable text found in '{filename}', or OCR is off.")
                    st.image(img, caption=filename, use_container_width=True)
                    if result["ocr_text"]:
                        st.markdown("**Text read from the photo (OCR):**")
                        st.text(result["ocr_text"])
            if too_long:
                warn_too_long(too_long)    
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
           "(English text), Tesseract (OCR). "
           "Predictions may be wrong, especially for sarcasm, mixed opinions, or blurry "
           "screenshots.")
