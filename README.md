---
title: Tourism Review AI
emoji: 🏖️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8000
pinned: false
short_description: Tourism review sentiment from text and photo
---

# Tourism Review AI

A local Streamlit app that classifies sentiment (positive, neutral, negative) for Vietnamese and English tourism reviews using both review text and photos. Everything runs locally on CPU with ONNX Runtime—no GPU or API keys needed.

## How it works

`local_pipeline.py` runs three branches in parallel threads and merges their predictions using confidence-weighted fusion (`WEIGHTS` and `combine()` in `image_model.py`):

- **Vietnamese text:** ViSoBERT (converted to ONNX via `convert_vi_model.py`)
- **English text:** Quantized RoBERTa
- **Photo text (OCR):** Tesseract OCR (`vie` language pack, installed via `packages.txt` on Streamlit Cloud) passed into the text models
- **Photo visuals:** Quantized CLIP ViT-B/16 for zero-shot classification (customize target labels via `PROMPTS` in `image_model.py`)

## Run locally

Requires **Python 3.12** and `tesseract` (with the `vie` pack) installed on your system:

```bash
python -m venv .venv
# Activate: .\.venv\Scripts\Activate.ps1 (Windows) or source .venv/bin/activate (Linux/macOS)

python -m pip install -r requirements.txt
python download_model.py
python -m pip install -r requirements-convert.txt
python convert_vi_model.py
python test_model.py
python -m streamlit run app.py --server.address=127.0.0.1 --server.port=8000 --browser.gatherUsageStats=false
```

Open `http://localhost:8000`. Internet access is only needed during setup to download dependencies and model weights.

## Docker

To run with Docker (`Dockerfile`, `compose.yaml`, and `.dockerignore`), build on Python 3.12, run `download_model.py` during the image build, and serve Streamlit on `0.0.0.0:8000` mapped to host port `8000`:

```bash
docker compose up --build
# Stop with Ctrl+C and:
docker compose down
```

## Models & attribution

- **English sentiment:** [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) ([Xenova ONNX](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/tree/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445))
- **Vietnamese sentiment:** [5CD-AI/Vietnamese-Sentiment-visobert](https://huggingface.co/5CD-AI/Vietnamese-Sentiment-visobert) (rev `d7738b85200272f10ba8b048d80236c8c582b581`, no license listed on model card)
- **Image classification:** [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) ([Xenova ONNX](https://huggingface.co/Xenova/clip-vit-base-patch16/tree/342fdf2f67aded64d138ff074745fb4a5d2bba5f))

Model weights are not bundled in this repo—check upstream model terms before redistributing weights or prebuilt images. Predictions can misread sarcasm or mixed reviews, and confidence scores are not guaranteed accuracy.