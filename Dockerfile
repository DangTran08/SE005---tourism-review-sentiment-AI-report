# Stage 1: convert the Vietnamese model (PyTorch only upstream) to quantized ONNX.
# torch stays in this stage and is not part of the final image.
FROM python:3.12-slim AS convert
WORKDIR /app
COPY requirements-convert.txt .
RUN pip install --no-cache-dir -r requirements-convert.txt
COPY convert_vi_model.py .
RUN python convert_vi_model.py

# Stage 2: the app.
FROM python:3.12-slim

# Hugging Face Spaces runs the container as user ID 1000.
RUN useradd -m -u 1000 user

# Tesseract OCR with the Vietnamese language pack.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-vie \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV TOKENIZERS_PARALLELISM=false
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV HOME=/home/user

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY download_model.py .
RUN python download_model.py
COPY --from=convert /app/models/vi ./models/vi

COPY app.py model.py image_model.py claude_model.py local_pipeline.py ocr.py test_model.py ./

USER user

EXPOSE 8000

# XSRF protection is off so photo uploads work inside the Hugging Face iframe.
# The app has no login or stored data, so there is nothing for XSRF to protect.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8000", "--server.headless=true", "--server.enableXsrfProtection=false", "--server.maxUploadSize=10"]
