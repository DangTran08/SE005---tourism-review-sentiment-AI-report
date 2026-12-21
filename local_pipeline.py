"""Analysis pipeline: run the local models in parallel and combine their scores.

Three jobs start at the same time:
  1. the text model (ViSoBERT for Vietnamese, RoBERTa for English) on the typed text,
  2. OCR on the photo, then the same text model on the text it finds,
  3. CLIP on the photo.
ONNX Runtime and the tesseract program both work outside Python's GIL, so the
threads really run side by side.
"""
from concurrent.futures import ThreadPoolExecutor

import ocr
from image_model import combine


def _ocr_then_text(image, text_model):
    found = ocr.read_text(image)
    return (found, text_model.analyze(found)) if found else (found, None)


def analyze_local(text, image, text_model, image_model):
    """Return a dict: overall, scores, text, ocr_text, ocr, image.

    text / ocr / image are (prediction, scores[, language]) tuples or None.
    """
    typed = text.strip() if text else ""
    with ThreadPoolExecutor(max_workers=3) as pool:
        text_job = pool.submit(text_model.analyze, typed) if typed else None
        ocr_job = pool.submit(_ocr_then_text, image, text_model) if image is not None else None
        image_job = pool.submit(image_model.analyze, image) if image is not None else None

        text_result = text_job.result() if text_job else None
        ocr_text, ocr_result = ocr_job.result() if ocr_job else ("", None)
        image_result = image_job.result() if image_job else None

    overall, scores = combine(text_result and text_result[1],
                              image_result and image_result[1],
                              ocr_result and ocr_result[1])
    return {"overall": overall, "scores": scores, "text": text_result,
            "ocr_text": ocr_text, "ocr": ocr_result, "image": image_result}
