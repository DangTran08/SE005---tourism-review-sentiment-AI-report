"""Convert the Vietnamese sentiment model (ViSoBERT) to quantized ONNX.

The upstream model is only published as PyTorch weights, so this script needs
the extra packages in requirements-convert.txt (torch, transformers, onnx).
The Dockerfile runs it in a separate build stage; the final image only keeps
the ONNX file, so torch is not part of the running app.
"""
import json
import shutil
from pathlib import Path

REPOSITORY = "5CD-AI/Vietnamese-Sentiment-visobert"
REVISION = "d7738b85200272f10ba8b048d80236c8c582b581"
TARGET = Path(__file__).resolve().parent / "models" / "vi"
LABEL_NAMES = {"NEG": "negative", "POS": "positive", "NEU": "neutral"}


def convert():
    if (TARGET / "model_quantized.onnx").is_file():
        print("Already present: vi/model_quantized.onnx")
        return

    import torch
    from huggingface_hub import hf_hub_download
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    TARGET.mkdir(parents=True, exist_ok=True)
    print("Downloading ViSoBERT and converting to ONNX...", flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(REPOSITORY, revision=REVISION)
    model.eval()

    # Keep the tokenizer and write a config with lowercase label names.
    shutil.copy(hf_hub_download(REPOSITORY, "tokenizer.json", revision=REVISION), TARGET / "tokenizer.json")
    id2label = {str(i): LABEL_NAMES[name] for i, name in model.config.id2label.items()}
    (TARGET / "config.json").write_text(json.dumps({"id2label": id2label}, indent=2), encoding="utf-8")

    full = TARGET / "model.onnx"
    dummy = torch.ones((1, 8), dtype=torch.long)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy, dummy), str(full),
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                          "attention_mask": {0: "batch", 1: "sequence"},
                          "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
    quantize_dynamic(str(full), str(TARGET / "model_quantized.onnx"), weight_type=QuantType.QInt8)
    full.unlink()
    print("Vietnamese model ready.")


if __name__ == "__main__":
    convert()
