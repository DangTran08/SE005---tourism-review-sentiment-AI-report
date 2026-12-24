"""Download the model assets during Docker build or local setup."""
from pathlib import Path
from urllib.request import Request, urlopen
from shutil import copyfileobj

MODEL_DIR = Path(__file__).resolve().parent / "models"

# (repository, pinned revision, target folder, {remote path: local name})
SOURCES = [
    (
        # Text sentiment: quantized Twitter RoBERTa.
        "Xenova/twitter-roberta-base-sentiment-latest",
        "f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445",
        MODEL_DIR,
        {
            "config.json": "config.json",
            "tokenizer.json": "tokenizer.json",
            "onnx/model_quantized.onnx": "model_quantized.onnx",
        },
    ),
]


def download():
    for repository, revision, folder, files in SOURCES:
        folder.mkdir(parents=True, exist_ok=True)
        for remote, local in files.items():
            target = folder / local
            if target.is_file() and target.stat().st_size > 0:
                print(f"Already present: {target.relative_to(MODEL_DIR)}")
                continue
            url = f"https://huggingface.co/{repository}/resolve/{revision}/{remote}"
            temp = target.with_suffix(target.suffix + ".part")
            print(f"Downloading {target.relative_to(MODEL_DIR)}...", flush=True)
            try:
                with urlopen(Request(url, headers={"User-Agent": "SentimentAI/1.0"}), timeout=120) as response, temp.open("wb") as output:
                    copyfileobj(response, output)
                if temp.stat().st_size == 0:
                    raise RuntimeError(f"Empty download: {local}")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
    print("Model files ready.")


if __name__ == "__main__":
    download()
