"""Fetch checksum-pinned inference weights without sending customer images."""
import hashlib
import os
from pathlib import Path
import tempfile
import urllib.request


REVISION = "6b7c523703ae26e39be4b03774966f8571c7f523"
BASE = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{REVISION}"
DEST = Path(os.getenv("RELY_MODEL_DIR", Path(__file__).resolve().parents[1] / ".rely-models"))
FILES = {
    f"{BASE}/onnx/vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
    f"{BASE}/onnx/text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    f"{BASE}/tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx": "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
}


def download():
    DEST.mkdir(exist_ok=True, parents=True)
    for url, expected in FILES.items():
        name = url.rsplit("/", 1)[1]
        target = DEST / name
        if target.exists():
            with target.open("rb") as current:
                if hashlib.file_digest(current, "sha256").hexdigest() == expected:
                    continue
        print(f"Downloading {name}", flush=True)
        with tempfile.NamedTemporaryFile(dir=DEST, delete=False) as output:
            partial = Path(output.name)
        try:
            digest = hashlib.sha256()
            with urllib.request.urlopen(url, timeout=90) as response, partial.open("wb") as output:
                while block := response.read(1024 * 1024):
                    digest.update(block)
                    output.write(block)
            if digest.hexdigest() != expected:
                raise RuntimeError(f"Checksum mismatch for {name}")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Product models ready in {DEST}")


if __name__ == "__main__":
    download()
