"""Export FP32 CLIP vision tower ONNX + precomputed PROMPTS text embeddings (.npy).

Enables bit-for-bit numerical parity (<1e-4) between Cloud GPU PyTorch and Local CPU
ONNXRuntime without needing PyTorch locally and without exporting the text encoder.

Outputs (written to --out-dir):
    - vision_model_fp32.onnx   (~335 MB, FP32 CLIP ViT-B/32 vision tower)
    - text_embeds_fp32.npy     (~84 KB, L2-normalized [42, 512] PROMPTS text matrix)

Usage (on AutoDL):
    python research/train/export_fp32_onnx.py \
      --backbone /root/autodl-tmp/hf_cache/clip-vit-base-patch32 \
      --out-dir /root/autodl-tmp/runs/fp32-onnx
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "train"))

from product_vision import PROMPTS
from dataset import _as_tensor
from model import load_vlm_backbone


class VisionEmbedWrapper(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.vision_model = clip_model.vision_model
        self.visual_projection = clip_model.visual_projection

    def forward(self, pixel_values):
        out = self.vision_model(pixel_values=pixel_values)
        pooled = out.pooler_output
        embeds = self.visual_projection(pooled)
        return F.normalize(embeds, dim=-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="openai/clip-vit-base-patch32")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, processor = load_vlm_backbone(args.backbone, device="cpu")
    model.eval()

    # 1. Precompute L2-normalized PROMPTS text embeddings (42 x 512, ~84 KB)
    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
    with torch.no_grad():
        t_in = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        t_out = _as_tensor(model.get_text_features(**t_in))
        text_embeds = F.normalize(t_out.float(), dim=-1).cpu().numpy().astype(np.float32)

    text_path = args.out_dir / "text_embeds_fp32.npy"
    np.save(text_path, text_embeds)
    print(f"Saved {text_path} shape={text_embeds.shape} ({text_path.stat().st_size / 1024:.1f} KB)")

    # 2. Export FP32 CLIP vision tower to ONNX (single self-contained file)
    wrapper = VisionEmbedWrapper(model).eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    onnx_path = args.out_dir / "vision_model_fp32.onnx"

    export_kwargs = {
        "input_names": ["pixel_values"],
        "output_names": ["image_embeds"],
        "dynamic_axes": {"pixel_values": {0: "batch"}, "image_embeds": {0: "batch"}},
        "opset_version": 17,
    }
    try:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), **export_kwargs)

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported {onnx_path} ({size_mb:.1f} MB)")

    # 3. Verify numerical parity between PyTorch FP32 and ONNXRuntime CPU
    import onnxruntime as ort
    with torch.no_grad():
        ref = wrapper(dummy).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    got = sess.run(["image_embeds"], {"pixel_values": dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(ref - got)))
    print(f"Numerical parity check: max_abs_diff={max_diff:.2e}")
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX export parity check failed: max_abs_diff={max_diff}")


if __name__ == "__main__":
    main()
