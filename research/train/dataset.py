"""Cross-source three-view dataset and feature cache for Causal-GLA training."""
import csv
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "data"))
sys.path.insert(0, str(ROOT / "research" / "methods"))

from inference_contract import hf_feature_contract, onnx_feature_contract
from product_vision import PROMPTS, opaque_image, read_image
from causal_tde import compose_counterfactual_context, extract_three_views
from collect_train import verify_disjoint

KNOWN_CLASSES = [c for c in PROMPTS if c != "other"]


class CachedThreeViewDataset(Dataset):
    """In-memory dataset of pre-extracted (e_full, e_fg, e_ctx, label_idx, is_known)."""

    def __init__(self, payload):
        self.e_full = torch.as_tensor(payload["e_full"], dtype=torch.float32)
        self.e_fg = torch.as_tensor(payload["e_fg"], dtype=torch.float32)
        self.e_ctx = torch.as_tensor(payload["e_ctx"], dtype=torch.float32)
        self.targets = torch.as_tensor(payload["targets"], dtype=torch.long)
        self.is_known = torch.as_tensor(payload["is_known"], dtype=torch.bool)
        self.domains = payload["domains"]
        self.sample_ids = payload.get("sample_ids")

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (
            self.e_full[idx],
            self.e_fg[idx],
            self.e_ctx[idx],
            self.targets[idx],
            self.is_known[idx],
        )


def _as_tensor(out):
    """Unwrap transformers 4.x Tensor or 5.x BaseModelOutputWithPooling."""
    if isinstance(out, torch.Tensor):
        return out
    pooled = getattr(out, "pooler_output", None)
    return pooled if pooled is not None else out[0]


@torch.no_grad()
def extract_backbone_features(
    manifest_path, data_root, model, processor, device="cuda", test_manifest=None, ccc_views=0, seed=42, held_out_ids=()
):
    """Extract L2-normalized 3-view visual features + frozen PROMPTS text features.

    When ccc_views > 0, synthesizes `ccc_views` Counterfactual Context Composited (CCC)
    cluttered views per known sample (pairing clean foreground teacher `e_fg` with cluttered
    full view `e_ccc` and pure background `e_bg`).
    """
    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if test_manifest is not None:
        verify_disjoint(rows, test_manifest)

    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
    offsets = np.cumsum([0] + [len(items) for items in PROMPTS.values()]).tolist()
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    t_emb = _as_tensor(model.get_text_features(**text_inputs))
    t_emb = torch.nn.functional.normalize(t_emb.float(), dim=-1).cpu()

    # Load a small pool of donor OOD images as realistic background clutter sources for CCC
    rng = np.random.default_rng(seed)
    donor_images = []
    if ccc_views > 0:
        for row in rows:
            if row["label"] not in KNOWN_CLASSES and row["id"] not in held_out_ids:
                p = ROOT / row["path"]
                if not p.exists():
                    p = Path(data_root) / row["path"]
                if p.exists():
                    with p.open("rb") as stream:
                        donor_images.append(opaque_image(read_image(SimpleNamespace(stream=stream))))
                if len(donor_images) >= 120:
                    break

    e_full_list, e_fg_list, e_ctx_list, targets, is_known, domains, sample_ids = [], [], [], [], [], [], []
    for idx, row in enumerate(rows, 1):
        p = ROOT / row["path"]
        if not p.exists():
            p = Path(data_root) / row["path"]
        with p.open("rb") as stream:
            img = read_image(SimpleNamespace(stream=stream))
        rgb, fg_img, ctx_img, _, _ = extract_three_views(img)

        lbl = row["label"]
        known_flag = lbl in KNOWN_CLASSES
        target_idx = KNOWN_CLASSES.index(lbl) if known_flag else -1
        dom = row.get("domain", "default")

        images_batch = [rgb, fg_img, ctx_img]
        if known_flag and ccc_views > 0 and row["id"] not in held_out_ids:
            for _ in range(ccc_views):
                ccc_img, bg_img = compose_counterfactual_context(img, rng=rng, donor_images=donor_images)
                images_batch.extend([ccc_img, bg_img])

        vis_inputs = processor(images=images_batch, return_tensors="pt").to(device)
        v_emb = _as_tensor(model.get_image_features(**vis_inputs))
        v_emb = torch.nn.functional.normalize(v_emb.float(), dim=-1).cpu()

        # Original 3-view sample
        e_full_list.append(v_emb[0])
        e_fg_list.append(v_emb[1])
        e_ctx_list.append(v_emb[2])
        targets.append(target_idx)
        is_known.append(known_flag)
        domains.append(dom)
        sample_ids.append(row["id"])

        # Counterfactual Context Composited (CCC) augmented samples sharing clean foreground teacher v_emb[1]
        if known_flag and ccc_views > 0 and row["id"] not in held_out_ids:
            for k in range(ccc_views):
                e_full_list.append(v_emb[3 + 2 * k])
                e_fg_list.append(v_emb[1])
                e_ctx_list.append(v_emb[4 + 2 * k])
                targets.append(target_idx)
                is_known.append(True)
                domains.append("ccc-context")
                sample_ids.append(f"{row['id']}#ccc{k + 1}")

        if idx % 100 == 0 or idx == len(rows):
            print(f"[features {idx}/{len(rows)}] {row['id']} (total_samples={len(targets)})", flush=True)

    return {
        "feature_contract": hf_feature_contract(processor, model.config._name_or_path),
        "e_full": torch.stack(e_full_list),
        "e_fg": torch.stack(e_fg_list),
        "e_ctx": torch.stack(e_ctx_list),
        "targets": torch.tensor(targets, dtype=torch.long),
        "is_known": torch.tensor(is_known, dtype=torch.bool),
        "domains": domains,
        "sample_ids": sample_ids,
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "text_embeds": t_emb,
        "prompt_offsets": offsets,
    }


def extract_onnx_features(manifest_path, data_root, test_manifest=None):
    """Extract 3-view visual + text features directly from production INT8 ONNX models.

    Eliminates FP32->INT8 quantization drift and center-crop vs square-pad preprocessing
    skew by training CausalGLAAdapter natively inside the production ONNX embedding space.
    """
    from product_vision import MODEL_DIR, ProductClassifier
    from causal_tde import CausalTDEExtractor

    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if test_manifest is not None:
        verify_disjoint(rows, test_manifest)

    ext = CausalTDEExtractor(ProductClassifier(MODEL_DIR, mode="zeroshot", use_fp32=False, preprocess="pad"))
    ext.classifier.load()
    offsets = np.cumsum([0] + [len(items) for items in PROMPTS.values()]).tolist()
    t_emb = torch.as_tensor(ext.classifier.text, dtype=torch.float32)

    e_full_list, e_fg_list, e_ctx_list, targets, is_known, domains, sample_ids = [], [], [], [], [], [], []
    for idx, row in enumerate(rows, 1):
        p = ROOT / row["path"]
        if not p.exists():
            p = Path(data_root) / row["path"]
        with p.open("rb") as stream:
            img = read_image(SimpleNamespace(stream=stream))
        rgb, fg_img, ctx_img, reliable, _ = extract_three_views(img)

        e_full = ext.encode_embedding(rgb)
        if reliable:
            e_fg = ext.encode_embedding(fg_img)
            e_ctx = ext.encode_embedding(ctx_img)
        else:
            e_fg = e_full
            e_ctx = np.zeros_like(e_full)

        e_full_list.append(torch.as_tensor(e_full, dtype=torch.float32))
        e_fg_list.append(torch.as_tensor(e_fg, dtype=torch.float32))
        e_ctx_list.append(torch.as_tensor(e_ctx, dtype=torch.float32))

        lbl = row["label"]
        known_flag = lbl in KNOWN_CLASSES
        targets.append(KNOWN_CLASSES.index(lbl) if known_flag else -1)
        is_known.append(known_flag)
        domains.append(row.get("domain", "default"))
        sample_ids.append(row["id"])
        if idx % 100 == 0 or idx == len(rows):
            print(f"[onnx-features {idx}/{len(rows)}] {row['id']}", flush=True)

    return {
        "feature_contract": onnx_feature_contract(False, "pad"),
        "e_full": torch.stack(e_full_list),
        "e_fg": torch.stack(e_fg_list),
        "e_ctx": torch.stack(e_ctx_list),
        "targets": torch.tensor(targets, dtype=torch.long),
        "is_known": torch.tensor(is_known, dtype=torch.bool),
        "domains": domains,
        "sample_ids": sample_ids,
        "manifest_sha256": hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(),
        "text_embeds": t_emb,
        "prompt_offsets": offsets,
    }
