"""Cross-source three-view dataset and feature cache for Causal-GLA training."""
import csv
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

from product_vision import PROMPTS, read_image
from causal_tde import extract_three_views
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
def extract_backbone_features(manifest_path, data_root, model, processor, device="cuda", test_manifest=None):
    """Extract L2-normalized 3-view visual features + frozen PROMPTS text features."""
    with Path(manifest_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if test_manifest is not None:
        verify_disjoint(rows, test_manifest)

    prompts = ["a photo of " + item for items in PROMPTS.values() for item in items]
    offsets = np.cumsum([0] + [len(items) for items in PROMPTS.values()]).tolist()
    text_inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    t_emb = _as_tensor(model.get_text_features(**text_inputs))
    t_emb = torch.nn.functional.normalize(t_emb.float(), dim=-1).cpu()

    e_full_list, e_fg_list, e_ctx_list, targets, is_known, domains = [], [], [], [], [], []
    for idx, row in enumerate(rows, 1):
        p = ROOT / row["path"]
        if not p.exists():
            p = Path(data_root) / row["path"]
        with p.open("rb") as stream:
            img = read_image(SimpleNamespace(stream=stream))
        rgb, fg_img, ctx_img, _, _ = extract_three_views(img)

        vis_inputs = processor(images=[rgb, fg_img, ctx_img], return_tensors="pt").to(device)
        v_emb = _as_tensor(model.get_image_features(**vis_inputs))
        v_emb = torch.nn.functional.normalize(v_emb.float(), dim=-1).cpu()

        e_full_list.append(v_emb[0])
        e_fg_list.append(v_emb[1])
        e_ctx_list.append(v_emb[2])

        lbl = row["label"]
        known_flag = lbl in KNOWN_CLASSES
        targets.append(KNOWN_CLASSES.index(lbl) if known_flag else -1)
        is_known.append(known_flag)
        domains.append(row.get("domain", "default"))
        if idx % 100 == 0 or idx == len(rows):
            print(f"[features {idx}/{len(rows)}] {row['id']}", flush=True)

    return {
        "e_full": torch.stack(e_full_list),
        "e_fg": torch.stack(e_fg_list),
        "e_ctx": torch.stack(e_ctx_list),
        "targets": torch.tensor(targets, dtype=torch.long),
        "is_known": torch.tensor(is_known, dtype=torch.bool),
        "domains": domains,
        "text_embeds": t_emb,
        "prompt_offsets": offsets,
    }
