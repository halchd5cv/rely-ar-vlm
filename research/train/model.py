"""Backbone loader and lightweight Causal-GLA Residual Adapter (PyTorch).

Product default architecture:
    f_theta(e_v) = unit( e_v + res_scale * W_2( ReLU(W_1 e_v + b_1) ) + res_scale * b_2 )

Keeps adapted visual embeddings in the frozen CLIP PROMPTS text-embedding space
so zero-shot open-vocabulary category expansion and <2ms ONNX CPU overhead are preserved.
"""
from pathlib import Path

import numpy as np
import json
from inference_contract import resolve_inference_gamma
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalGLAAdapter(nn.Module):
    """Lightweight bottleneck residual adapter staying in frozen VLM text space."""

    def __init__(self, embed_dim=512, hidden_dim=128, dropout=0.1, init_scale=0.1, init_logit_scale=100.0):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.log_logit_scale = nn.Parameter(torch.tensor(float(np.log(init_logit_scale))))

    def forward(self, emb):
        h = self.drop(F.relu(self.fc1(emb)))
        delta = self.fc2(h)
        return F.normalize(emb + self.res_scale * delta, dim=-1)

    @property
    def logit_scale(self):
        return torch.clamp(self.log_logit_scale.exp(), min=10.0, max=200.0)

    def category_logits(self, emb, text_embeds, prompt_offsets):
        """Compute per-category max-prompt scaled cosine logits."""
        adapted = self.forward(emb)
        sims = adapted @ text_embeds.T  # [B, P]
        groups = []
        for start, end in zip(prompt_offsets[:-1], prompt_offsets[1:]):
            groups.append(sims[:, start:end].max(dim=-1).values)
        return self.logit_scale * torch.stack(groups, dim=-1), adapted

    def export_npz(
        self,
        out_path,
        prior_src=None,
        prior_zs=None,
        gamma_src=0.5,
        gamma_src_infer=None,
        gamma_zs=0.5,
        lambda_zs=1.0,
        calibration=None,
        feature_contract=None,
    ):
        """Export lightweight NumPy weights (~470 KB) for CPU ONNX ProductClassifier."""
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        g_infer = resolve_inference_gamma(gamma_src, gamma_src_infer)
        payload = {
            "w1": self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "w2": self.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
            "res_scale": np.array(float(self.res_scale.detach().cpu().item()), dtype=np.float32),
            "logit_scale": np.array(float(self.logit_scale.detach().cpu().item()), dtype=np.float32),
            "gamma_src": np.array(float(gamma_src), dtype=np.float32),
            "gamma_src_infer": np.array(g_infer, dtype=np.float32),
            "gamma_zs": np.array(float(gamma_zs), dtype=np.float32),
            "lambda_zs": np.array(float(lambda_zs), dtype=np.float32),
        }
        if feature_contract is not None:
            payload["feature_contract"] = np.array(json.dumps(feature_contract, sort_keys=True))
        if prior_src is not None:
            payload["prior_src"] = np.asarray(prior_src, dtype=np.float32)
        if prior_zs is not None:
            payload["prior_zs"] = np.asarray(prior_zs, dtype=np.float32)
        if calibration:
            for key in ("temperature", "w_msp", "energy_temp", "tau_ood", "min_margin"):
                if key in calibration:
                    payload[key] = np.array(float(calibration[key]), dtype=np.float32)
        np.savez_compressed(out_path, **payload)
        return out_path


def load_vlm_backbone(backbone_name="openai/clip-vit-base-patch32", device="cuda"):
    """Load frozen HuggingFace CLIP / SigLIP backbone (supports larger models seamlessly)."""
    from transformers import AutoModel, AutoProcessor

    processor = AutoProcessor.from_pretrained(backbone_name)
    model = AutoModel.from_pretrained(backbone_name)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    return model, processor
