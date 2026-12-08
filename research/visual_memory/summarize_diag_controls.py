"""Summarizes controlled parity diagnostics for FluxMem (#104) and VideoMemComp KV HWM (#105)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.visual_memory.cloud_vlm import OPTION_LETTERS, _sanitize_json_value  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _index_by_key(rows: Sequence[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(str(r["video_id"]), str(r["question_id"])): r for r in rows}


def compare_two_runs(base_path: Path, cand_path: Path, label: str) -> dict[str, Any]:
    """Compares two prediction JSONL files on hashes, kept tokens, logits, and pred flips."""
    base_map = _index_by_key(_load_jsonl(base_path))
    cand_map = _index_by_key(_load_jsonl(cand_path))
    keys = sorted(set(base_map.keys()) & set(cand_map.keys()))
    if not keys:
        raise ValueError(f"No overlapping keys between {base_path} and {cand_path}")

    max_logit_diff = 0.0
    max_kept_diff = 0
    pred_flips = 0
    hash_fields = (
        "input_ids_sha256_16",
        "vis_feats_sha256_16",
        "kept_indices_sha256_16",
        "compressed_embeds_sha256_16",
    )
    hash_matches = {f: 0 for f in hash_fields}
    hash_present = {f: 0 for f in hash_fields}

    for k in keys:
        b = base_map[k]
        c = cand_map[k]
        if str(b.get("pred")) != str(c.get("pred")):
            pred_flips += 1
        max_kept_diff = max(max_kept_diff, abs(int(b.get("kept_vis_tokens", 0)) - int(c.get("kept_vis_tokens", 0))))
        bl = b.get("option_logits") or {}
        cl = c.get("option_logits") or {}
        for letter in OPTION_LETTERS:
            if letter in bl and letter in cl and bl[letter] is not None and cl[letter] is not None:
                max_logit_diff = max(max_logit_diff, abs(float(bl[letter]) - float(cl[letter])))
        for f in hash_fields:
            if b.get(f) is not None and c.get(f) is not None:
                hash_present[f] += 1
                if b[f] == c[f]:
                    hash_matches[f] += 1

    return {
        "label": label,
        "num_questions": len(keys),
        "pred_flips": int(pred_flips),
        "max_abs_logit_diff": float(max_logit_diff),
        "max_abs_kept_vis_diff": int(max_kept_diff),
        "hash_matches": {
            f: f"{hash_matches[f]}/{hash_present[f]}" if hash_present[f] > 0 else "-"
            for f in hash_fields
        },
    }


def summarize_vmc_kv_events(vmc_prof_path: Path) -> dict[str, Any]:
    """Aggregates per-stage primary KV, deduplicated live KV storage, and max layer length."""
    rows = _load_jsonl(vmc_prof_path)
    stage_stats: dict[str, dict[str, Any]] = {}
    for row in rows:
        events = row.get("observed_kv_events") or []
        for ev in events:
            st = str(ev["stage"])
            bucket = stage_stats.setdefault(
                st,
                {"count": 0, "primary_kv_mib": [], "live_kv_storage_mib": [], "max_layer_kv_len": []},
            )
            bucket["count"] += 1
            bucket["primary_kv_mib"].append(float(ev["primary_kv_mib"]))
            bucket["live_kv_storage_mib"].append(float(ev["live_kv_storage_mib"]))
            bucket["max_layer_kv_len"].append(int(ev["max_layer_kv_len"]))

    per_stage_summary = {}
    for st, b in stage_stats.items():
        per_stage_summary[st] = {
            "events": int(b["count"]),
            "primary_kv_mib_max": float(np.max(b["primary_kv_mib"])),
            "live_kv_storage_mib_max": float(np.max(b["live_kv_storage_mib"])),
            "max_layer_kv_len_max": int(np.max(b["max_layer_kv_len"])),
        }

    return {
        "num_questions": len(rows),
        "final_kv_mib_mean": float(np.mean([float(r["kv_mib"]) for r in rows])) if rows else 0.0,
        "final_kv_mib_max": float(np.max([float(r["kv_mib"]) for r in rows])) if rows else 0.0,
        "primary_peak_kv_mib_mean": float(np.mean([float(r["observed_peak_kv_mib"]) for r in rows])) if rows else 0.0,
        "primary_peak_kv_mib_max": float(np.max([float(r["observed_peak_kv_mib"]) for r in rows])) if rows else 0.0,
        "live_storage_peak_kv_mib_mean": (
            float(np.mean([float(r["observed_peak_live_kv_storage_mib"]) for r in rows])) if rows else 0.0
        ),
        "live_storage_peak_kv_mib_max": (
            float(np.max([float(r["observed_peak_live_kv_storage_mib"]) for r in rows])) if rows else 0.0
        ),
        "final_max_layer_kv_len_max": int(max(int(r["final_max_layer_kv_len"]) for r in rows)) if rows else 0,
        "observed_peak_max_layer_kv_len_max": (
            int(max(int(r["observed_peak_max_layer_kv_len"]) for r in rows)) if rows else 0
        ),
        "observed_peak_max_layer_kv_stages": sorted(
            {str(r["observed_peak_max_layer_kv_stage"]) for r in rows if r.get("observed_peak_max_layer_kv_stage")}
        ),
        "observed_peak_live_kv_storage_stages": sorted(
            {str(r["observed_peak_live_kv_storage_stage"]) for r in rows if r.get("observed_peak_live_kv_storage_stage")}
        ),
        "allocator_peak_gpu_mib_max": float(max(float(r.get("peak_gpu_mib", 0.0)) for r in rows)) if rows else 0.0,
        "per_stage": per_stage_summary,
    }


def _parse_pair(spec: str) -> tuple[str, Path, Path]:
    if "=" not in spec or "::" not in spec.split("=", 1)[1]:
        raise ValueError(f"Expected LABEL=BASE_PATH::CAND_PATH, got {spec!r}")
    label, rest = spec.split("=", 1)
    base_str, cand_str = rest.split("::", 1)
    return label.strip(), Path(base_str.strip()), Path(cand_str.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize FluxMem & VMC controlled diagnostics")
    parser.add_argument("--pair", action="append", default=[], help="LABEL=BASE_JSONL::CAND_JSONL")
    parser.add_argument("--vmc-prof", type=Path, default=None, help="VMC profile predictions.jsonl with observed_kv_events")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    comparisons = [compare_two_runs(b, c, lbl) for lbl, b, c in (_parse_pair(p) for p in args.pair)]
    vmc_kv = summarize_vmc_kv_events(args.vmc_prof) if args.vmc_prof is not None and args.vmc_prof.is_file() else None

    report = {"comparisons": comparisons, "vmc_kv_events_summary": vmc_kv}
    lines = ["# Controlled Parity & VMC Process-KV Diagnostic Report", ""]
    if comparisons:
        lines.extend(
            [
                "## 1. Pairwise Controlled Comparisons",
                "",
                "| Comparison | Q | Pred Flips | Max |ΔLogit| | Max |ΔKeptVis| | Input Hash | VisFeats Hash | KeptIdx Hash | CompEmbeds Hash |",
                "|---|---:|---:|---:|---:|---|---|---|---|",
            ]
        )
        for c in comparisons:
            hm = c["hash_matches"]
            lines.append(
                f"| `{c['label']}` | `{c['num_questions']}` | `{c['pred_flips']}` | "
                f"`{c['max_abs_logit_diff']:.6f}` | `{c['max_abs_kept_vis_diff']}` | "
                f"`{hm['input_ids_sha256_16']}` | `{hm['vis_feats_sha256_16']}` | "
                f"`{hm['kept_indices_sha256_16']}` | `{hm['compressed_embeds_sha256_16']}` |"
            )

    if vmc_kv is not None:
        lines.extend(
            [
                "",
                "## 2. VideoMemComp Process-KV Breakdown (Primary vs Deduplicated Live Storage vs Allocator)",
                "",
                f"- Final Primary KV (mean / max): `{vmc_kv['final_kv_mib_mean']:.2f} / {vmc_kv['final_kv_mib_max']:.2f} MiB`",
                f"- Observed Primary Peak KV (mean / max): `{vmc_kv['primary_peak_kv_mib_mean']:.2f} / {vmc_kv['primary_peak_kv_mib_max']:.2f} MiB`",
                f"- Observed Live KV Storage Peak (mean / max): `{vmc_kv['live_storage_peak_kv_mib_mean']:.2f} / {vmc_kv['live_storage_peak_kv_mib_max']:.2f} MiB` (stages: `{','.join(vmc_kv['observed_peak_live_kv_storage_stages'])}`)",
                f"- Final vs Observed Peak Max-Layer Len: `{vmc_kv['final_max_layer_kv_len_max']}` vs `{vmc_kv['observed_peak_max_layer_kv_len_max']}` (stages: `{','.join(vmc_kv['observed_peak_max_layer_kv_stages'])}`)",
                f"- PyTorch Allocator Peak GPU (max): `{vmc_kv['allocator_peak_gpu_mib_max']:.1f} MiB`",
                "",
                "| Stage | Events | Max Primary KV (MiB) | Max Live KV Storage (MiB) | Max Layer Len |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for st, sv in vmc_kv["per_stage"].items():
            lines.append(
                f"| `{st}` | `{sv['events']}` | `{sv['primary_kv_mib_max']:.2f}` | "
                f"`{sv['live_kv_storage_mib_max']:.2f}` | `{sv['max_layer_kv_len_max']}` |"
            )

    md = "\n".join(lines) + "\n"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "diag_summary.json").write_text(
        json.dumps(_sanitize_json_value(report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "DIAG_REPORT.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
