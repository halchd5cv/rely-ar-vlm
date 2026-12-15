"""C12 offline equal-resource & cross-method failure synthesis on dev32 (512f)."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = REPO_ROOT / "research/results/baselines_2026"
OUT_DIR = REPO_ROOT / "docs/research/c12-offline"

CORE4 = ("cand_merge", "stc", "vmc", "flux")
ALL_COMPRESSED = ("cand_raw", "cand_merge", "uniform", "stc", "vmc", "flux")

PREDICTION_PATHS: dict[str, Path] = {
    "full_orig": BASE / "native_videos_long32_512f/full_video_native/predictions.jsonl",
    "cand_raw": BASE / "spatial_selector_512f_cap1900/spatial2x2_cap1900/predictions.jsonl",
    "cand_merge": BASE / "spatial2x2_merge_step4/512f_cap1900_merge_only/predictions.jsonl",
    "uniform": BASE / "spatial_selector_512f_cap1900/uniform_cap1900/predictions.jsonl",
    "stc": BASE / "stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/predictions.jsonl",
    "vmc": BASE / "det_96q_and_fa2_run37/vmc_512f_96q_det/predictions.jsonl",
    "flux": BASE / "det_96q_and_fa2_run37/flux_512f_96q_det/predictions.jsonl",
}

SUMMARY_PATHS: dict[str, Path] = {
    "full_orig": BASE / "native_videos_long32_512f/full_video_native/summary.json",
    "cand_raw": BASE / "spatial_selector_512f_cap1900/spatial2x2_cap1900/summary.json",
    "cand_merge": BASE / "spatial2x2_merge_step4/512f_cap1900_merge_only/summary.json",
    "uniform": BASE / "spatial_selector_512f_cap1900/uniform_cap1900/summary.json",
    "stc": BASE / "stage2_baselines_512f_cap1900/stc_gaussian_512f_cap1900/summary.json",
    "vmc": BASE / "det_96q_and_fa2_run37/vmc_512f_96q_det/summary.json",
    "flux": BASE / "det_96q_and_fa2_run37/flux_512f_96q_det/summary.json",
}

PROFILE_PATH = BASE / "profile_512f_dev4/summary/profile_summary.json"
TIMING_PATH = BASE / "interleaved_timing_dev4_run38/summary/timing_summary.json"
DIAG_PATH = BASE / "parity_and_vmc_kv_diag_dev4/summary/diag_summary.json"
RUN42_DIR = BASE / "cycle2_position_controls_dev32_run42"
OQM_SUMMARY = BASE / "cycle2_g2_oqm/orig/summary.json"
OPTC_V2_SUMMARY = BASE / "cycle2_optc_v2/orig/summary.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_96q_predictions(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
    by_key = {(str(r["video_id"]), str(r["question_id"])): r for r in rows}
    if len(rows) != 96 or len(by_key) != 96:
        raise ValueError(f"Expected 96 unique questions in {path}, got {len(rows)}/{len(by_key)}")
    return by_key


def load_run42_shift0(run42_dir: Path) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    arms: dict[str, dict[tuple[str, str], dict[str, Any]]] = {"A1": {}, "A3": {}, "B1": {}, "B3": {}}
    for idx in range(1, 33):
        p = run42_dir / f"video_{idx:02d}.jsonl"
        for line in p.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["shift"] == 0 and r["arm"] in arms:
                arms[r["arm"]][(str(r["video_id"]), str(r["question_id"]))] = r
    for arm, d in arms.items():
        if len(d) != 96:
            raise ValueError(f"Expected 96 shift=0 rows for {arm}, got {len(d)}")
    return arms


def transition_stats(
    ref: dict[tuple[str, str], int],
    cand: dict[tuple[str, str], int],
) -> dict[str, float | int]:
    """Compute F1->C0 (broken) and F0->C1 (corrected) counts and conditional rates."""
    if set(ref) != set(cand):
        raise ValueError("Question key mismatch in transition_stats")
    f1 = f0 = broken = corrected = cand_ok = 0
    for k, r_ok in ref.items():
        c_ok = cand[k]
        cand_ok += c_ok
        if r_ok == 1:
            f1 += 1
            if c_ok == 0:
                broken += 1
        else:
            f0 += 1
            if c_ok == 1:
                corrected += 1
    return {
        "n": len(ref),
        "correct": cand_ok,
        "acc_pct": round(100.0 * cand_ok / len(ref), 2),
        "ref_correct": f1,
        "broken": broken,
        "broken_rate_pct": round(100.0 * broken / f1, 2) if f1 else 0.0,
        "ref_wrong": f0,
        "corrected": corrected,
        "corrected_rate_pct": round(100.0 * corrected / f0, 2) if f0 else 0.0,
    }


def pairwise_broken_overlap(
    preds: dict[str, dict[tuple[str, str], int]],
    ref: dict[tuple[str, str], int],
    methods: tuple[str, ...] = ALL_COMPRESSED,
) -> list[dict[str, Any]]:
    """Compute pairwise broken-question overlap (both_broken, union, Jaccard) on ref==1."""
    broken_sets = {
        m: {k for k, r_ok in ref.items() if r_ok == 1 and preds[m][k] == 0}
        for m in methods
    }
    rows: list[dict[str, Any]] = []
    for a, b in combinations(methods, 2):
        sa, sb = broken_sets[a], broken_sets[b]
        inter = len(sa & sb)
        union = len(sa | sb)
        rows.append(
            {
                "method_a": a,
                "method_b": b,
                "broken_a": len(sa),
                "broken_b": len(sb),
                "both_broken": inter,
                "union": union,
                "jaccard": round(inter / union, 4) if union else 0.0,
            }
        )
    return rows


def build_c12_audit(out_dir: Path = OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    input_files: list[Path] = [
        *PREDICTION_PATHS.values(),
        *SUMMARY_PATHS.values(),
        PROFILE_PATH,
        TIMING_PATH,
        DIAG_PATH,
        OQM_SUMMARY,
        OPTC_V2_SUMMARY,
        *(RUN42_DIR / f"video_{i:02d}.jsonl" for i in range(1, 33)),
    ]

    preds_raw = {k: load_96q_predictions(p) for k, p in PREDICTION_PATHS.items()}
    run42 = load_run42_shift0(RUN42_DIR)
    keys = sorted(preds_raw["full_orig"])
    for k, d in preds_raw.items():
        if sorted(d) != keys:
            raise ValueError(f"Key mismatch for {k}")
    for k in keys:
        if int(run42["A1"][k]["correct"]) != int(preds_raw["full_orig"][k]["correct"]):
            raise ValueError(f"Run 42 A1 shift=0 disagrees with full_orig on {k}")

    correct_map = {m: {k: int(preds_raw[m][k]["correct"]) for k in keys} for m in preds_raw}
    correct_map["full_pos58"] = {k: int(run42["A3"][k]["correct"]) for k in keys}

    summaries = {k: json.loads(p.read_text(encoding="utf8")) for k, p in SUMMARY_PATHS.items()}
    profile = {a["label"]: a for a in json.loads(PROFILE_PATH.read_text(encoding="utf8"))["arms"]}
    timing = {a["label"]: a for a in json.loads(TIMING_PATH.read_text(encoding="utf8"))["arms"]}
    oqm_sum = json.loads(OQM_SUMMARY.read_text(encoding="utf8"))
    optc_sum = json.loads(OPTC_V2_SUMMARY.read_text(encoding="utf8"))

    # Map dev4 profile & timing arms to 96q methods where applicable.
    dev4_map = {
        "cand_merge": ("candidate_512f_cap1900", "Candidate"),
        "stc": ("stc_512f_cap1900", "STC"),
        "vmc": ("vmc_512f_kv1750", "VideoMemComp"),
        "flux": ("flux_512f_s2_m4_sim032", "FluxMem"),
    }

    method_rows: list[dict[str, Any]] = []
    specs = [
        ("full_orig", "reference", 0.0, "Full512 unshifted suffix (pos=25); RTX 6000D/5090 baseline"),
        ("full_pos58", "reference", 0.0, "Full512 suffix shifted +33 (pos=58, Run 42 A3 shift=0)"),
        ("cand_raw", "blind_zero_archive", 0.0, "StreamingZeroProbe spatial2x2 hard_drop cap=1900"),
        ("cand_merge", "blind_zero_archive", 0.0, "StreamingZeroProbe spatial2x2 merge_only cap=1900"),
        ("uniform", "blind_zero_archive", 0.0, "UniformTemporalPruner hard_drop cap=1900"),
        ("stc", "blind_zero_archive", 0.0, "STC gaussian cap=1900 (local Qwen2.5-VL temporal-grid adapt)"),
        ("vmc", "blind_zero_archive", 0.0, "VideoMemComp kv1750 tri_hybrid deterministic"),
        ("flux", "blind_zero_archive", 0.0, "FluxMem (2,4,0.32) deterministic"),
    ]

    for m, cat, extra_mib, note in specs:
        st_orig = transition_stats(correct_map["full_orig"], correct_map[m])
        st_p58 = transition_stats(correct_map["full_pos58"], correct_map[m])
        s = summaries.get(m, {})
        prof_k, tim_k = dev4_map.get(m, (None, None))
        p_arm = profile.get(prof_k) if prof_k else None
        t_arm = timing.get(tim_k) if tim_k else None

        write_ms = (
            round(
                p_arm["vit_ms"]["median"]
                + p_arm["select_or_compress_ms"]["median"]
                + p_arm["merge_ms"]["median"],
                1,
            )
            if p_arm
            else ""
        )
        ans_ms = round(p_arm["prefill_ms"]["median"], 1) if p_arm else ""
        clean_fwd = round(t_arm["forward_ms"]["median"], 1) if t_arm else ""
        proc_kv = 316.42 if m == "vmc" else (round(p_arm["observed_peak_kv_mib_max"], 2) if p_arm else "")

        method_rows.append(
            {
                "method": m,
                "category": cat,
                "extra_archive_mib": extra_mib,
                "final_kv_mean_mib": round(s["mean_kv_mib"], 2) if "mean_kv_mib" in s else "",
                "process_kv_peak_mib": proc_kv,
                "peak_gpu_mib_96q": round(s["max_peak_gpu_mib"], 1) if "max_peak_gpu_mib" in s else "",
                "peak_gpu_mib_dev4": round(t_arm["peak_gpu_mib_max"], 1) if t_arm else "",
                "write_ms_dev4_med": write_ms,
                "answer_prefill_ms_dev4_med": ans_ms,
                "clean_forward_ms_dev4_med": clean_fwd,
                "acc_96q_pct": st_orig["acc_pct"],
                "broken_vs_full_orig": st_orig["broken"],
                "broken_rate_orig_pct": st_orig["broken_rate_pct"],
                "corrected_vs_full_orig": st_orig["corrected"],
                "corrected_rate_orig_pct": st_orig["corrected_rate_pct"],
                "broken_vs_full_pos58": st_p58["broken"],
                "broken_rate_pos58_pct": st_p58["broken_rate_pct"],
                "corrected_vs_full_pos58": st_p58["corrected"],
                "corrected_rate_pos58_pct": st_p58["corrected_rate_pct"],
                "gpu_96q": s.get("gpu_name", "NVIDIA RTX 6000D" if m == "full_pos58" else ""),
                "protocol_note": note,
            }
        )

    # Append query-time archive-backed reference rows (4-shift means from RTX 6000D)
    oqm_ov = oqm_sum["overhead"]["oqm_4bit_raw_1900"]
    method_rows.append(
        {
            "method": "oqm_4bit_raw_1900",
            "category": "query_time_archive_4shift",
            "extra_archive_mib": round((oqm_ov["mean_kv_bytes"] + oqm_ov["mean_group_key_bytes"]) / 2**20, 2),
            "final_kv_mean_mib": "",
            "process_kv_peak_mib": "",
            "peak_gpu_mib_96q": "",
            "peak_gpu_mib_dev4": "",
            "write_ms_dev4_med": round(oqm_ov["mean_write_ms"], 1),
            "answer_prefill_ms_dev4_med": round(oqm_ov["mean_read_ms"], 1),
            "clean_forward_ms_dev4_med": "",
            "acc_96q_pct": round(100.0 * oqm_sum["arms"]["oqm_4bit_raw_1900"]["mean_accuracy"], 2),
            "broken_vs_full_orig": "",
            "broken_rate_orig_pct": "",
            "corrected_vs_full_orig": "",
            "corrected_rate_orig_pct": "",
            "broken_vs_full_pos58": "",
            "broken_rate_pos58_pct": "",
            "corrected_vs_full_pos58": "",
            "corrected_rate_pos58_pct": "",
            "gpu_96q": "NVIDIA RTX 6000D",
            "protocol_note": "4-shift orig mean (not directly comparable to shift=0); 4-bit full KV archive",
        }
    )
    optc_ov = optc_sum["overhead"]["optc_v2_l26_raw_1900"]
    method_rows.append(
        {
            "method": "optc_v2_int4_1900",
            "category": "query_time_archive_4shift",
            "extra_archive_mib": round(optc_ov["mean_archive_bytes_4bit"] / 2**20, 2),
            "final_kv_mean_mib": "",
            "process_kv_peak_mib": "",
            "peak_gpu_mib_96q": "",
            "peak_gpu_mib_dev4": "",
            "write_ms_dev4_med": round(optc_ov["mean_write_ms"], 1),
            "answer_prefill_ms_dev4_med": round(optc_ov["mean_read_ms"], 1),
            "clean_forward_ms_dev4_med": "",
            "acc_96q_pct": round(100.0 * optc_sum["arms"]["optc_v2_l26_raw_1900"]["mean_accuracy"], 2),
            "broken_vs_full_orig": "",
            "broken_rate_orig_pct": "",
            "corrected_vs_full_orig": "",
            "corrected_rate_orig_pct": "",
            "broken_vs_full_pos58": "",
            "broken_rate_pos58_pct": "",
            "corrected_vs_full_pos58": "",
            "corrected_rate_pos58_pct": "",
            "gpu_96q": "NVIDIA RTX 6000D",
            "protocol_note": "4-shift orig mean (not directly comparable to shift=0); INT4 full-feature archive",
        }
    )

    overlap_orig = [dict(ref="full_orig", **r) for r in pairwise_broken_overlap(correct_map, correct_map["full_orig"])]
    overlap_p58 = [dict(ref="full_pos58", **r) for r in pairwise_broken_overlap(correct_map, correct_map["full_pos58"])]

    q_rows: list[dict[str, Any]] = []
    consensus_orig = Counter()
    consensus_p58 = Counter()
    for k in keys:
        c4_orig = sum(1 - correct_map[m][k] for m in CORE4) if correct_map["full_orig"][k] == 1 else -1
        c4_p58 = sum(1 - correct_map[m][k] for m in CORE4) if correct_map["full_pos58"][k] == 1 else -1
        if c4_orig >= 0:
            consensus_orig[c4_orig] += 1
        if c4_p58 >= 0:
            consensus_p58[c4_p58] += 1
        q_rows.append(
            {
                "video_id": k[0],
                "question_id": k[1],
                "task_type": str(run42["A1"][k]["task_type"]),
                "full_orig": correct_map["full_orig"][k],
                "full_pos58": correct_map["full_pos58"][k],
                **{m: correct_map[m][k] for m in ALL_COMPRESSED},
                "core4_broken_orig": c4_orig,
                "core4_broken_pos58": c4_p58,
            }
        )

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "methods.csv", method_rows)
    _write_csv(out_dir / "broken_overlap.csv", overlap_orig + overlap_p58)
    _write_csv(out_dir / "questions_96q.csv", q_rows)

    sha_lines = [
        f"{sha256_bytes(p.read_bytes())}  {p.relative_to(REPO_ROOT).as_posix()}"
        for p in sorted(set(input_files))
    ]
    (out_dir / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n", encoding="utf8", newline="\n")

    summary_payload = {
        "methods": method_rows,
        "core4_broken_consensus_full_orig": {str(i): consensus_orig[i] for i in range(5)},
        "core4_broken_consensus_full_pos58": {str(i): consensus_p58[i] for i in range(5)},
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
    return summary_payload


def main() -> None:
    payload = build_c12_audit()
    print("C12 offline audit written to", OUT_DIR)
    print("Core-4 broken consensus (vs full_orig=45):", payload["core4_broken_consensus_full_orig"])
    print("Core-4 broken consensus (vs full_pos58=62):", payload["core4_broken_consensus_full_pos58"])


if __name__ == "__main__":
    main()
