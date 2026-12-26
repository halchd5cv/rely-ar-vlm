"""C78 offline result analyzer and Markdown report generator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.visual_memory import c74, c78, c78_design as design


def _fmt_pp(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:+.2f} pp"


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}%"


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "—"
    return f"[{ci[0] * 100.0:+.2f}, {ci[1] * 100.0:+.2f}]"


def _fmt_num(val: float | None, digits: int = 1) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_med_range(stat: dict | None, digits: int = 1) -> str:
    if not stat:
        return "—"
    return f"{stat['median']:.{digits}f} [{stat['min']:.{digits}f}, {stat['max']:.{digits}f}]"


def build_report_md(meta: dict, summary: dict, alignment: dict | None = None) -> str:
    lines: list[str] = []
    is_smoke = bool(meta.get("is_smoke", False))
    ref = summary["accuracy"]["uniform_512_kv"]["video_equal_tie_fraction"]
    lines.append(f"# C78 `Uniform-512 + Slim12` 极简低 KV 与独立端到端 Pareto 报告{'（SMOKE TEST）' if is_smoke else ''}")
    lines.append("")
    lines.append(
        f"- **数据集**：`{summary['dataset']}`（`N = {summary['n_videos']}` 视频 / "
        f"`{summary['n_questions']}` 题，非劣效边界 `−{summary['non_inferiority_margin']*100:.2f} pp` vs `uniform_512_kv`）"
    )
    lines.append(f"- **模型 / GPU / commit**：`{meta.get('model')}` / `{meta.get('gpu')}` / `{meta.get('commit')}`")
    lines.append(f"- **Manifest SHA-256**：`{meta.get('manifest_sha256')}`")
    lines.append("")

    # Table 1: 9-arm standalone summary
    ms = summary["timing"]["measured_shared"]
    lines.append("## 1. 9 臂总表（每臂独立前缀写入，零共享 `full_kv` 池）")
    lines.append("")
    lines.append(
        f"共享视觉编码（180 视频均值/中位数）：`encode_s = {_fmt_num(ms['mean_encode_s'], 3)} / {_fmt_num(ms['median_encode_s'], 3)} s`，"
        f"编码峰值分配 `{_fmt_num(ms['max_peak_gpu_encode_alloc_mib'], 0)} MiB`（预留 `{_fmt_num(ms['max_peak_gpu_encode_reserved_mib'], 0)} MiB`）。"
    )
    lines.append("")
    lines.append(
        "| 实验臂 | `ve_tie` | `Δ` vs `u512` | `ve_strict` | `ve_margin` | `q_tie` | 视觉 KV (MiB) | `select_ms` | `write_ms` | `score_ms` | `slice_ms` | `read_ms` | 独立写峰值 (MiB) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in design.ARMS:
        st = summary["accuracy"][arm]
        tm = summary["timing"]["measured_per_arm"][arm]
        d_ref = st["video_equal_tie_fraction"] - ref
        lines.append(
            f"| `{arm}` | {_fmt_pct(st['video_equal_tie_fraction'])} | {_fmt_pp(d_ref)} | "
            f"{_fmt_pct(st['video_equal_strict'])} | {st['video_equal_margin']:+.4f} | "
            f"{_fmt_pct(st['question_level_tie_fraction'])} | {_fmt_num(st['mean_visual_kv_mib'], 2)} | "
            f"{_fmt_num(tm['mean_select_ms'], 1)} | {_fmt_num(tm['mean_write_ms'], 1)} | "
            f"{_fmt_num(tm['mean_score_ms'], 1)} | {_fmt_num(tm['mean_slice_ms'], 1)} | "
            f"{_fmt_num(tm['mean_read_ms'], 1)} | {_fmt_num(tm['max_peak_gpu_write_alloc_mib'], 0)} |"
        )
    lines.append("")

    # Table 2: Standalone cyclic-interleaved E2E benchmark
    e2e = summary.get("e2e_benchmark")
    if e2e and e2e.get("arms"):
        lines.append(
            f"## 2. 独立端到端（含 ViT）交错测速与峰值显存（`{len(e2e['videos'])}` 视频 × `{e2e['rounds']}` 轮循环平衡）"
        )
        lines.append("")
        lines.append("| 实验臂 | 视觉 KV | `encode_ms` 中位数 [范围] | `LM写合计_ms` 中位数 [范围] | `read_ms` | `E2E总_1q_ms` 中位数 [范围] | E2E加速 | LM写加速 | 独立E2E峰值分配 (MiB) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm in design.E2E_BENCH_ARMS:
            st = e2e["arms"].get(arm)
            if not st:
                continue
            sp_tot = "—" if st["e2e_total_speedup_vs_full"] is None else f"{st['e2e_total_speedup_vs_full']:.2f}x"
            sp_lm = "—" if st["e2e_lm_write_speedup_vs_full"] is None else f"{st['e2e_lm_write_speedup_vs_full']:.2f}x"
            lines.append(
                f"| `{arm}` | {st['visual_kv_mib']:.2f} | {_fmt_med_range(st['e2e_encode_ms'], 1)} | "
                f"{_fmt_med_range(st['e2e_lm_write_total_ms'], 1)} | {_fmt_num(st['e2e_read_ms']['median'], 1)} | "
                f"{_fmt_med_range(st['e2e_total_1q_ms'], 1)} | {sp_tot} | {sp_lm} | "
                f"{_fmt_med_range(st['e2e_peak_alloc_mib'], 0)} |"
            )
        lines.append("")

    # Table 3: Gate 1 Non-Inferiority
    lines.append(f"## 3. 门禁一：相对 `uniform_512_kv` 的非劣效检验（边界 `−{summary['non_inferiority_margin']*100:.2f} pp`）")
    lines.append("")
    lines.append("| 对比 | `Δ` (pp) | 95% CI (pp) | `p` | LOO 范围 (pp) | `W/T/L` | 通过 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for label, comp in summary["gate1_non_inferiority"].items():
        ni = comp["non_inferiority"]
        lovo = (
            f"[{comp['leave_one_video_out_min_delta']*100:+.2f}, {comp['leave_one_video_out_max_delta']*100:+.2f}]"
            if comp["leave_one_video_out_min_delta"] is not None
            else "—"
        )
        lines.append(
            f"| `{label}` | {_fmt_pp(comp['delta'])} | {_fmt_ci(comp['ci95'])} | "
            f"`{comp['p_sign_flip']:.5f}` | {lovo} | `{comp['wins']}/{comp['ties']}/{comp['losses']}` | "
            f"{'PASS' if ni['passed'] else 'FAIL'} |"
        )
    lines.append("")

    # Table 4: F1 & F2 Holm families
    lines.append("## 4. 同预算优势与机制消融（各族独立 Holm 校正）")
    lines.append("")
    for title, key, hkey in (
        ("F1：同 `12 MiB` / 低预算 `14 MiB` 均匀基线对比（`m = 4`）", "f1_matched_budget_vs_uniform", "holm_p_f1"),
        ("F2：敏感层保护 / 注意力必要性 / 浅层减半代价（`m = 4`）", "f2_mechanistic_ablations", "holm_p_f2"),
    ):
        lines.append(f"### {title}")
        lines.append("| 对比 | `Δ` (pp) | 95% CI (pp) | `p` | `holm_p` | `W/T/L` | LOO 范围 (pp) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, comp in summary[key].items():
            lovo = (
                f"[{comp['leave_one_video_out_min_delta']*100:+.2f}, {comp['leave_one_video_out_max_delta']*100:+.2f}]"
                if comp["leave_one_video_out_min_delta"] is not None
                else "—"
            )
            lines.append(
                f"| `{label}` | {_fmt_pp(comp['delta'])} | {_fmt_ci(comp['ci95'])} | "
                f"`{comp['p_sign_flip']:.5f}` | `{comp[hkey]:.5f}` | "
                f"`{comp['wins']}/{comp['ties']}/{comp['losses']}` | {lovo} |"
            )
        lines.append("")

    # Table 5: C77 alignment
    if alignment:
        lines.append("## 5. C77 双锚零漂移对齐")
        lines.append("")
        lines.append("| 锚臂 | 行数 | `mask_hash` | `position_hash` | KV 匹配 | `max|Δlogit|` | `mean|Δlogit|` | 翻转 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for arm, al in alignment["arms"].items():
            lines.append(
                f"| `{arm}` | {al['n_rows']} | {al['mask_hash_matches']}/{al['n_rows']} | "
                f"{al['position_hash_matches']}/{al['n_rows']} | {al['kv_matches']}/{al['n_rows']} | "
                f"{al['max_abs_logit_diff']:.4f} | {al['mean_abs_logit_diff']:.4f} | {al['prediction_flips']} |"
            )
        lines.append("")

    dd = summary["decision_diagnostics"]
    lines.append("## 6. 预注册四路由判定")
    lines.append("")
    lines.append(f"- **`route`**: **`{dd['route']}`**")
    lines.append(f"- `g1a_inflight16_non_inferior`: `{dd['g1a_inflight16_non_inferior']}`")
    lines.append(f"- `g1b_slim12_uni_non_inferior`: `{dd['g1b_slim12_uni_non_inferior']}`")
    lines.append(f"- `g1c_slim12_attn_non_inferior`: `{dd['g1c_slim12_attn_non_inferior']}`")
    lines.append(f"- `m1_sensitive_layer_confirmed`: `{dd['m1_sensitive_layer_confirmed']}`")
    lines.append(f"- `m2_orig_slim12_significantly_better`: `{dd['m2_orig_slim12_significantly_better']}`")
    lines.append(f"- `m3_light_attn_confirmed`: `{dd['m3_light_attn_confirmed']}`")
    lines.append(f"- 下一步：{dd['next_action']}")
    lines.append("")
    return "\n".join(lines)


def analyze(
    source: Path,
    *,
    out_md: Path | None = None,
    out_json: Path | None = None,
) -> dict:
    meta, cases = c74._load_cases_from_source(source)
    e2e_bench = None
    alignment = None
    if source.is_dir():
        if (source / "e2e_benchmark.json").is_file():
            e2e_bench = json.loads((source / "e2e_benchmark.json").read_bytes())
        if (source / "c77_alignment.json").is_file():
            alignment = json.loads((source / "c77_alignment.json").read_bytes())
    summary = c78.summarize(cases, e2e_benchmark=e2e_bench, is_smoke=bool(meta.get("is_smoke", False)))
    md = build_report_md(meta, summary, alignment=alignment)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C78 offline analyzer & Markdown report generator")
    parser.add_argument("source", type=Path, help="C78 output directory or .tar.gz archive")
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    out_md = args.out_md or (args.source / "C78_REPORT.md" if args.source.is_dir() else args.source.with_suffix(".REPORT.md"))
    out_json = args.out_json or (args.source / "analysis.json" if args.source.is_dir() else None)
    analyze(args.source, out_md=out_md, out_json=out_json)
    print(f"C78 report written to {out_md}")


if __name__ == "__main__":
    main()
