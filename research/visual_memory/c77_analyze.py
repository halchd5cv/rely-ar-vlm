"""C77 offline result analyzer and Markdown report generator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.visual_memory import c74, c77, c77_design as design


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


def _fmt_speedup(val: float | None) -> str:
    return "—" if val is None else f"{val:.2f}x"


def build_report_md(meta: dict, summary: dict, alignment: dict | None = None) -> str:
    lines: list[str] = []
    is_smoke = bool(meta.get("is_smoke", False))
    uni = summary["accuracy"]["kv_uni28_grid_512"]["video_equal_tie_fraction"]
    lines.append(f"# C77 算法收益与联合削减门禁报告{'（SMOKE TEST）' if is_smoke else ''}")
    lines.append("")
    lines.append(
        f"- **数据集**：`{summary['dataset']}`（`N = {summary['n_videos']}` 视频 / "
        f"`{summary['n_questions']}` 题，等预算基准 `{summary['total_equal_budget']}` 层-token = `28.00 MiB`，"
        f"非劣效边界 `−{summary['non_inferiority_margin']*100:.2f} pp`）"
    )
    lines.append(f"- **模型 / GPU / commit**：`{meta.get('model')}` / `{meta.get('gpu')}` / `{meta.get('commit')}`")
    lines.append(f"- **Manifest SHA-256**：`{meta.get('manifest_sha256')}`")
    lines.append("")

    # Table 1: 12-arm overview with real measured KV & timings
    ms = summary["timing"]["measured_shared"]
    lines.append("## 1. 12 臂总表（主指标 `video_equal_tie_fraction`，全实测耗时）")
    lines.append("")
    lines.append(
        f"共享实测：`encode_s = {_fmt_num(ms['mean_encode_s'], 3)} / {_fmt_num(ms['median_encode_s'], 3)} s`，"
        f"`full_write = {_fmt_num(ms['mean_shared_full_write_ms'], 1)} ms`，"
        f"`inflight16_write = {_fmt_num(ms['mean_measured_inflight16_write_ms'], 1)} ms` "
        f"（`L0–15 = {_fmt_num(ms['mean_write_l0_15_ms'], 1)} ms` + `wrap16–27 = {_fmt_num(ms['mean_wrap_l16_27_ms'], 1)} ms`），"
        f"`score_full / score_L0–15 = {_fmt_num(ms['mean_shared_score_ms'], 1)} / {_fmt_num(ms['mean_score_l0_15_ms'], 1)} ms`。"
    )
    lines.append("")
    lines.append(
        "| 实验臂 | `ve_tie` | `Δ` vs `uni28` | `ve_margin` | `q_tie` | 视觉 KV (MiB) | `write_ms` | `evict_ms` | `read_ms` | LM写加速 | 含ViT总写加速 | 活跃格覆盖 |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in design.ARMS:
        st = summary["accuracy"][arm]
        tm = summary["timing"]["measured_per_arm"][arm]
        d_uni = st["video_equal_tie_fraction"] - uni
        lines.append(
            f"| `{arm}` | {_fmt_pct(st['video_equal_tie_fraction'])} | {_fmt_pp(d_uni)} | "
            f"{st['video_equal_margin']:+.4f} | {_fmt_pct(st['question_level_tie_fraction'])} | "
            f"{_fmt_num(st['mean_visual_kv_mib'], 2)} | {_fmt_num(tm['mean_write_ms'], 1)} | "
            f"{_fmt_num(tm['mean_evict_ms'], 1)} | {_fmt_num(tm['mean_read_ms'], 1)} | "
            f"{_fmt_speedup(tm['lm_write_speedup_vs_full'])} | {_fmt_speedup(tm['total_encode_plus_write_speedup_vs_full'])} | "
            f"{st['min_active_grids_covered']} |"
        )
    lines.append("")

    # Table 2: Gate 1 Non-Inferiority
    lines.append(f"## 2. 门禁一：联合削减非劣效检验（边界 `−{summary['non_inferiority_margin']*100:.2f} pp`）")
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

    # Table 3: C76 joint additivity
    if summary.get("c76_joint_additivity"):
        lines.append("## 3. 与 C76 单组之和的联合可加性检验（保守下界）")
        lines.append("")
        lines.append("| 联合交互项 | 联合均值 `Δ` | C76 单组和 `Δ` | 交互 `I` (pp) | 95% CI (pp) | `p` | 超加性坍塌预警 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for key in ("deep_joint_G4_G5_G6", "slim_joint_G0_G1_G4_G5_G6"):
            it = summary["c76_joint_additivity"][key]
            lines.append(
                f"| `{key}` | {_fmt_pp(it['mean_joint_delta_vs_uni28'])} | "
                f"{_fmt_pp(it['mean_sum_single_group_deltas_vs_uni28'])} | {_fmt_pp(it['interaction_delta'])} | "
                f"{_fmt_ci(it['ci95'])} | `{it['p_sign_flip']:.5f}` | "
                f"{'YES' if it['super_additive_collapse_warning'] else 'NO'} |"
            )
        lines.append("")

    # Table 4: Gate 2 F1, F2, F2 Secondary, F3
    lines.append("## 4. 门禁二与机制诊断（各族独立 Holm 校正）")
    lines.append("")
    for title, key, hkey in (
        ("F1：等预算 `28 MiB` 层间重分配 vs `kv_uni28_grid_512`（`m = 3`）", "f1_equal_budget_vs_uni28", "holm_p_f1"),
        ("F2：无题 KV 记忆 vs `L0` STC 预压缩（`m = 4`）", "f2_kv_vs_l0_stc", "holm_p_f2"),
        ("F2 次级：vs `L0` Uniform / 更高预算 STC（`m = 4`）", "f2_secondary_vs_l0", "holm_p_s2"),
        ("F3：机制诊断（早退一致 / 带通 vs 均匀 / 翻转证伪 / 容量饱和）（`m = 5`）", "f3_mechanistic_diagnostics", "holm_p_f3"),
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

    # Table 5: C76 alignment
    if alignment:
        lines.append("## 5. C76 双锚零漂移对齐")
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

    # Table 6: Final Route
    dd = summary["decision_diagnostics"]
    lines.append("## 6. 预注册三分支路由判定")
    lines.append("")
    lines.append(f"- **`route`**: **`{dd['route']}`**")
    lines.append(f"- `f1_any_confirmed`: `{dd['f1_any_confirmed']}`")
    lines.append(f"- `f2_any_confirmed`: `{dd['f2_any_confirmed']}`")
    lines.append(f"- `g1a_inflight16_non_inferior`: `{dd['g1a_inflight16_non_inferior']}`")
    lines.append(f"- `g1b_slim12_non_inferior`: `{dd['g1b_slim12_non_inferior']}`")
    lines.append(f"- `f2_inflight16_or_slim_beats_stc`: `{dd['f2_inflight16_or_slim_beats_stc']}`")
    lines.append(f"- 下一步：{dd['next_action']}")
    lines.append("")
    return "\n".join(lines)


def analyze(
    source: Path,
    *,
    c76_ref: Path | None = None,
    out_md: Path | None = None,
    out_json: Path | None = None,
) -> dict:
    meta, cases = c74._load_cases_from_source(source)
    summary = c77.summarize(cases, c76_ref=c76_ref, is_smoke=bool(meta.get("is_smoke", False)))
    alignment = None
    if source.is_dir() and (source / "c76_alignment.json").is_file():
        alignment = json.loads((source / "c76_alignment.json").read_bytes())
    md = build_report_md(meta, summary, alignment=alignment)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C77 offline result analyzer & Markdown report generator")
    parser.add_argument("source", type=Path, help="C77 output directory or .tar.gz archive")
    parser.add_argument("--c76-ref", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    out_md = args.out_md or (args.source / "C77_REPORT.md" if args.source.is_dir() else args.source.with_suffix(".REPORT.md"))
    out_json = args.out_json or (args.source / "analysis.json" if args.source.is_dir() else None)
    analyze(args.source, c76_ref=args.c76_ref, out_md=out_md, out_json=out_json)
    print(f"C77 report written to {out_md}")


if __name__ == "__main__":
    main()
