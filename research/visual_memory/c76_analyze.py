"""C76 offline result analyzer and Markdown report generator."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from research.visual_memory import c74, c76, c76_design as design


def _fmt_pp(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:+.2f} pp"


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100.0:.2f}%"


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci or ci[0] is None or ci[1] is None:
        return "—"
    return f"[{ci[0] * 100.0:+.2f}, {ci[1] * 100.0:+.2f}]"


def _fmt_rho(entry: dict | None) -> str:
    if not entry or entry.get("rho") is None:
        return "—"
    ci = entry.get("ci95") or [None, None]
    if ci[0] is None or ci[1] is None:
        return f"{entry['rho']:.3f}"
    return f"{entry['rho']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def build_report_md(meta: dict, summary: dict) -> str:
    lines: list[str] = []
    is_smoke = bool(meta.get("is_smoke", False))
    uni = summary["accuracy"]["kv_uni28_grid_512"]["video_equal_tie_fraction"]
    lines.append(f"# C76 跨数据集视觉 KV 层间敏感性报告{'（SMOKE TEST）' if is_smoke else ''}")
    lines.append("")
    lines.append(
        f"- **数据集**：`{summary['dataset']}`（`N = {summary['n_videos']}` 视频 / "
        f"`{summary['n_questions']}` 题，总视觉 KV 预算 `{summary['total_layer_budget']}` 层-token）"
    )
    lines.append(f"- **模型 / GPU / commit**：`{meta.get('model')}` / `{meta.get('gpu')}` / `{meta.get('commit')}`")
    lines.append(f"- **Manifest SHA-256**：`{meta.get('manifest_sha256')}`")
    lines.append("")

    # Table 1: 23-arm overview
    lines.append("## 1. 23 臂总表（主指标 `video_equal_tie_fraction`）")
    lines.append("")
    lines.append("| 臂 | `ve_tie` | `Δ` vs `uni28` | `ve_strict` | `ve_argmax` | `all_shifts` | `ve_margin` | `q_tie` | 最小网格覆盖 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in design.ARMS:
        st = summary["accuracy"][arm]
        d_uni = st["video_equal_tie_fraction"] - uni
        lines.append(
            f"| `{arm}` | {_fmt_pct(st['video_equal_tie_fraction'])} | {_fmt_pp(d_uni)} | "
            f"{_fmt_pct(st['video_equal_strict'])} | {_fmt_pct(st['video_equal_argmax'])} | "
            f"{_fmt_pct(st['video_equal_all_shifts_strict'])} | {st['video_equal_margin']:+.4f} | "
            f"{_fmt_pct(st['question_level_tie_fraction'])} | {st['min_grids_covered']} |"
        )
    lines.append("")

    # Table 2: Tier 1 Primary Confirmatory
    lines.append("## 2. 主确认检验族（Tier 1，`att256`，Holm `m = 2`）")
    lines.append("")
    lines.append("| 对比 | `Δ` (pp) | 95% CI (pp) | `p`（方法，`nnz`） | `holm_p` | `W/T/L` | LOO 范围 (pp) | 去前2异常 (pp) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, comp in summary["primary_confirmatory"].items():
        lovo = f"[{comp['leave_one_video_out_min_delta']*100:+.2f}, {comp['leave_one_video_out_max_delta']*100:+.2f}]" if comp["leave_one_video_out_min_delta"] is not None else "—"
        lines.append(
            f"| `{label}` | {_fmt_pp(comp['delta'])} | {_fmt_ci(comp['ci95'])} | "
            f"`{comp['p_sign_flip']:.5f}` (`{comp['p_method']}`, `{comp['n_nonzero_videos']}`) | "
            f"`{comp['holm_p_primary']:.5f}` | `{comp['wins']}/{comp['ties']}/{comp['losses']}` | "
            f"{lovo} | {_fmt_pp(comp['leave_top2_abs_videos_out_delta'])} |"
        )
    lines.append("")

    # Table 3: Tier 2 Secondary Replication
    lines.append("## 3. 次级跨数据集复现族（Tier 2，独立 Holm 校正）")
    lines.append("")
    for title, key, hkey in (
        ("`att256` L8–15 区域（`m = 2`）", "secondary_att256_zone", "holm_p_att256_zone"),
        ("C75 原始 L8–15 区域（`m = 4`）", "secondary_c75_zone", "holm_p_c75_zone"),
        ("C75 G3 对比（`m = 4`）", "secondary_c75_g3", "holm_p_c75_g3"),
        ("L12–19 区域（`m = 6`）", "secondary_l12_19", "holm_p_l12_19"),
    ):
        lines.append(f"### {title}")
        lines.append("| 对比 | `Δ` (pp) | 95% CI (pp) | `p` | `holm_p` | `W/T/L` | 去前2异常 (pp) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for label, comp in summary[key].items():
            lines.append(
                f"| `{label}` | {_fmt_pp(comp['delta'])} | {_fmt_ci(comp['ci95'])} | "
                f"`{comp['p_sign_flip']:.5f}` | `{comp[hkey]:.5f}` | "
                f"`{comp['wins']}/{comp['ties']}/{comp['losses']}` | {_fmt_pp(comp['leave_top2_abs_videos_out_delta'])} |"
            )
        lines.append("")

    # Table 4: Stability & Spearman
    lines.append("## 4. 敏感中心稳定性与跨轨道 / 跨数据集 Spearman ρ（Tier 3 诊断）")
    lines.append("")
    lines.append("| 轨道 | 最敏感组（`tie`） | Bootstrap `P(G3)` | `P(G2 or G3)` | 各组 `G0..G6` 频率 |")
    lines.append("| --- | --- | ---: | ---: | --- |")
    for track, st in summary["stability"].items():
        t = st["tie"]
        freqs = ", ".join(f"{x:.3f}" for x in t["bootstrap_most_sensitive_freq"])
        lines.append(
            f"| `{track}` | `{t['observed_most_sensitive_group']}` | {t['p_g3_most_sensitive']:.3f} | "
            f"{t['p_g2_or_g3_most_sensitive']:.3f} | `[{freqs}]` |"
        )
    lines.append("")
    lines.append("### Spearman ρ（95% Bootstrap CI）")
    for k, v in summary["cross_track_spearman"].items():
        lines.append(f"- `{k}`: `tie` = {_fmt_rho(v['tie'])}, `margin` = {_fmt_rho(v['margin'])}")
    if summary.get("cross_dataset_spearman"):
        for k, v in summary["cross_dataset_spearman"].items():
            lines.append(f"- `{k}`: `tie` = {_fmt_rho(v['tie'])}, `margin` = {_fmt_rho(v['margin'])}")
    lines.append("")

    # Table 5: Decision gate
    dd = summary["decision_diagnostics"]
    lines.append("## 5. 预注册判定门")
    lines.append("")
    lines.append(f"- `primary_att256_g3_confirmed`: **`{dd['primary_att256_g3_confirmed']}`**")
    lines.append(f"- `secondary_att256_zone_both_confirmed`: `{dd['secondary_att256_zone_both_confirmed']}`")
    lines.append(f"- `drop0_only_warning`: `{dd['drop0_only_warning']}`")
    lines.append(f"- `ready_for_cross_model_c77`: **`{dd['ready_for_cross_model_c77']}`**")
    lines.append(f"- 说明：{dd['note']}")
    lines.append("")

    # Exploratory subgroups
    lines.append("## 6. 探索性异质性分析（非确认性）")
    lines.append("")
    lines.append("### 按视频长度分组 (`duration_group`)")
    lines.append("| 分组 | 视频数 | `att256 G3−uni28` | `att128 G3−uni28` | `drop0 G3−uni28` |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for k, v in summary["exploratory_subgroups"]["by_duration_group"].items():
        lines.append(
            f"| `{k}` | {v['n_videos']} | {_fmt_pp(v['att256_g3_minus_uni28'])} | "
            f"{_fmt_pp(v['att128_g3_minus_uni28'])} | {_fmt_pp(v['drop0_g3_minus_uni28'])} |"
        )
    lines.append("")
    lines.append("### 按选项数量分组 (`num_options`)")
    lines.append("| 选项数 | 题数 | `att256 G3−uni28` | `att128 G3−uni28` | `drop0 G3−uni28` |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for k, v in summary["exploratory_subgroups"]["by_num_options"].items():
        lines.append(
            f"| `{k}` | {v['n_questions']} | {_fmt_pp(v['att256_g3_minus_uni28'])} | "
            f"{_fmt_pp(v['att128_g3_minus_uni28'])} | {_fmt_pp(v['drop0_g3_minus_uni28'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def analyze(source: Path, *, c75_ref: Path | None = None, out_md: Path | None = None, out_json: Path | None = None) -> dict:
    meta, cases = c74._load_cases_from_source(source)
    summary = c76.summarize(cases, c75_ref=c75_ref, is_smoke=bool(meta.get("is_smoke", False)))
    md = build_report_md(meta, summary)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="C76 offline result analyzer & Markdown report generator")
    parser.add_argument("source", type=Path, help="C76 output directory or .tar.gz archive")
    parser.add_argument("--c75-ref", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)
    out_md = args.out_md or (args.source / "C76_REPORT.md" if args.source.is_dir() else args.source.with_suffix(".REPORT.md"))
    out_json = args.out_json or (args.source / "analysis.json" if args.source.is_dir() else None)
    analyze(args.source, c75_ref=args.c75_ref, out_md=out_md, out_json=out_json)
    print(f"C76 report written to {out_md}")


if __name__ == "__main__":
    main()
