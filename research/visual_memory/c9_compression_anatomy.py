"""C9 Step 1 (Local CPU): Compression Harm vs. Fix Anatomy on dev32.

Decomposes how 512f -> 1900 / 3800 visual compression alters full-context
teacher predictions into:
  - ``harm``: teacher=1, compressed=0 (broken originally-correct answers)
  - ``fix``:  teacher=0, compressed=1 (rescued originally-wrong answers)
  - ``harm_rate`` = harm / max(teacher_ok, 1)
  - ``fix_rate``  = fix / max(teacher_wrong, 1)
  - ``net_pp``    = (fix - harm) / N * 100

Also breaks down harm/fix by ``task_type``, A1 positive ``q_u_gt`` evidence
concentration (top-2 positive share median split), and recoverability under
A1 ``c_oracle_gt_3800`` and C3 500-slot ``conditional_gt`` (held shifts 1..3).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from research.visual_memory import c3_conditional_recovery as c3
from research.visual_memory.eval_position_controls import LETTERS

REPO_ROOT = Path(__file__).resolve().parents[2]
A1_BASE = REPO_ROOT / "research" / "results" / "baselines_2026" / "cycle2_a1_headroom"
C3_ORIG_DIR = REPO_ROOT / "research" / "results" / "baselines_2026" / "c3_recovery_orig"
C3_T33_DIR = REPO_ROOT / "research" / "results" / "baselines_2026" / "c3_recovery_T33"
OUT_DIR = REPO_ROOT / "docs" / "research" / "c9-anatomy"


def decompose_harm_fix(
    teacher_corr: Sequence[int] | np.ndarray,
    comp_corr: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Decompose paired binary correctness into both_ok, harm, fix, and both_wrong."""
    t = np.asarray(teacher_corr, dtype=np.int64)
    c = np.asarray(comp_corr, dtype=np.int64)
    if t.shape != c.shape or t.ndim != 1 or len(t) == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {t.shape} and {c.shape}")

    both_ok = int(np.sum((t == 1) & (c == 1)))
    harm = int(np.sum((t == 1) & (c == 0)))
    fix = int(np.sum((t == 0) & (c == 1)))
    both_wrong = int(np.sum((t == 0) & (c == 0)))
    n = int(len(t))
    teacher_ok = both_ok + harm
    teacher_wrong = fix + both_wrong
    return {
        "n": n,
        "teacher_ok": teacher_ok,
        "comp_ok": both_ok + fix,
        "both_ok": both_ok,
        "harm": harm,
        "fix": fix,
        "both_wrong": both_wrong,
        "harm_rate": float(harm / max(teacher_ok, 1)),
        "fix_rate": float(fix / max(teacher_wrong, 1)),
        "net_pp": float((fix - harm) / n * 100.0),
        "teacher_acc": float(teacher_ok / n * 100.0),
        "comp_acc": float((both_ok + fix) / n * 100.0),
    }


def positive_top2_concentration(u_gt: np.ndarray) -> float:
    """Compute fraction of positive GT utility mass held by top-2 segments."""
    pos = np.maximum(np.asarray(u_gt, dtype=np.float64), 0.0)
    total = float(pos.sum())
    if total <= 0.0:
        return 0.0
    return float(np.sort(pos)[-2:].sum() / total)


def _load_a1_setting(setting_dir: Path) -> tuple[dict[tuple[str, str], dict[tuple[str, int], int]], dict[tuple[str, str], str], dict[tuple[str, str], float]]:
    paired: dict[tuple[str, str], dict[tuple[str, int], int]] = defaultdict(dict)
    task_types: dict[tuple[str, str], str] = {}
    q_conc: dict[tuple[str, str], float] = {}

    for v_idx in range(1, 33):
        rows = [
            json.loads(line)
            for line in (setting_dir / f"video_{v_idx:02d}.jsonl").read_text(encoding="utf8").splitlines()
            if line.strip()
        ]
        qids: list[str] = []
        vid = str(rows[0]["video_id"])
        for r in rows:
            key = (r["video_id"], r["question_id"])
            paired[key][(r["arm"], int(r["shift"]))] = int(r["correct"])
            task_types[key] = str(r.get("task_type", "unknown"))
            if r["question_id"] not in qids:
                qids.append(r["question_id"])
        with np.load(setting_dir / f"video_{v_idx:02d}.npz") as z:
            qu = z["q_u_gt"]
            for qi, qid in enumerate(qids):
                q_conc[(vid, qid)] = positive_top2_concentration(qu[qi])
    return paired, task_types, q_conc


def _compute_recoverability(
    a1_paired: dict[tuple[str, str], dict[tuple[str, int], int]],
    c3_dir: Path,
) -> dict[str, Any]:
    keys = sorted(a1_paired.keys())
    harm_total_all = 0
    a1_recovered = 0
    harm_total_held = 0
    c3_recovered_exp = 0.0

    disagree = a1_held = already_right = 0
    shared_credit = 0.0
    cand_by_vid = {}
    # Map C3 video_XX.npz by video_id
    c3_by_vid: dict[str, dict[str, Any]] = {}
    for v_idx in range(1, 33):
        with np.load(c3_dir / f"video_{v_idx:02d}.npz") as z:
            vid = str(z["video_id"])
            qids = [str(q) for q in z["question_ids"]]
            answers = [str(a) for a in z["answers"]]
            logits = z["logits"]
            labels = np.array([LETTERS.index(a) for a in answers])
            gt = (labels[:, None] + np.arange(4)) % 4
            correct = logits.argmax(-1) == gt[:, :, None]
            z0 = logits[:, 0].astype(float)
            mask = labels[:, None, None] == np.arange(4)
            margin = np.where(mask, z0, -np.inf).max(-1) - np.where(mask, -np.inf, z0).max(-1)
            utility = margin[:, :16] - margin[:, [c3.ARMS.index("uniform")]]
            top = utility == utility.max(axis=1, keepdims=True)
            # Expected held-out (shifts 1, 2, 3) accuracy under shift-0 conditional_gt
            cond_held = (correct[:, 1:, :16] * top[:, None, :]).sum(axis=2) / top.sum(axis=1, keepdims=True)
            cand_by_vid[vid] = {qid: correct[qi, 1:, c3.ARMS.index("cand")] for qi, qid in enumerate(qids)}
            c3_by_vid[vid] = {qid: cond_held[qi] for qi, qid in enumerate(qids)}

    for vid, qid in keys:
        p = a1_paired[(vid, qid)]
        for s in range(4):
            if s:
                c3_right = bool(cand_by_vid[vid][qid][s-1])
                disagree += int(c3_right != p[("cand_3800", s)])
            if p[("teacher", s)] == 1 and p[("cand_3800", s)] == 0:
                harm_total_all += 1
                if p[("c_oracle_gt_3800", s)] == 1:
                    a1_recovered += 1
                if s >= 1:
                    a1_held += p[("c_oracle_gt_3800", s)]
                    already_right += int(c3_right)
                    if not c3_right:
                        shared_credit += float(c3_by_vid[vid][qid][s-1])
                    harm_total_held += 1
                    c3_recovered_exp += float(c3_by_vid[vid][qid][s - 1])

    return {
        "harm_total_4shifts": harm_total_all,
        "a1_c_oracle_3800_recovered": a1_recovered,
        "a1_recovery_rate": float(a1_recovered / max(harm_total_all, 1)),
        "harm_total_held_shifts": harm_total_held,
        "c3_cond_gt_500_recovered_exp": float(c3_recovered_exp),
        "cand_disagreements": disagree,
        "a1_held_recovered": a1_held,
        "c3_cand_already_right": already_right,
        "both_failed": harm_total_held - already_right,
        "both_failed_recovered": shared_credit,
        "cross_run_overlap_rate": float(c3_recovered_exp / max(harm_total_held, 1)),
    }


def run_anatomy(
    a1_base: Path = A1_BASE,
    c3_orig_dir: Path = C3_ORIG_DIR,
    c3_t33_dir: Path = C3_T33_DIR,
    out_dir: Path = OUT_DIR,
) -> dict[str, Any]:
    """Run full Harm vs. Fix anatomy and write JSON, CSV, and Markdown report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    comp_arms = ("cand_1900", "cand_3800", "uniform_1900", "uniform_3800")

    report: dict[str, Any] = {"overall": {}, "by_concentration": {}, "recoverability": {}}
    csv_rows: list[list[Any]] = []

    for setting, c3_dir in (("orig", c3_orig_dir), ("T33", c3_t33_dir)):
        paired, task_types, q_conc = _load_a1_setting(a1_base / setting)
        keys = sorted(paired.keys())

        report["overall"][setting] = {}
        for arm in comp_arms:
            t_vec = [paired[k][("teacher", s)] for k in keys for s in range(4)]
            c_vec = [paired[k][(arm, s)] for k in keys for s in range(4)]
            report["overall"][setting][arm] = decompose_harm_fix(t_vec, c_vec)

        # Task-type breakdown for cand_1900 and cand_3800
        by_tt: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for k in keys:
            by_tt[task_types[k]].append(k)
        for arm in ("cand_1900", "cand_3800"):
            for tt, tkeys in sorted(by_tt.items()):
                t_vec = [paired[k][("teacher", s)] for k in tkeys for s in range(4)]
                c_vec = [paired[k][(arm, s)] for k in tkeys for s in range(4)]
                d = decompose_harm_fix(t_vec, c_vec)
                csv_rows.append([
                    setting, arm, tt, len(tkeys), d["n"],
                    round(d["teacher_acc"], 2), round(d["comp_acc"], 2),
                    d["both_ok"], d["harm"], d["fix"], d["both_wrong"],
                    round(d["harm_rate"] * 100.0, 2), round(d["fix_rate"] * 100.0, 2), round(d["net_pp"], 2),
                ])

        # Concentration median split (concentrated vs diffuse)
        med = float(np.median([q_conc[k] for k in keys]))
        report["by_concentration"][setting] = {"median_top2_share": med}
        for grp_name, pred in (("concentrated", lambda k: q_conc[k] >= med), ("diffuse", lambda k: q_conc[k] < med)):
            gkeys = [k for k in keys if pred(k)]
            report["by_concentration"][setting][grp_name] = {"questions": len(gkeys)}
            for arm in ("cand_1900", "cand_3800"):
                t_vec = [paired[k][("teacher", s)] for k in gkeys for s in range(4)]
                c_vec = [paired[k][(arm, s)] for k in gkeys for s in range(4)]
                report["by_concentration"][setting][grp_name][arm] = decompose_harm_fix(t_vec, c_vec)

        report["recoverability"][setting] = _compute_recoverability(paired, c3_dir)

    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")

    with (out_dir / "by_task.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "setting", "arm", "task_type", "questions", "evals", "teacher_acc", "comp_acc",
            "both_ok", "harm", "fix", "both_wrong", "harm_rate_pct", "fix_rate_pct", "net_pp",
        ])
        w.writerows(csv_rows)

    _write_markdown(report, csv_rows, out_dir / "ANATOMY_ANALYSIS.md")
    return report


def _write_markdown(report: dict[str, Any], csv_rows: list[list[Any]], path: Path) -> None:
    lines: list[str] = [
        "# C9 Step 1｜压缩“破坏（Harm）vs 纠错（Fix）”失效解剖报告",
        "",
        "2026-12-15 · [汇总 JSON](summary.json) · [分任务表](by_task.csv) · [源码](../../../research/visual_memory/c9_compression_anatomy.py)",
        "",
        "基于 `cycle2_a1_headroom/{orig,T33}`（全量 15,360 token `teacher` vs `cand` / `uniform`，32 视频共 96 题 × 4 排列 = 384 次作答）与 `c3_recovery_{orig,T33}`，定量解剖视觉压缩究竟破坏了多少原本全量答对的题目（`Harm: teacher=1 → comp=0`）、救回了多少原本答错的题目（`Fix: teacher=0 → comp=1`）。",
        "",
        "## 一、总体 Harm vs. Fix 分解（384 次作答）",
        "",
        "|位置|压缩臂|Teacher|压缩后|Both OK|Harm（破坏）|Fix（救回）|Both Wrong|破坏率 Harm/T_ok|纠错率 Fix/T_err|净变化|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for setting in ("T33", "orig"):
        for arm in ("cand_1900", "cand_3800", "uniform_1900", "uniform_3800"):
            d = report["overall"][setting][arm]
            lines.append(
                f"|`{setting}`|`{arm}`|{d['teacher_acc']:.2f}%|{d['comp_acc']:.2f}%|{d['both_ok']}|**{d['harm']}**|**{d['fix']}**|{d['both_wrong']}|{d['harm_rate']*100:.1f}%|{d['fix_rate']*100:.1f}%|{d['net_pp']:+.2f} pp|"
            )

    lines.extend([
        "",
        "## 二、分证据集中度（A1 `q_u_gt` Top-2 正效用占比中位数切分）",
        "",
        "|位置|分组（题数）|臂|Teacher|压缩后|Harm|Fix|破坏率|纠错率|净变化|",
        "|---|---|---|---|---|---|---:|---:|---:|---:|",
    ])
    for setting in ("T33", "orig"):
        for grp in ("concentrated", "diffuse"):
            gdata = report["by_concentration"][setting][grp]
            for arm in ("cand_1900", "cand_3800"):
                d = gdata[arm]
                lines.append(
                    f"|`{setting}`|{grp} ({gdata['questions']}q)|`{arm}`|{d['teacher_acc']:.2f}%|{d['comp_acc']:.2f}%|{d['harm']}|{d['fix']}|{d['harm_rate']*100:.1f}%|{d['fix_rate']*100:.1f}%|{d['net_pp']:+.2f} pp|"
                )

    lines.extend([
        "",
        "## 三、A1 破坏样本的同轮恢复与跨轮重合",
        "",
        "|位置|破坏总数（4排列）|A1 `c_oracle_gt_3800` 救回|A1 破坏（留出3排列）|C3 标答辅助答对（跨轮）|",
        "|---|---:|---:|---:|---:|",
    ])
    for setting in ("T33", "orig"):
        r = report["recoverability"][setting]
        lines.append(
            f"|`{setting}`|{r['harm_total_4shifts']}|{r['a1_c_oracle_3800_recovered']} ({r['a1_recovery_rate']*100:.1f}%)|{r['harm_total_held_shifts']}|{r['c3_cond_gt_500_recovered_exp']:.1f} ({r['cross_run_overlap_rate']*100:.1f}%)|"
        )

    lines.extend([
        "",
        "四排列含选段所用原序。下表只评排列 1–3。A1 用 SDPA，C3 用 eager，GPU 不同。跨轮答对不能全部归因于回填。共同失败指 A1 全量答对且两轮 cand 均答错，属于事后子集。",
        "",
        "|位置|两轮 cand 正误不一致|A1 同轮救回|C3 cand 已对|共同失败中 C3 标答辅助答对|",
        "|---|---:|---:|---:|---:|",
    ])
    for setting in ("orig", "T33"):
        r = report["recoverability"][setting]
        lines.append(f"|{setting}|{r['cand_disagreements']}/288|{r['a1_held_recovered']}/{r['harm_total_held_shifts']}|"
                     f"{r['c3_cand_already_right']}|{r['both_failed_recovered']:.1f}/{r['both_failed']}|")
    lines.extend([
        "",
        "## 四、高频破坏题型（`T33 cand_1900` 相对 `teacher`，完整见 [by_task.csv](by_task.csv)）",
        "",
        "|题型|题数|Teacher|cand_1900|Harm|Fix|破坏率|净变化|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    t33_1900 = [r for r in csv_rows if r[0] == "T33" and r[1] == "cand_1900"]
    for r in sorted(t33_1900, key=lambda x: x[8], reverse=True):
        lines.append(f"|{r[2]}|{r[3]}|{r[5]:.2f}%|{r[6]:.2f}%|{r[8]}|{r[9]}|{r[11]:.1f}%|{r[13]:+.2f} pp|")

    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def main() -> None:
    report = run_anatomy()
    print("=== Overall Harm vs Fix ===")
    for setting in ("T33", "orig"):
        for arm in ("cand_1900", "cand_3800", "uniform_1900", "uniform_3800"):
            d = report["overall"][setting][arm]
            print(
                f"  [{setting:4s}] {arm:12s}: T={d['teacher_acc']:5.2f}% -> C={d['comp_acc']:5.2f}% | "
                f"both_ok={d['both_ok']:3d}, harm={d['harm']:3d} ({d['harm_rate']*100:4.1f}%), "
                f"fix={d['fix']:3d} ({d['fix_rate']*100:4.1f}%), net={d['net_pp']:+6.2f}pp"
            )
    print("=== Recoverability of T=1 -> cand_3800=0 Harm ===")
    for setting in ("T33", "orig"):
        r = report["recoverability"][setting]
        print(
            f"  [{setting:4s}] A1 c_oracle_3800={r['a1_c_oracle_3800_recovered']}/{r['harm_total_4shifts']} "
            f"({r['a1_recovery_rate']*100:.1f}%), cross-run overlap={r['c3_cond_gt_500_recovered_exp']:.1f}/{r['harm_total_held_shifts']} "
            f"({r['cross_run_overlap_rate']*100:.1f}%)"
        )


if __name__ == "__main__":
    main()
