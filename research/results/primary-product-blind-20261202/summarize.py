"""Join two completed, independently filled workbooks by the frozen blind key."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
LABELS = dict(top="上衣", pants="裤装", shoe="鞋", earrings="耳环", necklace="项链", ring="戒指", glasses="眼镜")
CATEGORIES = {*LABELS.values(), "其他商品"}
AMBIGUOUS = "无法唯一确定"
NONE = "无可辨商品"


def responses(path, ids):
    book = load_workbook(path, read_only=True, data_only=False)
    result = {}
    try:
        for row in book["逐图标注"].iter_rows(min_row=10, min_col=2, max_col=6, values_only=True):
            code, _, main, others, note = [str(v).strip() if v is not None else "" for v in row]
            if not any(row):
                continue
            if code not in ids or code in result:
                raise ValueError(f"{path.name} 编号无效或重复：{code}")
            if main not in CATEGORIES | {AMBIGUOUS, NONE} or not others:
                raise ValueError(f"{path.name} {code} 主类无效或必答项为空")
            extras = {s.strip() for s in re.split(r"[、，,；;]", others)}
            if others in ("无", "看不清"):
                extras = set()
            elif not extras <= CATEGORIES or main in extras or main == NONE:
                raise ValueError(f"{path.name} {code} 请核对其他可见类别：{others}")
            result[code] = dict(main=main, visible=extras | ({main} if main in CATEGORIES else set()),
                                others=others, note=note)
    finally:
        book.close()
    if ids != result.keys():
        raise ValueError(f"{path.name} 缺少 {len(ids-result.keys())} 个编号")
    return result


def counts(rows):
    pairs = Counter((r["primary_A"], r["primary_B"]) for r in rows)
    n = len(rows)
    agree = sum(k for (a, b), k in pairs.items() if a == b)
    definite = [r for r in rows if r["primary_A"] in CATEGORIES and r["primary_B"] in CATEGORIES]
    a_counts = Counter(r["primary_A"] for r in rows)
    b_counts = Counter(r["primary_B"] for r in rows)
    expected = sum(a_counts[c] * b_counts[c] for c in a_counts) / n**2
    return {
        "images": n, "same_answer": agree, "agreement": agree/n,
        "cohen_kappa": (agree/n-expected)/(1-expected) if expected < 1 else None,
        "both_named_a_category": len(definite),
        "same_named_category": sum(r["primary_A"] == r["primary_B"] for r in definite),
        "both_ambiguous": pairs[AMBIGUOUS, AMBIGUOUS], "both_no_visible_product": pairs[NONE, NONE],
        "ambiguous_A": a_counts[AMBIGUOUS], "ambiguous_B": b_counts[AMBIGUOUS],
        "reference_match_A": sum(r["primary_A"] == r["reference"] for r in rows),
        "reference_match_B": sum(r["primary_B"] == r["reference"] for r in rows),
        "both_match_reference": sum(r["primary_A"] == r["primary_B"] == r["reference"] for r in rows),
        "agree_on_another_category": sum(r["primary_A"] == r["primary_B"] != r["reference"] for r in definite),
        "both_report_competitor_visible": (sum(r["competitor_seen_A"] and r["competitor_seen_B"] for r in rows)
                                          if all(r["stratum"] == "new_wrong" for r in rows) else None),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("form_A", type=Path)
    p.add_argument("form_B", type=Path)
    p.add_argument("out", type=Path, help="New directory for paired results")
    args = p.parse_args()
    with (HERE / "coordinator-key.csv").open(encoding="utf-8", newline="") as f:
        key = list(csv.DictReader(f))
    a = responses(args.form_A, {r["A"] for r in key})
    b = responses(args.form_B, {r["B"] for r in key})
    paired = []
    for r in key:
        left, right = a[r["A"]], b[r["B"]]
        competitor = LABELS[r["patch_local_decision"]] if r["stratum"] == "new_wrong" else None
        paired.append(dict(id=r["id"], A=r["A"], B=r["B"], stratum=r["stratum"], reference=LABELS[r["label"]],
                           primary_A=left["main"], primary_B=right["main"], other_visible_A=left["others"],
                           other_visible_B=right["others"], competitor=competitor,
                           competitor_seen_A=competitor in left["visible"] if competitor else None,
                           competitor_seen_B=competitor in right["visible"] if competitor else None,
                           note_A=left["note"], note_B=right["note"]))
    summary = {"all": counts(paired)}
    for tag in ("new_wrong", "new_correct", "still_rejected"):
        summary[tag] = counts([r for r in paired if r["stratum"] == tag])
    report = ["# 主商品类别双人盲标", "",
              "| 分组 | 答案相同 / 总图数 | 相同具体类别 / 双方均选出类别 | 双方均无法唯一确定 | A / B 命中原类别 |",
              "|---|---:|---:|---:|---:|"]
    for tag, name in (("all", "全部"), ("new_wrong", "改判错分"), ("new_correct", "改判正确"), ("still_rejected", "持续拒识")):
        s = summary[tag]
        report.append(f"| {name} | {s['same_answer']} / {s['images']} | {s['same_named_category']} / "
                      f"{s['both_named_a_category']} | {s['both_ambiguous']} | "
                      f"{s['reference_match_A']} / {s['reference_match_B']} |")
    w = summary["new_wrong"]
    report += ["", f"改判错分组中，两人均记录模型所选类别可见的照片为 {w['both_report_competitor_visible']} / {w['images']}。",
               "", "## 预定类型的首个样例", ""]
    examples = {}
    for r in sorted(paired, key=lambda row: row["A"]):
        left, right = r["primary_A"], r["primary_B"]
        if left != right:
            kind = "双人分歧"
        elif left == AMBIGUOUS:
            kind = "双方均无法确定"
        elif left == NONE:
            continue
        else:
            kind = "双方均选原类别" if left == r["reference"] else "双方一致选另一类别"
        examples.setdefault(kind, r)
    for kind, r in examples.items():
        report.append(f"- {kind} · {r['A']} / {r['B']} · 原类别 {r['reference']} · A 选 {r['primary_A']}，B 选 {r['primary_B']}。")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (args.out / "agreement.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    with (args.out / "paired.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)


if __name__ == "__main__":
    main()
