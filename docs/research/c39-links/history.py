"""Historical question-level screening only. Does not certify two-clip dependence."""
import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root))
from research.visual_memory.c33_binding import metric

# Natural questions, grouped by the two observations that would support the answer.
PAIRS = {
    "779-2": ("赛前被采访者", "赛后被采访者", "两次采访人物求交"),
    "883-1": ("周一热身动作", "周一正式训练动作", "动作求交"),
    "883-2": ("周三人物外观", "周五同一人物外观", "跨日比较"),
    "884-1": ("开场受访者身份", "首场比赛进球", "按身份查结果"),
    "763-3": ("冠军年龄比较", "该冠军项目", "年龄和项目可能同屏"),
    "770-2": ("德国组合第三轮", "入水表现", "回放可能同屏标明轮次"),
    "770-3": ("逐轮分数", "最高分对应轮次", "需跨多轮且存在汇总画面风险"),
    "763-1": ("场次与选手", "领先过程和冠军", "多场复合题且有相反选项"),
}


def main():
    data = root/"research/results/baselines_2026"
    rows = []
    for dataset in ("c31_benchmark","c32_reserve_44075af"):
        for path in sorted((data/dataset).glob("case_*.json")):
            case = json.loads(path.read_bytes())
            records = case["rows"]
            for q in sorted(set(x["question_id"] for x in records)&PAIRS.keys()):
                result = [dataset,case["video"],q,*PAIRS[q]]
                for key in ("full","stc_gaussian_3500"):
                    arm = sorted([x for x in records if x["arm"]==key and x["question_id"]==q],
                                 key=lambda x:x["shift"])
                    assert [x["shift"] for x in arm]==list(range(4))
                    score = metric([x["logits"] for x in arm],arm[0]["answer"])
                    result.extend([score["gap"],score["strict"],score["pred"]])
                rows.append(result+["✓" if result[6]>0 else "×","✓" if result[9]>0 else "×"])
    assert len(rows)==len(PAIRS) and {r[2] for r in rows}==set(PAIRS)
    with Path(__file__).with_name("history.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        out = csv.writer(stream,lineterminator="\n")
        out.writerow("来源 视频 题号 片段A 片段B 待核实关系 全量分差 全量严格答对次数 全量预测 STC分差 STC严格答对次数 STC预测 全量 STC".split())
        out.writerows(rows)


if __name__=="__main__":
    main()
