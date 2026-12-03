"""Replay the completed A form against the frozen assignment and original labels."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re

from openpyxl import load_workbook
from summarize import AMBIGUOUS, CATEGORIES, HERE, LABELS, NONE


def review(form):
    with (HERE / "coordinator-key.csv").open(encoding="utf-8", newline="") as f:
        key = {r["A"]: r for r in csv.DictReader(f)}
    if len(key) != 57:
        raise ValueError("Expected 57 frozen A identifiers")
    book = load_workbook(form, read_only=True, data_only=False)
    rows = {}
    try:
        for code, _, main, extra, note in book["逐图标注"].iter_rows(min_row=10, min_col=2, max_col=6, values_only=True):
            if not any((code, main, extra, note)):
                continue
            if code not in key or code in rows or main not in CATEGORIES | {AMBIGUOUS, NONE} or not extra:
                raise ValueError(f"Invalid or incomplete A response: {code}")
            visible = set()
            if extra not in ("无", "看不清"):
                visible = {t.strip() for t in re.split(r"[、，,；;]", extra)}
                if "裤子" in visible:
                    visible.remove("裤子")
                    visible.add("裤装")
                if not visible <= CATEGORIES | {"帽子", "手链"}:
                    raise ValueError(f"Unreviewed category spelling: {code} {extra}")
            if main in CATEGORIES:
                visible.add(main)
            ref = key[code]
            target = LABELS[ref["label"]]
            prediction = LABELS.get(ref["patch_local_decision"], "拒识")
            if main in (AMBIGUOUS, NONE):
                choice = main
            elif main == target:
                choice = "历史类别"
            elif main == prediction:
                choice = "模型错分类别"
            else:
                choice = "其他明确类别"
            rows[code] = dict(A=code, id=ref["id"], sha256=ref["sha256"], stratum=ref["stratum"],
                              reference=target, patch_local=prediction, primary_A=main, extra_A_raw=extra,
                              note_A_raw=note, choice=choice, reference_listed=int(target in visible),
                              prediction_listed=int(prediction in visible) if prediction != "拒识" else None)
    finally:
        book.close()
    if rows.keys() != key.keys():
        raise ValueError("A form does not cover the complete frozen assignment")
    return [rows[code] for code in sorted(rows)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("form", type=Path)
    parser.add_argument("out_csv", type=Path, help="New path for per-image evidence")
    args = parser.parse_args()
    rows = review(args.form)
    with args.out_csv.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for group in ("new_wrong", "new_correct", "still_rejected"):
        items = [r for r in rows if r["stratum"] == group]
        print(group, len(items), dict(Counter(r["choice"] for r in items)),
              "reference listed", sum(r["reference_listed"] for r in items))
        if group == "new_wrong":
            print("competitor listed", sum(r["prediction_listed"] for r in items))
            for choice in dict.fromkeys(r["choice"] for r in items):
                r = next(r for r in items if r["choice"] == choice)
                print(r["A"], r["reference"], r["patch_local"], r["primary_A"])
