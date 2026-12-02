"""Verify that every displayed blind ID points to the intended metadata-free image."""
import argparse
import csv
import hashlib
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent


def verify(path, role, key, images):
    book = load_workbook(path, read_only=True)
    try:
        assert book.sheetnames == ["逐图标注"]
        rows = list(book.active.iter_rows(min_row=10, max_col=6, values_only=True))
        codes = [row[1] for row in rows]
        assert len(codes) == 57 and set(codes) == key.keys()
        assert all(row[3:] == (None, None, None) for row in rows)
    finally:
        book.close()
    with ZipFile(path) as z:
        assert z.testzip() is None
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        assert sheet.find(".//{*}dataValidation").attrib["sqref"] == "D10:D66"
        rels = ET.fromstring(z.read("xl/drawings/_rels/drawing1.xml.rels"))
        media = {r.get("Id"): r.get("Target").lstrip("/") for r in rels}
        assert len(media) == len(codes)
        anchors = ET.fromstring(z.read("xl/drawings/drawing1.xml"))
        seen = set()
        for anchor in anchors:
            location = anchor.find("{*}from")
            i = int(location.findtext("{*}row")) - 9
            assert int(location.findtext("{*}col")) == 2 and 0 <= i < len(codes)
            assert i not in seen
            seen.add(i)
            blip = anchor.find(".//{*}blip")
            rel = blip.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed")
            assert z.read(media[rel]) == (images / (key[codes[i]]["A"] + ".png")).read_bytes()
        assert len(seen) == len(codes)
        for name in z.namelist():
            if name.endswith((".rels", ".xml")):
                data = z.read(name)
                assert all(s not in data for s in (b'indep-context-', b'indep2-context-', b'indep-v3-context-',
                                                    b'TargetMode="External"', b"new_wrong", b"patch_local_decision"))
    print(f"{role}: verified {len(codes)} blind rows, empty answers, images and internal relationships",
          hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("forms", type=Path)
    p.add_argument("images", type=Path)
    args = p.parse_args()
    with (HERE / "coordinator-key.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for role in ("A", "B"):
        verify(args.forms / (role + ".xlsx"), role, {r[role]: r for r in rows}, args.images)
