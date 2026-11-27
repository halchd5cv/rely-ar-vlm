"""Generate a local HTML contact sheet to visually audit a manifest's images & licenses.

    .venv\\Scripts\\python.exe research\\data\\audit_gallery.py research\\data\\manifests\\rely-diag-v1.csv
"""
from collections import defaultdict
import csv
import html
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    manifest = Path(sys.argv[1]).resolve()
    data_root = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path(os.getenv("RELY_DATA_ROOT", ROOT / "research" / "data" / "raw")).resolve()
    out = ROOT / "research" / "data" / "audit.html"
    with manifest.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)
    for r in rows:
        groups[(r["domain"], r["label"], r.get("sub_label", r["label"]))].append(r)

    parts = [
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>",
        f"<title>Audit: {html.escape(manifest.name)} (n={len(rows)})</title>",
        "<style>body{font:13px/1.45 system-ui;background:#f7f8f5;color:#1d241f;margin:24px}",
        "h2{margin:26px 0 10px;border-bottom:1px solid #d5ddd2;padding-bottom:6px}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}",
        ".card{background:#fff;border:1px solid #dde3da;border-radius:8px;padding:6px}",
        ".card img{width:100%;height:130px;object-fit:contain;background:#f0f2ee;border-radius:4px}",
        ".meta{margin-top:4px;font-size:11px;color:#4f5b52;word-break:break-all}</style>",
        f"<h1>Dataset Audit: {html.escape(manifest.name)} — 共 {len(rows)} 张</h1>",
    ]
    for (dom, lbl, sub), items in sorted(groups.items()):
        parts.append(f"<h2>{html.escape(dom)} / {html.escape(lbl)} ({html.escape(sub)}) — {len(items)} 张</h2><div class='grid'>")
        for it in items:
            img_path = ROOT / it["path"] if (ROOT / it["path"]).exists() else data_root / it["path"]
            rel = img_path.resolve().as_uri()
            parts.append(
                f"<div class='card'><a href='{html.escape(it['source'])}' target='_blank'>"
                f"<img loading='lazy' src='{html.escape(rel)}'></a>"
                f"<div class='meta'><b>{html.escape(it['id'])}</b><br>{html.escape(it.get('license',''))}</div></div>"
            )
        parts.append("</div>")
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"Audit gallery written to: {out}")


if __name__ == "__main__":
    main()
