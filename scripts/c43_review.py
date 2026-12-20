"""Build an offline, zero-garble Chinese-English bilingual blind review UI for C43."""
import json
import sys
from pathlib import Path

PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>C43 中文双语盲审工作台</title>
<style>
  :root { --ink:#142230; --sub:#5c6f82; --line:#cbd5e1; --bg:#f4f7fa; --teal:#0f766e; --red:#dc2626; --amber:#d97706; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink); font:15px/1.6 "Microsoft YaHei","PingFang SC",system-ui,sans-serif; }
  header { position:sticky; top:0; z-index:10; background:#fff; border-bottom:1px solid var(--line); padding:12px 20px; box-shadow:0 2px 8px rgba(0,0,0,.05); }
  .bar { max-width:1160px; margin:0 auto; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }
  .stats { font-weight:700; color:var(--teal); font-size:14.5px; }
  main { max-width:1160px; margin:18px auto 60px; padding:0 16px; }
  .rule { background:#ecfdf5; border:1px solid #99f6e4; border-radius:10px; padding:11px 15px; margin-bottom:14px; font-size:14px; }
  .qcard { background:#fff; border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin-bottom:14px; }
  .qcard.borderline { border-color:#f59e0b; box-shadow:0 0 0 2px rgba(245,158,11,.12); }
  .qhead { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:8px; }
  .qnum { font-weight:700; color:#1e40af; font-size:14px; }
  .badge-warn { background:#fef3c7; color:#b45309; border:1px solid #f59e0b; border-radius:99px; padding:2px 9px; font-size:12px; font-weight:700; margin-left:8px; }
  .qzh { font-weight:700; font-size:16px; margin:4px 0 3px; color:#0f172a; }
  .qen { font-size:12.5px; color:var(--sub); margin-bottom:8px; }
  .ref { background:#fffbeb; border-left:4px solid #f59e0b; padding:8px 12px; border-radius:6px; margin-bottom:12px; }
  .ref-zh { font-weight:700; color:#78350f; font-size:14.5px; }
  .ref-en { font-size:12.5px; color:#92400e; margin-top:2px; }
  .ans { border:1px solid #e2e8f0; border-radius:9px; padding:11px 13px; margin-top:9px; display:flex; gap:14px; align-items:flex-start; justify-content:space-between; }
  .ans.v1 { border-color:#10b981; background:#f0fdf4; }
  .ans.v0 { border-color:#fca5a5; background:#fef2f2; }
  .ans.warn { border-left:4px solid #f59e0b; }
  .resp-wrap { flex:1; min-width:0; }
  .resp-zh { font-size:14.8px; color:#111827; font-weight:500; white-space:pre-wrap; word-break:break-word; }
  .resp-note { display:inline-block; margin-top:4px; font-size:12.5px; padding:1px 8px; border-radius:5px; background:#f1f5f9; color:#334155; }
  .resp-note.warn { background:#fef3c7; color:#b45309; font-weight:700; }
  .resp-en { margin-top:4px; font-size:12.3px; color:var(--sub); white-space:pre-wrap; word-break:break-word; }
  .btns { display:flex; gap:6px; flex-shrink:0; align-items:center; }
  button, label.btn, select { border:1px solid var(--line); background:#fff; color:var(--ink); border-radius:7px; padding:6px 11px; font:inherit; font-size:13px; cursor:pointer; }
  button:hover, label.btn:hover { background:#f1f5f9; }
  button.primary { background:var(--teal); color:#fff; border-color:var(--teal); font-weight:700; }
  button.b1.active { background:#059669; color:#fff; border-color:#059669; font-weight:700; }
  button.b0.active { background:#dc2626; color:#fff; border-color:#dc2626; font-weight:700; }
  button.bn.active { background:#64748b; color:#fff; border-color:#64748b; font-weight:700; }
  .mini { font-size:12.5px; padding:4px 9px; color:var(--sub); }
</style>
</head>
<body>
<header>
  <div class="bar">
    <div>
      <strong>C43 中文双语盲审工作台</strong>
      <span id="stats" class="stats" style="margin-left:10px"></span>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      <select id="filterMode" onchange="render()">
        <option value="all">显示全部题目 (128)</option>
        <option value="borderline">仅看需重点确认的边界题</option>
        <option value="todo">仅看仍有未决(null)的题</option>
        <option value="has1">仅看含判对(1)回答的题</option>
      </select>
      <label style="font-size:13px;cursor:pointer"><input type="checkbox" id="showEn" checked onchange="render()"> 显示英文原文对照</label>
      <button class="mini" onclick="resetToPrefill()">恢复盲态预审</button>
      <label class="btn">导入 JSON<input type="file" accept=".json" hidden onchange="importJson(event)"></label>
      <button class="primary" onclick="exportJson()">导出 c43_blind_review_done.json</button>
    </div>
  </div>
</header>
<main>
  <div class="rule">
    <strong>中文盲审说明（全程隐藏方法名，100% 符合盲审协议）：</strong>
    已为你将全部英文题目、参考答案和 574 条模型回答翻译成中文，并按“<strong>所有被问事实均答对才记 1，缺漏/答错/矛盾记 0</strong>”完成了去方法名初审。你可以直接重点筛选查看标有 <span class="badge-warn">需重点确认</span> 的边界回答，修改或确认后点击右上角<strong>导出 JSON</strong>即可。
  </div>
  <div id="list"></div>
</main>
<script>
const RAW = __RAW__;
const ZH = __ZH__;
const STORAGE_KEY = "c43_blind_review_zh_v2";

let verdicts = {};
function initFromPrefill() {
  verdicts = {};
  for (const [k, v] of Object.entries(RAW)) {
    const z = ZH.answers[k];
    verdicts[k] = (z && [0, 1, null].includes(z.verdict)) ? z.verdict : v.verdict;
  }
}
initFromPrefill();
try {
  const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null");
  if (saved && typeof saved === "object") {
    for (const k of Object.keys(RAW)) if (k in saved && [0, 1, null].includes(saved[k])) verdicts[k] = saved[k];
  }
} catch {}

const groups = [];
const gmap = new Map();
for (const [k, v] of Object.entries(RAW)) {
  const gk = v.question + "\n<<<REF>>>\n" + v.reference;
  if (!gmap.has(gk)) {
    const gidx = groups.length + 1;
    const zg = ZH.questions[String(gidx)] || {};
    const g = {
      gidx,
      question: v.question,
      reference: v.reference,
      zh_question: zg.zh_question || v.question,
      zh_reference: zg.zh_reference || v.reference,
      keys: []
    };
    gmap.set(gk, g);
    groups.push(g);
  }
  gmap.get(gk).keys.push(k);
}

function saveLocal() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(verdicts)); } catch {}
}

function resetToPrefill() {
  if (!confirm("确定恢复为盲态预审默认值吗？")) return;
  localStorage.removeItem(STORAGE_KEY);
  initFromPrefill();
  render();
}

function setVerdict(k, val) {
  verdicts[k] = val;
  saveLocal();
  render();
}

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function updateStats() {
  const vals = Object.values(verdicts);
  const c1 = vals.filter(v => v === 1).length;
  const c0 = vals.filter(v => v === 0).length;
  const cn = vals.length - c1 - c0;
  const bcnt = Object.keys(RAW).filter(k => ZH.answers[k] && ZH.answers[k].borderline).length;
  document.getElementById("stats").textContent =
    `共 ${vals.length} 条（✓ 对: ${c1} · ✗ 错: ${c0} · 未决: ${cn} ｜ 边界待确认: ${bcnt} 条）`;
}

function render() {
  updateStats();
  const mode = document.getElementById("filterMode").value;
  const showEn = document.getElementById("showEn").checked;
  const html = [];
  groups.forEach((g) => {
    const hasBorder = g.keys.some(k => (ZH.answers[k] && ZH.answers[k].borderline) || verdicts[k] === null);
    const hasNull = g.keys.some(k => verdicts[k] === null);
    const hasOne = g.keys.some(k => verdicts[k] === 1);
    if (mode === "borderline" && !hasBorder) return;
    if (mode === "todo" && !hasNull) return;
    if (mode === "has1" && !hasOne) return;

    html.push(`<section class="qcard ${hasBorder ? 'borderline' : ''}">`);
    html.push(`<div class="qhead"><div><span class="qnum">第 ${g.gidx} / ${groups.length} 题（${g.keys.length} 条去重回答）</span>`);
    if (hasBorder) html.push(`<span class="badge-warn">含需重点确认项</span>`);
    html.push(`</div></div>`);
    html.push(`<div class="qzh">问：${esc(g.zh_question)}</div>`);
    if (showEn) html.push(`<div class="qen">EN: ${esc(g.question)}</div>`);
    html.push(`<div class="ref"><div class="ref-zh">参考答案：${esc(g.zh_reference)}</div>`);
    if (showEn) html.push(`<div class="ref-en">Ref: ${esc(g.reference)}</div>`);
    html.push(`</div>`);

    g.keys.forEach((k, j) => {
      const v = verdicts[k];
      const za = ZH.answers[k] || {};
      const isWarn = Boolean(za.borderline) || v === null;
      const cls = [v === 1 ? "v1" : (v === 0 ? "v0" : ""), isWarn ? "warn" : ""].filter(Boolean).join(" ");
      html.push(`<div class="ans ${cls}">`);
      html.push(`<div class="resp-wrap">`);
      html.push(`<div class="resp-zh"><strong>#${j + 1}</strong>　${esc(za.zh_response || RAW[k].response)}</div>`);
      if (za.reason) {
        html.push(`<span class="resp-note ${isWarn ? 'warn' : ''}">${isWarn ? '⚠️ 需确认 · ' : '预审理由：'}${esc(za.reason)}</span>`);
      }
      if (showEn) html.push(`<div class="resp-en">原文：${esc(RAW[k].response)}</div>`);
      html.push(`</div>`);
      html.push(`<div class="btns">`);
      html.push(`<button class="b1 ${v === 1 ? 'active' : ''}" onclick="setVerdict('${k}', 1)">✓ 对 (1)</button>`);
      html.push(`<button class="b0 ${v === 0 ? 'active' : ''}" onclick="setVerdict('${k}', 0)">✗ 错 (0)</button>`);
      html.push(`<button class="bn ${v === null ? 'active' : ''}" onclick="setVerdict('${k}', null)">? 未决</button>`);
      html.push(`</div></div>`);
    });
    html.push(`</section>`);
  });
  document.getElementById("list").innerHTML = html.join("") || `<p style="text-align:center;color:#059669;font-weight:700;padding:30px">当前筛选条件下没有题目。</p>`;
}

function exportJson() {
  const out = {};
  for (const [k, v] of Object.entries(RAW)) {
    out[k] = { question: v.question, reference: v.reference, response: v.response, verdict: verdicts[k] ?? null };
  }
  const blob = new Blob([JSON.stringify(out, null, 2) + "\n"], { type: "application/json;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "c43_blind_review_done.json";
  a.click();
}

function importJson(ev) {
  const f = ev.target.files[0];
  if (!f) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const obj = JSON.parse(reader.result.replace(/^\uFEFF/, ""));
      let cnt = 0;
      for (const k of Object.keys(RAW)) {
        if (obj[k] && [0, 1, null].includes(obj[k].verdict)) {
          verdicts[k] = obj[k].verdict;
          cnt++;
        }
      }
      saveLocal();
      render();
      alert(`已导入 ${cnt} 条记录`);
    } catch (e) { alert("JSON 解析失败: " + e); }
  };
  reader.readAsText(f, "utf-8");
}

render();
</script>
</body>
</html>
"""


def safe_json(obj) -> str:
    # ensure_ascii=True turns all non-ASCII into \uXXXX so no browser/editor encoding can ever garble it!
    return json.dumps(obj, ensure_ascii=True).replace("</", "<\\/")


def main():
    if len(sys.argv) < 3:
        raise SystemExit("Usage: python scripts/c43_review.py <blind_review.json> <out.html> [zh_merged.json]")
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    raw = json.loads(src.read_bytes().decode("utf-8"))
    zh = {"questions": {}, "answers": {}}
    if len(sys.argv) >= 4 and Path(sys.argv[3]).exists():
        zh = json.loads(Path(sys.argv[3]).read_bytes().decode("utf-8"))
    html = PAGE.replace("__RAW__", safe_json(raw)).replace("__ZH__", safe_json(zh))
    dst.parent.mkdir(parents=True, exist_ok=True)
    # Write with UTF-8 BOM (\ufeff) so Windows local browsers/viewers always detect UTF-8
    dst.write_bytes(("\ufeff" + html).encode("utf-8"))
    print(f"Wrote UTF-8-BOM bilingual HTML: {dst} ({len(raw)} answers)")


if __name__ == "__main__":
    main()
