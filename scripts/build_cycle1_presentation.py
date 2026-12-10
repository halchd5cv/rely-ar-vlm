"""Build the redesigned Cycle 1 research progress presentation (10 slides).

Strictly aligned with the academic flat-diagram reference style:
- Crisp white canvas with 4-segment top accent bar
- Flat rounded cards with 1.25-1.5pt colored borders, pastel fills, and dashed group containers
- Black rounded-square numbered badges (#1A1A1A)
- Native editable PowerPoint charts (add_chart) on Slides 5, 6, and 8
- Native editable PowerPoint tables (add_table) on Slides 6 and 10
- Zero fabricated numbers: every value verified against repo logs and result JSON/MD files
"""

from pathlib import Path
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

# ---------------------------------------------------------------------------
# Color Palette (Sampled from Style References 1/2/3)
# ---------------------------------------------------------------------------
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEXT_PRIMARY = RGBColor(0x1A, 0x1A, 0x1A)
TEXT_SECONDARY = RGBColor(0x4B, 0x55, 0x63)
TEXT_MUTED = RGBColor(0x6B, 0x72, 0x80)
DIVIDER_GRAY = RGBColor(0xE5, 0xE7, 0xEB)

OCHRE_BORDER = RGBColor(0x9A, 0x7B, 0x2C)
OCHRE_FILL = RGBColor(0xFB, 0xF8, 0xEC)
OCHRE_ACCENT = RGBColor(0xC9, 0x97, 0x38)
OCHRE_TITLE = RGBColor(0x7A, 0x5E, 0x18)

BLUE_BORDER = RGBColor(0x2F, 0x5D, 0x9A)
BLUE_FILL = RGBColor(0xF2, 0xF6, 0xFC)
BLUE_ACCENT = RGBColor(0x3B, 0x6F, 0xA6)
BLUE_TITLE = RGBColor(0x1E, 0x44, 0x77)

OLIVE_BORDER = RGBColor(0x5E, 0x7F, 0x34)
OLIVE_FILL = RGBColor(0xF3, 0xF8, 0xEE)
OLIVE_ACCENT = RGBColor(0x6E, 0x8B, 0x3D)
OLIVE_TITLE = RGBColor(0x3F, 0x5B, 0x1E)

RED_BORDER = RGBColor(0xB8, 0x4A, 0x47)
RED_FILL = RGBColor(0xFD, 0xF3, 0xF3)
RED_ACCENT = RGBColor(0xC4, 0x5A, 0x52)
RED_TITLE = RGBColor(0x99, 0x2F, 0x2C)

PURPLE_BORDER = RGBColor(0x7B, 0x61, 0xA6)
PURPLE_FILL = RGBColor(0xF7, 0xF4, 0xFC)
PURPLE_TITLE = RGBColor(0x54, 0x3B, 0x7E)

SLATE_BORDER = RGBColor(0x9C, 0xA3, 0xAF)
SLATE_FILL = RGBColor(0xF7, 0xF8, 0xFA)
SLATE_ACCENT = RGBColor(0x8C, 0x93, 0x9E)

FONT_FAMILY = "Microsoft YaHei UI"
SLIDE_W = 13.333
SLIDE_H = 7.5


# ---------------------------------------------------------------------------
# Low-level XML & Styling Helpers
# ---------------------------------------------------------------------------
def set_round_radius(shape, adj_val: int = 3500) -> None:
    """Sets corner radius adjustment for rounded rectangles."""
    spPr = shape._element.spPr
    prstGeom = spPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}prstGeom")
    if prstGeom is not None:
        avLst = prstGeom.find("{http://schemas.openxmlformats.org/drawingml/2006/main}avLst")
        if avLst is not None:
            prstGeom.remove(avLst)
        avLst_new = parse_xml(
            f'<a:avLst {nsdecls("a")}><a:gd name="adj" fmla="val {adj_val}"/></a:avLst>'
        )
        prstGeom.append(avLst_new)


def add_top_accent_bar(slide) -> None:
    """Adds the 4-segment thin top accent bar across the slide."""
    segments = [
        (0.0, 3.333, OCHRE_ACCENT),
        (3.333, 3.334, BLUE_ACCENT),
        (6.667, 3.333, OLIVE_ACCENT),
        (10.000, 3.333, SLATE_ACCENT),
    ]
    for x, w, color in segments:
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(x), Inches(0.0), Inches(w), Inches(0.06)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = color
        bar.line.fill.background()


def add_badge(slide, x: float, y: float, text: str, size: float = 0.34, font_pt: int = 12) -> None:
    """Adds a black rounded-square numbered badge (#1A1A1A)."""
    badge = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(size), Inches(size)
    )
    set_round_radius(badge, 18000)
    badge.fill.solid()
    badge.fill.fore_color.rgb = TEXT_PRIMARY
    badge.line.fill.background()
    badge.shadow.inherit = False
    tf = badge.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = FONT_FAMILY
    run.font.size = Pt(font_pt)
    run.font.bold = True
    run.font.color.rgb = WHITE


def add_slide_header(slide, num_str: str, title: str) -> None:
    """Adds the standardized top accent bar, numbered badge, 22pt title, and hairline rule."""
    add_top_accent_bar(slide)
    add_badge(slide, 0.45, 0.24, num_str, size=0.36, font_pt=13)

    tb = slide.shapes.add_textbox(Inches(0.92), Inches(0.20), Inches(11.95), Inches(0.44))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.name = FONT_FAMILY
    run.font.size = Pt(22)
    run.font.bold = True
    run.font.color.rgb = TEXT_PRIMARY

    rule = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.45), Inches(0.70), Inches(12.43), Inches(0.015)
    )
    rule.fill.solid()
    rule.fill.fore_color.rgb = DIVIDER_GRAY
    rule.line.fill.background()


def add_footer(slide, left_text: str, page_str: str) -> None:
    """Adds clean muted footer with source note on the left and page number on the right."""
    tb_l = slide.shapes.add_textbox(Inches(0.45), Inches(7.13), Inches(10.8), Inches(0.28))
    tf_l = tb_l.text_frame
    tf_l.margin_left = tf_l.margin_right = tf_l.margin_top = tf_l.margin_bottom = 0
    p_l = tf_l.paragraphs[0]
    r_l = p_l.add_run()
    r_l.text = left_text
    r_l.font.name = FONT_FAMILY
    r_l.font.size = Pt(9.5)
    r_l.font.color.rgb = TEXT_MUTED

    tb_r = slide.shapes.add_textbox(Inches(11.4), Inches(7.13), Inches(1.48), Inches(0.28))
    tf_r = tb_r.text_frame
    tf_r.margin_left = tf_r.margin_right = tf_r.margin_top = tf_r.margin_bottom = 0
    p_r = tf_r.paragraphs[0]
    p_r.alignment = PP_ALIGN.RIGHT
    r_r = p_r.add_run()
    r_r.text = page_str
    r_r.font.name = FONT_FAMILY
    r_r.font.size = Pt(9.5)
    r_r.font.bold = True
    r_r.font.color.rgb = TEXT_MUTED


def add_card(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    border_color: RGBColor,
    fill_color: RGBColor,
    line_pt: float = 1.35,
    dashed: bool = False,
    radius: int = 3000,
):
    """Creates a flat rounded-rectangle card with crisp colored border and pastel fill."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    set_round_radius(card, radius)
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = border_color
    card.line.width = Pt(line_pt)
    card.shadow.inherit = False
    if dashed:
        card.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    return card


def add_divider(slide, x: float, y: float, w: float, color: RGBColor = DIVIDER_GRAY) -> None:
    """Adds a crisp 1px horizontal divider inside a card."""
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(0.012))
    line.fill.solid()
    line.fill.fore_color.rgb = color
    line.line.fill.background()


def add_rich_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    lines: list[tuple],
    line_spacing: float = 1.22,
    space_after_pt: float = 4.0,
    valign=MSO_ANCHOR.TOP,
):
    """Adds a textbox with structured (bold_prefix, body_text, font_pt, prefix_color, body_color) tuples."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Pt(2)
    tf.margin_top = tf.margin_bottom = Pt(1)
    tf.vertical_anchor = valign

    for idx, item in enumerate(lines):
        prefix, body, pt, p_color, b_color = item
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        if prefix:
            r1 = p.add_run()
            r1.text = prefix
            r1.font.name = FONT_FAMILY
            r1.font.size = Pt(pt)
            r1.font.bold = True
            r1.font.color.rgb = p_color
        if body:
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_FAMILY
            r2.font.size = Pt(pt)
            r2.font.bold = False
            r2.font.color.rgb = b_color
    return tb


def add_bottom_bar(
    slide,
    label: str,
    body: str,
    border_color: RGBColor,
    fill_color: RGBColor,
    label_color: RGBColor,
    y: float = 6.50,
    h: float = 0.50,
    font_pt: float = 11.5,
) -> None:
    """Adds a clean bottom conclusion/callout bar."""
    add_card(slide, 0.45, y, 12.43, h, border_color, fill_color, line_pt=1.35, radius=10000)
    add_rich_text(
        slide,
        0.62,
        y + 0.04,
        12.10,
        h - 0.08,
        [(label, body, font_pt, label_color, TEXT_PRIMARY)],
        line_spacing=1.15,
        space_after_pt=0.0,
        valign=MSO_ANCHOR.MIDDLE,
    )


def add_arrow(slide, x: float, y: float, w: float = 0.24, h: float = 0.22, color: RGBColor = BLUE_BORDER) -> None:
    """Adds a clean flat right arrow connector for pipeline diagrams."""
    arr = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    arr.fill.solid()
    arr.fill.fore_color.rgb = color
    arr.line.fill.background()


def style_table_cell(cell, text: str, font_pt: float, bold: bool, color: RGBColor, fill: RGBColor | None = None, align=PP_ALIGN.CENTER):
    """Applies clean academic styling to a native PowerPoint table cell."""
    if fill is not None:
        cell.fill.solid()
        cell.fill.fore_color.rgb = fill
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    cell.margin_left = Pt(6)
    cell.margin_right = Pt(6)
    cell.margin_top = Pt(3)
    cell.margin_bottom = Pt(3)
    tf = cell.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = 1.12
    r = p.add_run()
    r.text = text
    r.font.name = FONT_FAMILY
    r.font.size = Pt(font_pt)
    r.font.bold = bold
    r.font.color.rgb = color


def set_cell_borders(cell, border_hex: str = "D1D5DB", width_emu: int = 6350) -> None:
    """Sets thin subtle borders on a table cell."""
    tcPr = cell._tc.get_or_add_tcPr()
    for side in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{side}")
        if old is not None:
            tcPr.remove(old)
        ln = parse_xml(
            f'<a:{side} {nsdecls("a")} w="{width_emu}" cap="flat" cmpd="sng" algn="ctr">'
            f'<a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill>'
            f'</a:{side}>'
        )
        tcPr.append(ln)


# ---------------------------------------------------------------------------
# Individual Slides
# ---------------------------------------------------------------------------
def build_slide_01_cover(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_top_accent_bar(slide)

    # Top pill tag
    pill = add_card(slide, 0.55, 0.36, 3.35, 0.38, BLUE_BORDER, BLUE_FILL, line_pt=1.2, radius=30000)
    tf_p = pill.text_frame
    tf_p.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf_p.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "研究生科研阶段汇报 · 2026-12-09"
    r.font.name = FONT_FAMILY
    r.font.size = Pt(11.5)
    r.font.bold = True
    r.font.color.rgb = BLUE_TITLE

    # Main Title
    add_rich_text(
        slide,
        0.55,
        0.92,
        12.2,
        0.72,
        [("长视频视觉记忆压缩与高效推理", "", 34, TEXT_PRIMARY, TEXT_PRIMARY)],
        space_after_pt=0,
    )
    # English Subtitle
    add_rich_text(
        slide,
        0.55,
        1.64,
        12.2,
        0.40,
        [("", "Budgeted Visual Memory Compression and Efficient Inference for Long Videos", 15.5, TEXT_SECONDARY, TEXT_SECONDARY)],
        space_after_pt=0,
    )

    # Ochre Highlight Banner
    add_card(slide, 0.55, 2.15, 7.60, 0.48, OCHRE_BORDER, OCHRE_FILL, line_pt=1.35, radius=10000)
    add_rich_text(
        slide,
        0.72,
        2.19,
        7.30,
        0.40,
        [("Cycle 1 独立确认结果与 Cycle 2 研究计划", "", 14, OCHRE_TITLE, OCHRE_TITLE)],
        space_after_pt=0,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # 2x2 Summary Cards (Reference 1 numbered block style)
    cards = [
        (
            0.55, 2.86, 5.95, 1.85, OCHRE_BORDER, OCHRE_FILL, OCHRE_TITLE,
            "1", "研究目标",
            "固定视觉 Token / KV 预算下，追求「准确率 × 压缩率 × 真实 GPU 加速」三维 Pareto 前沿。",
            "主档设定：512 帧输入 · 视觉 token cap 1900 / 题（约 110 MiB KV）",
        ),
        (
            6.83, 2.86, 5.95, 1.85, BLUE_BORDER, BLUE_FILL, BLUE_TITLE,
            "2", "评测基准",
            "Video-MME long 长视频问答：开发集 32 视频 / 96 题，独立盲测集 60 视频 / 180 题。",
            "核心对照：STC · Video-MemComp · FluxMem（失配单列）",
        ),
        (
            0.55, 4.92, 5.95, 1.85, OLIVE_BORDER, OLIVE_FILL, OLIVE_TITLE,
            "3", "基座与算力",
            "Qwen2.5-VL-7B-Instruct（bfloat16，SDPA 后端），云端单卡 GPU 完成全量真机评测。",
            "Run 39 四方法同卡 RTX 5090；早期诊断 RTX PRO 6000",
        ),
        (
            6.83, 4.92, 5.95, 1.85, SLATE_BORDER, SLATE_FILL, TEXT_PRIMARY,
            "4", "当前阶段",
            "Cycle 1 结项：独立盲测未复现开发集领先；Run 40 止损第 0 层评分，待定 Cycle 2 方向。",
            "实验记录完整覆盖 Run 1–40（含 dev32 失败分解）",
        ),
    ]
    for cx, cy, cw, ch, bcol, fcol, tcol, num, ctitle, body, sub in cards:
        add_card(slide, cx, cy, cw, ch, bcol, fcol, line_pt=1.35, radius=3500)
        add_badge(slide, cx + 0.20, cy + 0.18, num, size=0.34, font_pt=12)
        add_rich_text(
            slide, cx + 0.64, cy + 0.16, cw - 0.84, 0.36,
            [(ctitle, "", 15, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        add_rich_text(
            slide, cx + 0.20, cy + 0.60, cw - 0.40, 0.66,
            [("", body, 12, TEXT_PRIMARY, TEXT_PRIMARY)],
            line_spacing=1.22, space_after_pt=0,
        )
        # Clean inner pill strip
        add_card(slide, cx + 0.20, cy + 1.32, cw - 0.40, 0.38, bcol, WHITE, line_pt=0.9, radius=8000)
        add_rich_text(
            slide, cx + 0.32, cy + 1.34, cw - 0.64, 0.34,
            [("", sub, 10.5, TEXT_SECONDARY, TEXT_SECONDARY)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )

    add_divider(slide, 0.55, 6.98, 12.23, DIVIDER_GRAY)
    add_footer(
        slide,
        "同济大学工程智能研究院 · 导师：汤凯华 教授",
        "研究方向：多模态智能体 —— 长程视觉记忆压缩与按需回查",
    )


def build_slide_02_goals(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "2", "研究目标与问题定义")

    # Left Ochre Card: Pain Points
    add_card(slide, 0.45, 0.88, 5.95, 5.42, OCHRE_BORDER, OCHRE_FILL, line_pt=1.4, radius=3000)
    add_card(slide, 0.65, 1.06, 5.55, 0.42, OCHRE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 0.78, 1.09, 5.30, 0.36,
        [("痛点：长程视觉历史让记忆膨胀、证据被稀释", "", 13.5, OCHRE_TITLE, OCHRE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    pain_items = [
        (
            "① Token / KV 持续膨胀：",
            "512 帧全量输入下 KV 均值 1,742.3 MiB、解码 4.53 s、峰值显存 23,208.3 MiB（约 22.7 GiB）；已逼近 24 GiB 单卡设计上限（Run 13 帧数阶梯，3 视频 / 9 题 Full 基线）。",
        ),
        (
            "② 静态剪枝不可逆：",
            "FastV 式一次性静态剪枝中，关键视觉 token 若在浅层被提前移除，通常难以在同一次前向内恢复。",
        ),
        (
            "③ 背景混杂干扰：",
            "前期穿戴商品实验观察到冗余背景与多目标会推高误判；长程视频中静态背景是否同样引发高注意力锚点混杂，仍待实证检验。",
        ),
    ]
    y_cur = 1.66
    for idx, (pfx, bdy) in enumerate(pain_items):
        add_card(slide, 0.65, y_cur, 5.55, 1.38, OCHRE_BORDER, WHITE, line_pt=0.9, radius=4000)
        add_rich_text(
            slide, 0.80, y_cur + 0.12, 5.25, 1.14,
            [(pfx, bdy, 11.5, OCHRE_TITLE, TEXT_PRIMARY)],
            line_spacing=1.26, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        y_cur += 1.52

    # Right Blue Card: Research Questions & Targets
    add_card(slide, 6.62, 0.88, 6.26, 5.42, BLUE_BORDER, BLUE_FILL, line_pt=1.4, radius=3000)
    add_card(slide, 6.82, 1.06, 5.86, 0.42, BLUE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 6.95, 1.09, 5.60, 0.36,
        [("研究问题与量化目标", "", 13.5, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    rq_items = [
        ("核心问题：", "固定视觉 Token 与推理预算下，如何实现去混杂的视觉记忆压缩，在压低计算与显存的同时保住关键任务证据？"),
        ("三维 Pareto 目标：", "任务准确率 × Token/KV 压缩比 × 真实 GPU 端到端加速，辅以多预算曲线下面积（AUABC）评估稳健性。"),
        ("统计与防泄漏纪律：", "同底座、同题目、同资源上限；以独立视频为聚类单元计算 Bootstrap 95% CI，簇级双侧置换检验经 Holm 校正，逐题精确 McNemar 另报。"),
        ("导师对标要求：", "以 STC、Video-MemComp、FluxMem 三篇 2026 顶会公开实现为核心对照，逐项检验能否在可比条件下超越。"),
    ]
    y_cur = 1.66
    for pfx, bdy in rq_items:
        add_card(slide, 6.82, y_cur, 5.86, 1.03, BLUE_BORDER, WHITE, line_pt=0.9, radius=4000)
        add_rich_text(
            slide, 6.97, y_cur + 0.08, 5.56, 0.87,
            [(pfx, bdy, 11.2, BLUE_TITLE, TEXT_PRIMARY)],
            line_spacing=1.22, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        y_cur += 1.15

    add_bottom_bar(
        slide,
        "可检验问题（Cycle 2 候选）：",
        "在总计算与 KV 成本严格受控的前提下，问题条件信息（Query Conditioning）能否稳定减少压缩相关退化？",
        OLIVE_BORDER,
        OLIVE_FILL,
        OLIVE_TITLE,
    )
    add_footer(slide, "Video-MME · Qwen2.5-VL-7B-Instruct · bf16 · 512f 全量资源数值见 Run 13 scaling_full_summary.json", "02 / 10")


def build_slide_03_method(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "3", "方法：候选压缩器与三大核心对照")

    # Top Dashed Pipeline Container (Reference 2 dashed container style)
    add_card(slide, 0.45, 0.86, 12.43, 2.02, BLUE_BORDER, BLUE_FILL, line_pt=1.4, dashed=True, radius=3000)
    add_badge(slide, 0.64, 1.00, "1", size=0.30, font_pt=11)
    add_rich_text(
        slide, 1.02, 0.98, 11.6, 0.34,
        [("候选主方法：StreamingZeroProbe_spatial2x2_merge_only（Cycle 1 冻结配置）", "", 13.5, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    steps = [
        ("有序 512 帧", "同一 videos 入口\n统一抽帧序列", SLATE_BORDER, WHITE, TEXT_PRIMARY),
        ("ViT 全量视觉编码", "主要耗时来源\n（详剖见 P06）", OCHRE_BORDER, OCHRE_FILL, OCHRE_TITLE),
        ("问题无关选择", "帧间差分打分\n+ 2×2 空间配额", BLUE_BORDER, WHITE, BLUE_TITLE),
        ("merge_only 合并", "block=2 · thr=0.5\n纯 2D 注意力", OLIVE_BORDER, OLIVE_FILL, OLIVE_TITLE),
        ("cap1900 → LM 作答", "约 110.4 MiB KV\n无问题条件信息", BLUE_BORDER, WHITE, BLUE_TITLE),
    ]
    sx = 0.65
    sw = 2.12
    gap = 0.36
    for idx, (stitle, sdesc, bcol, fcol, tcol) in enumerate(steps):
        add_card(slide, sx, 1.44, sw, 1.24, bcol, fcol, line_pt=1.2, radius=4000)
        add_rich_text(
            slide, sx + 0.10, 1.54, sw - 0.20, 1.04,
            [(stitle + "\n", sdesc, 11.5, tcol, TEXT_SECONDARY)],
            line_spacing=1.25, space_after_pt=2, valign=MSO_ANCHOR.MIDDLE,
        )
        if idx < len(steps) - 1:
            add_arrow(slide, sx + sw + 0.06, 1.94, w=0.24, h=0.22, color=BLUE_BORDER)
        sx += sw + gap

    # Middle 3 Baseline Cards
    baselines = [
        (
            0.45, BLUE_BORDER, BLUE_FILL, BLUE_TITLE, False,
            "STC（CVPR 2026）",
            "最快的核心对照：选择性 ViT 特征缓存复用（cacher=selective, interval=2, update=0.25）+ 剪枝，主档 strict_matched（cap1900 / 110.43 MiB）。",
            "盲测 98/180 (54.4%) · 前向均值 1,325.6 ms",
        ),
        (
            4.67, OLIVE_BORDER, OLIVE_FILL, OLIVE_TITLE, False,
            "Video-MemComp（ACM MM 2026）",
            "本地适配的逐层代理 prefill 压缩（kv_budget=1750, tri_hybrid），盲测准确率最高，但延时与过程 KV 驻留开销最大。",
            "盲测 102/180 (56.7%) · 前向均值 5,890.5 ms",
        ),
        (
            8.89, RED_BORDER, RED_FILL, RED_TITLE, True,
            "FluxMem（CVPR 2026）",
            "官方算法流式记忆（short=2, medium=4, sim=0.32）；主档最终 KV 均值高出候选 +16.0%，资源失配单列，不压紧凑预算。",
            "盲测 97/180 (53.9%) · +16.0% KV (失配)",
        ),
    ]
    for bx, bcol, fcol, tcol, is_dashed, btitle, bdesc, bstat in baselines:
        add_card(slide, bx, 3.06, 3.99, 2.26, bcol, fcol, line_pt=1.35, dashed=is_dashed, radius=3000)
        add_card(slide, bx + 0.18, 3.22, 3.63, 0.38, bcol, WHITE, line_pt=1.0, radius=8000)
        add_rich_text(
            slide, bx + 0.30, 3.24, 3.39, 0.34,
            [(btitle, "", 12.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        add_rich_text(
            slide, bx + 0.18, 3.70, 3.63, 1.00,
            [("", bdesc, 11.0, TEXT_PRIMARY, TEXT_PRIMARY)],
            line_spacing=1.22, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        add_card(slide, bx + 0.18, 4.78, 3.63, 0.38, bcol, WHITE, line_pt=1.0, radius=8000)
        add_rich_text(
            slide, bx + 0.28, 4.80, 3.43, 0.34,
            [(bstat, "", 10.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )

    # Bottom Protocol & Version Box
    add_card(slide, 0.45, 5.52, 12.43, 1.46, SLATE_BORDER, SLATE_FILL, line_pt=1.2, radius=3000)
    add_rich_text(
        slide, 0.65, 5.62, 12.03, 1.26,
        [
            ("资源匹配协议：", "strict = 逐题最大正差 ≤ +2.0 MiB 且均值 ∈ [95%, 100%] 参照最终 KV；band = 均值差在 ±5% 内；unmatched = 失配如实单列。协议仅约束最终主缓存 KV，不代表压缩过程峰值（如 VMC 过程代理缓存）。", 10.8, TEXT_PRIMARY, TEXT_SECONDARY),
            ("代码与复现版本：", "STC 本地适配 eval_stc.py；Video-MemComp 本地适配自 hhnk666/VideoMemComp@754fcc4（--deterministic）；FluxMem 加载 ShareLab-SII/FluxMem@6fdbf65（--deterministic --seed 42）。均为可比条件复现，不以单档替代原论文全部曲线。", 10.8, TEXT_PRIMARY, TEXT_SECONDARY),
        ],
        line_spacing=1.24, space_after_pt=5, valign=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, "冻结配置见 docs/research/2026-12-08-frozen-protocol.md · merge_with_logw 保留作消融", "03 / 10")


def build_slide_04_protocol(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "4", "评测协议：开发、独立盲测与性能子集分用途管理")

    # Top 3 Dataset Cards
    datasets = [
        (
            0.45, OCHRE_BORDER, OCHRE_FILL, OCHRE_TITLE, "1", "开发集 dev32",
            "32 视频 / 96 题：用于 Run 1–34 多轮开发与调参；Run 37 补跑冻结确定性复测；Run 40 在其中 7 视频（dev7, 21 题）做小批止损验证。",
            "边界说明：区域框与答案仅用于事后失败诊断，推理仅用视觉特征与空间位置。",
            "定位：只产生候选信号，不作超越证据",
        ),
        (
            4.67, BLUE_BORDER, BLUE_FILL, BLUE_TITLE, "2", "独立盲测 blind60（Run 39）",
            "60 独立长视频 / 180 题（512f 主档）：严格排除全部 116 个历史试点、开发与诊断视频，overlap = 0，冻结协议后一次性运行。",
            "Manifest SHA-256：3524de4f52479c35...（原始清单待从云端补档本地重算 SHA）。",
            "定位：唯一确认证据，结果不用于回调参数",
        ),
        (
            8.89, OLIVE_BORDER, OLIVE_FILL, OLIVE_TITLE, "3", "性能子集 profile4",
            "4 个代表性开发视频 / 12 题（Run 33–38）：用于模块级耗时 Profile、过程 KV 边界采样、确定性门禁及交错重复测时。",
            "抽样原则：按视觉网格与文本长度覆盖边界，不依据准确率或答案挑选样本。",
            "定位：只定位成本，不代表全体资源均值",
        ),
    ]
    for dx, bcol, fcol, tcol, num, dtitle, dbody, dnote, dtag in datasets:
        add_card(slide, dx, 0.88, 3.99, 3.30, bcol, fcol, line_pt=1.35, radius=3000)
        add_badge(slide, dx + 0.18, 1.04, num, size=0.32, font_pt=11)
        add_rich_text(
            slide, dx + 0.58, 1.02, 3.25, 0.36,
            [(dtitle, "", 13.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        add_rich_text(
            slide, dx + 0.18, 1.48, 3.63, 1.25,
            [("", dbody, 11.2, TEXT_PRIMARY, TEXT_PRIMARY)],
            line_spacing=1.24, space_after_pt=0,
        )
        add_rich_text(
            slide, dx + 0.18, 2.74, 3.63, 0.72,
            [("", dnote, 10.2, TEXT_SECONDARY, TEXT_SECONDARY)],
            line_spacing=1.20, space_after_pt=0,
        )
        add_card(slide, dx + 0.18, 3.58, 3.63, 0.42, bcol, WHITE, line_pt=1.0, radius=8000)
        add_rich_text(
            slide, dx + 0.28, 3.61, 3.43, 0.36,
            [(dtag, "", 10.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )

    # Bottom 2 Dashed Protocol Panels
    add_card(slide, 0.45, 4.38, 6.08, 1.92, PURPLE_BORDER, PURPLE_FILL, line_pt=1.3, dashed=True, radius=3000)
    add_rich_text(
        slide, 0.65, 4.50, 5.68, 1.68,
        [
            ("预注册统计检验族（Run 39）：", "", 12.5, PURPLE_TITLE, PURPLE_TITLE),
            ("", "• 主检验族：512f 主档下「候选 vs STC / VMC / FluxMem」共 3 项成对比较。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "• 统计方法：以 video_id 为聚类单元做 2,000 次整簇 Bootstrap 95% CI；双侧簇级置换检验经 Holm-Bonferroni 多重校正；逐题精确 McNemar 检验另行报告。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "• 纪律边界：128f 补充档不混入主检验族；60 视频未给出事前功效依据。", 10.5, TEXT_SECONDARY, TEXT_SECONDARY),
        ],
        line_spacing=1.22, space_after_pt=4,
    )

    add_card(slide, 6.80, 4.38, 6.08, 1.92, SLATE_BORDER, SLATE_FILL, line_pt=1.3, dashed=True, radius=3000)
    add_rich_text(
        slide, 7.00, 4.50, 5.68, 1.68,
        [
            ("环境与测时口径如实标注：", "", 12.5, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "• 注意力后端：RTX 5090 (CUDA 13.0) 未安装 flash_attn（FA2 未实测），四方法统一锁定 sdpa 语义一致后端。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "• 确定性开关：VMC 与 FluxMem 启用 --deterministic（Run 36 dev4 门禁 0 翻转、0 logit 差 PASS）；候选与 STC 未统一开启。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "• 测时口径：Run 38 为 dev4 三轮交错（未完全位置平衡，先题内取中位数再跨题汇总）；Run 39 为盲测单次跨 180 题均值。", 10.5, TEXT_SECONDARY, TEXT_SECONDARY),
        ],
        line_spacing=1.22, space_after_pt=4,
    )

    add_bottom_bar(
        slide,
        "核心原则：",
        "「是否超越基线」只认独立盲测 + 预注册 Holm 检验族；开发集高分仅作假设信号，不能替代独立确认。",
        BLUE_BORDER,
        BLUE_FILL,
        BLUE_TITLE,
    )
    add_footer(slide, "依据：Run 36 门禁 · Run 37 确定性补测 · Run 38 交错测时 · Run 39 盲测总结", "04 / 10")


def build_slide_05_acc_results(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "5", "关键结果 ①：开发集领先在独立盲测中反转")

    # Left Card with Native Clustered Column Chart
    add_card(slide, 0.45, 0.88, 7.50, 5.42, BLUE_BORDER, WHITE, line_pt=1.35, radius=3000)
    add_rich_text(
        slide, 0.65, 1.00, 7.10, 0.34,
        [("四方法准确率对比（%）：开发集 dev32（96 题）vs 独立盲测 blind60（180 题，512f）", "", 13, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0,
    )

    chart_data = CategoryChartData()
    chart_data.categories = ["Candidate", "STC", "Video-MemComp", "FluxMem*"]
    chart_data.add_series("开发集 dev32 (96q)", (54.2, 50.0, 41.7, 49.0))
    chart_data.add_series("独立盲测 blind60 (180q)", (53.3, 54.4, 56.7, 53.9))

    chart_frame = slide.shapes.add_chart(
        XL_CHART_TYPE.COLUMN_CLUSTERED,
        Inches(0.62), Inches(1.42), Inches(7.16), Inches(4.08),
        chart_data,
    )
    chart = chart_frame.chart
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.TOP
    chart.legend.include_in_layout = False
    chart.legend.font.name = FONT_FAMILY
    chart.legend.font.size = Pt(11)

    plot = chart.plots[0]
    plot.gap_width = 110
    plot.overlap = -15
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.number_format = '0.0"%"'
    dl.font.name = FONT_FAMILY
    dl.font.size = Pt(10)
    dl.font.bold = True
    dl.font.color.rgb = TEXT_PRIMARY

    series_colors = [OCHRE_ACCENT, BLUE_BORDER]
    for s_idx, ser in enumerate(plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = series_colors[s_idx]

    val_axis = chart.value_axis
    val_axis.minimum_scale = 30.0
    val_axis.maximum_scale = 65.0
    val_axis.major_unit = 5.0
    val_axis.has_major_gridlines = True
    val_axis.major_gridlines.format.line.color.rgb = DIVIDER_GRAY
    val_axis.tick_labels.number_format = '0"%"'
    val_axis.tick_labels.font.name = FONT_FAMILY
    val_axis.tick_labels.font.size = Pt(10)
    val_axis.tick_labels.font.color.rgb = TEXT_SECONDARY

    cat_axis = chart.category_axis
    cat_axis.tick_labels.font.name = FONT_FAMILY
    cat_axis.tick_labels.font.size = Pt(11)
    cat_axis.tick_labels.font.bold = True
    cat_axis.tick_labels.font.color.rgb = TEXT_PRIMARY

    add_rich_text(
        slide, 0.65, 5.58, 7.10, 0.60,
        [("", "正确题数：dev32 = 52 / 48 / 40 / 47（/96）；blind60 = 96 / 98 / 102 / 97（/180）。\n*FluxMem：dev32 取 Run 37 确定性复测；在 dev32 与 blind60 的 512f 主档均为资源失配（KV 超预算），单列不直接排名。", 9.8, TEXT_SECONDARY, TEXT_SECONDARY)],
        line_spacing=1.20, space_after_pt=0,
    )

    # Right Top Red Card: Ranking Reversal
    add_card(slide, 8.15, 0.88, 4.73, 2.48, RED_BORDER, RED_FILL, line_pt=1.35, radius=3000)
    add_card(slide, 8.33, 1.04, 4.37, 0.38, RED_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 8.45, 1.06, 4.13, 0.34,
        [("领先幅度反转（dev32 → blind60）", "", 12.5, RED_TITLE, RED_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rich_text(
        slide, 8.33, 1.54, 4.37, 1.68,
        [
            ("• 对 Video-MemComp：", "+12.5 pp（52 vs 40） → −3.3 pp（96 vs 102）", 11.5, RED_TITLE, RED_TITLE),
            ("• 对 STC：", "+4.2 pp（52 vs 48） → −1.1 pp（96 vs 98）", 11.5, RED_TITLE, RED_TITLE),
            ("• 严格匹配组排序：", "Video-MemComp 56.7% > STC 54.4% > Candidate 53.3%；FluxMem 53.9% 资源失配（+16.0% KV）单列。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY),
        ],
        line_spacing=1.25, space_after_pt=5,
    )

    # Right Bottom Blue Card: Statistical Interpretation
    add_card(slide, 8.15, 3.54, 4.73, 2.76, BLUE_BORDER, BLUE_FILL, line_pt=1.35, radius=3000)
    add_card(slide, 8.33, 3.70, 4.37, 0.38, BLUE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 8.45, 3.72, 4.13, 0.34,
        [("预注册统计判读（180 题 / 60 簇）", "", 12.5, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rich_text(
        slide, 8.33, 4.18, 4.37, 1.98,
        [
            ("• Holm 多重校正：", "vs STC p=1.0000（CI [−7.2, +5.0] pp）；vs VMC p=1.0000（CI [−10.6, +3.3] pp）；vs FluxMem p=1.0000（CI [−6.7, +5.6] pp）。", 11.0, BLUE_TITLE, TEXT_PRIMARY),
            ("• McNemar 胜负：", "vs STC 16/18；vs VMC 18/24（p=0.4408）；vs FluxMem 14/15。", 11.0, BLUE_TITLE, TEXT_PRIMARY),
            ("• 边界说明：", "60 簇下 CI 跨度约 12–14 pp，既不能宣称超越，也不能宣称「持平」或「等效」。", 10.8, TEXT_PRIMARY, TEXT_SECONDARY),
        ],
        line_spacing=1.22, space_after_pt=4,
    )

    add_bottom_bar(
        slide,
        "结论：",
        "Cycle 1 正式判定为「独立盲测未确认超越三基线」；按预注册纪律封存全部配置与输出，不回调任何参数。",
        RED_BORDER,
        RED_FILL,
        RED_TITLE,
    )
    add_footer(slide, "来源：Run 32 开发矩阵 + Run 37 确定性复测（96 题）· Run 39 BLIND_SUMMARY.md & compare_blind_512f.json（180 题）", "05 / 10")


def build_slide_06_efficiency(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "6", "关键结果 ②：准确率—延时—显存的真实取舍")

    # Top-Left Card with Native Table
    add_card(slide, 0.45, 0.88, 6.25, 3.30, BLUE_BORDER, WHITE, line_pt=1.35, radius=3000)
    add_rich_text(
        slide, 0.63, 0.98, 5.90, 0.30,
        [("Run 39 盲测资源与耗时（512f，60 视频 / 180 题均值）", "", 12.5, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0,
    )

    tbl_shape = slide.shapes.add_table(5, 6, Inches(0.60), Inches(1.34), Inches(5.95), Inches(2.20))
    tbl = tbl_shape.table
    col_widths = [1.30, 0.72, 0.90, 1.15, 0.94, 0.94]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)

    headers = ["方法", "Acc", "KV (MiB)", "资源分级", "Fwd (ms)", "Wall (ms)"]
    for c_idx, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        style_table_cell(cell, h_txt, 10.0, True, WHITE, BLUE_BORDER)
        set_cell_borders(cell, "2F5D9A")

    rows = [
        ("Candidate", "53.3%", "110.43", "reference", "2235.8", "2914.4", False),
        ("STC", "54.4%", "110.43", "strict", "1325.6", "2009.4", False),
        ("Video-MemComp", "56.7%", "108.86", "strict", "5890.5", "6575.7", False),
        ("FluxMem", "53.9%", "128.10", "unmatched", "2851.6", "3540.0", True),
    ]
    for r_idx, row_vals in enumerate(rows, 1):
        is_warn = row_vals[6]
        bg = RED_FILL if is_warn else (SLATE_FILL if r_idx % 2 == 0 else WHITE)
        for c_idx in range(6):
            cell = tbl.cell(r_idx, c_idx)
            txt = row_vals[c_idx]
            fg = RED_TITLE if (is_warn and c_idx in (2, 3)) else (BLUE_TITLE if (r_idx == 1 and c_idx == 0) else TEXT_PRIMARY)
            bld = (c_idx == 0) or (is_warn and c_idx in (2, 3))
            al = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            style_table_cell(cell, txt, 9.8, bld, fg, bg, align=al)
            set_cell_borders(cell, "D1D5DB")

    add_rich_text(
        slide, 0.62, 3.62, 5.90, 0.48,
        [("", "峰值显存（Peak GPU）：19,413.0–19,875.4 MiB（约 19.0–19.4 GiB）；FluxMem 最终 KV 高出候选 +16.00%，属失配对照。", 9.5, TEXT_SECONDARY, TEXT_SECONDARY)],
        line_spacing=1.18, space_after_pt=0,
    )

    # Top-Right Card with Native Horizontal Bar Chart
    add_card(slide, 6.88, 0.88, 6.00, 3.30, BLUE_BORDER, WHITE, line_pt=1.35, radius=3000)
    add_rich_text(
        slide, 7.06, 0.98, 5.65, 0.30,
        [("180 题均值前向 / 端到端耗时（ms，越低越好）", "", 12.5, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0,
    )

    c_data = CategoryChartData()
    c_data.categories = ["Candidate", "STC", "Video-MemComp", "FluxMem"]
    c_data.add_series("Forward (ms)", (2235.8, 1325.6, 5890.5, 2851.6))
    c_data.add_series("Wall (ms)", (2914.4, 2009.4, 6575.7, 3540.0))

    c_frame = slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED,
        Inches(7.02), Inches(1.30), Inches(5.72), Inches(2.78),
        c_data,
    )
    ch = c_frame.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.name = FONT_FAMILY
    ch.legend.font.size = Pt(10)

    pl = ch.plots[0]
    pl.gap_width = 90
    pl.has_data_labels = True
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.number_format = "#,##0.0"
    pl.data_labels.font.name = FONT_FAMILY
    pl.data_labels.font.size = Pt(9.0)
    pl.data_labels.font.bold = True
    pl.data_labels.font.color.rgb = TEXT_PRIMARY

    bar_colors = [BLUE_BORDER, RED_ACCENT]
    for idx, ser in enumerate(pl.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = bar_colors[idx]

    va = ch.value_axis
    va.minimum_scale = 0.0
    va.maximum_scale = 7600.0
    va.major_unit = 2000.0
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = DIVIDER_GRAY
    va.tick_labels.number_format = "#,##0"
    va.tick_labels.font.name = FONT_FAMILY
    va.tick_labels.font.size = Pt(9.5)
    va.tick_labels.font.color.rgb = TEXT_SECONDARY

    ca = ch.category_axis
    ca.tick_labels.font.name = FONT_FAMILY
    ca.tick_labels.font.size = Pt(10)
    ca.tick_labels.font.bold = True
    ca.tick_labels.font.color.rgb = TEXT_PRIMARY

    # Bottom-Left Ochre Card: Candidate Bottleneck
    add_card(slide, 0.45, 4.34, 6.25, 1.98, OCHRE_BORDER, OCHRE_FILL, line_pt=1.35, radius=3000)
    add_card(slide, 0.63, 4.48, 5.89, 0.36, OCHRE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 0.75, 4.50, 5.65, 0.32,
        [("候选瓶颈定位（Run 33，profile4，12 题）", "", 12, OCHRE_TITLE, OCHRE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rich_text(
        slide, 0.63, 4.92, 5.89, 0.80,
        [("", "比 STC 前向慢 853.9 ms = ViT 编码差 656.7 ms（76.9%）+ 选择 112.3 ms + 合并 84.9 ms；合并仅占候选前向 4.0%（2,148.8 ms 中的 84.9 ms）。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY)],
        line_spacing=1.22, space_after_pt=0,
    )
    add_card(slide, 0.63, 5.78, 5.89, 0.40, OCHRE_BORDER, WHITE, line_pt=0.9, radius=8000)
    add_rich_text(
        slide, 0.75, 5.81, 5.65, 0.34,
        [("决策：", "全量 ViT 是主成本；合并向量化补不平差距，正式跳过", 10.8, OCHRE_TITLE, TEXT_PRIMARY)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom-Right Olive Card: VMC Cost Structure
    add_card(slide, 6.88, 4.34, 6.00, 1.98, OLIVE_BORDER, OLIVE_FILL, line_pt=1.35, radius=3000)
    add_card(slide, 7.06, 4.48, 5.64, 0.36, OLIVE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 7.18, 4.50, 5.40, 0.32,
        [("VMC 的成本结构（Run 34 dev4 + Run 39）", "", 12, OLIVE_TITLE, OLIVE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )
    add_rich_text(
        slide, 7.06, 4.92, 5.64, 0.80,
        [("", "Run 34 过程 KV 边界观测均值 309.61 MiB（最大 316.42 MiB，重建交接期），约为最终主缓存 109.08 MiB 的 2.84 倍；Run 39 盲测前向 5.89 s，约为 STC 的 4.4 倍。", 11.0, TEXT_PRIMARY, TEXT_PRIMARY)],
        line_spacing=1.22, space_after_pt=0,
    )
    add_card(slide, 7.06, 5.78, 5.64, 0.40, OLIVE_BORDER, WHITE, line_pt=0.9, radius=8000)
    add_rich_text(
        slide, 7.18, 5.81, 5.40, 0.34,
        [("动机：", "高准确率与逐层代理 prefill / 过程 KV 峰值并存 → Cycle 2 方向 B", 10.8, OLIVE_TITLE, TEXT_PRIMARY)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    add_bottom_bar(
        slide,
        "结论：",
        "要在 Pareto 前沿上超越基线，必须同时回答「准确率提升」与「全量 ViT / 代理压缩成本」两个问题，而非只微调选择器。",
        BLUE_BORDER,
        BLUE_FILL,
        BLUE_TITLE,
    )
    add_footer(slide, "过程 KV 为 Run 34 dev4（4 视频 / 12 题）边界观测高水位，非 Run 39 全量实测；无诊断交错测时见 Run 38", "06 / 10")


def build_slide_07_mechanisms(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "7", "关键结果 ③：机制检验与负结果（如实报告）")

    quads = [
        (
            0.45, 0.88, OCHRE_BORDER, OCHRE_FILL, OCHRE_TITLE, "1", "熵门控按需回查 ≈ 随机回查",
            "96 视频 / 288 题（64 帧，budget_ratio=0.2）：严格前缀回查仅净增 +2 题（151 → 153，+0.7 pp）；AppendRecall 净 +3 题；同触发次数（K=96，20 种子）随机回查代理均值 52.50% ± 0.39 pp（均值净 +0.20 题）。",
            "结论：不确定性熵门控未证明优于同预算随机补选",
        ),
        (
            6.80, 0.88, BLUE_BORDER, BLUE_FILL, BLUE_TITLE, "2", "分辨率熵门控升级无收益",
            "32 长视频 / 96 题（32 帧）：单遍 280 / 392 / 560 px 准确率分别为 53.1% / 53.1% / 51.0%（51/51/49）；280 → 560 px 各阈值熵门控升级 52.1%–53.1%，与等触发随机门控 52.3%–52.9% 持平。",
            "结论：升分辨率路由未带来准确率增益，低清单遍几乎不掉点",
        ),
        (
            0.45, 3.68, PURPLE_BORDER, PURPLE_FILL, PURPLE_TITLE, "3", "早期小集对视觉 / 时序依赖偏弱",
            "20 视频 / 60 题（64 帧 Full 基线）：normal 53.3%（32/60）；text_only 与错配视频均 41.7%（−11.7 pp，置换 p=0.1462 / 0.0929，错配 CI [−21.7, −1.7] pp）；帧乱序反而 56.7%（+3.3 pp，p=0.6295）。",
            "边界：60 题属早期诊断观察，不能直接外推至 512f 主档",
        ),
        (
            6.80, 3.68, RED_BORDER, RED_FILL, RED_TITLE, "4", "Run 40：第 0 层问题评分止损",
            "dev7（7 视频 / 21 题，覆盖全部 9 道 selection_loss 题）：第 0 层 embed_tokens 问题评分 qw=0.5 得 6/21（28.6%）< 基线 qw=0.0 的 7/21（33.3%）；仅挽回 1/9 题、退化 2 题、全部 21/21 索引扰动；选择耗时 +1.89 ms（≤20 ms 门禁通过）。",
            "按预设判据 STOP：不扩展 dev32，不再搜第 0 层权重",
        ),
    ]
    for qx, qy, bcol, fcol, tcol, num, qtitle, qbody, qtag in quads:
        add_card(slide, qx, qy, 6.08, 2.62, bcol, fcol, line_pt=1.35, radius=3000)
        add_badge(slide, qx + 0.18, qy + 0.16, num, size=0.32, font_pt=11)
        add_rich_text(
            slide, qx + 0.58, qy + 0.14, 5.32, 0.36,
            [(qtitle, "", 13.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        add_rich_text(
            slide, qx + 0.18, qy + 0.58, 5.72, 1.40,
            [("", qbody, 11.0, TEXT_PRIMARY, TEXT_PRIMARY)],
            line_spacing=1.24, space_after_pt=0,
        )
        add_card(slide, qx + 0.18, qy + 2.06, 5.72, 0.40, bcol, WHITE, line_pt=1.0, radius=8000)
        add_rich_text(
            slide, qx + 0.30, qy + 2.09, 5.48, 0.34,
            [(qtag, "", 10.8, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )

    add_bottom_bar(
        slide,
        "结论：",
        "三条低成本增强路线（熵门控回查 / 分辨率升级 / 第 0 层问题评分）均未显示可重复收益；Layer-0 失败 ≠ 问题条件化失败，需在对齐浅层再检验。",
        OCHRE_BORDER,
        OCHRE_FILL,
        OCHRE_TITLE,
        font_pt=11.0,
    )
    add_footer(slide, "来源：Path 0 Gate Audit (288q) · Probe 2 Resolution (96q) · Visual/Temporal Controls (60q) · Run 40 cycle2_dev7_summary.json", "07 / 10")


def build_slide_08_analysis(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "8", "数据分析：失败分解与统计判读")

    # Left Ochre Card with Native Bar Chart (All 4 Error Categories)
    add_card(slide, 0.45, 0.88, 6.20, 5.42, OCHRE_BORDER, WHITE, line_pt=1.35, radius=3000)
    add_rich_text(
        slide, 0.63, 1.00, 5.84, 0.32,
        [("候选 44 道错题的证据边界分类（dev32，512f）", "", 13.0, OCHRE_TITLE, OCHRE_TITLE)],
        space_after_pt=0,
    )

    err_data = CategoryChartData()
    err_data.categories = [
        "合并污染（已验证）",
        "其他压缩对（全量错）",
        "选择丢失代理（Full 对）",
        "原因未明（全方法错）",
    ]
    err_data.add_series("错题数（/44）", (1, 2, 9, 32))

    err_frame = slide.shapes.add_chart(
        XL_CHART_TYPE.BAR_CLUSTERED,
        Inches(0.60), Inches(1.40), Inches(5.90), Inches(2.90),
        err_data,
    )
    ec = err_frame.chart
    ec.has_title = False
    ec.has_legend = False
    eplot = ec.plots[0]
    eplot.gap_width = 75
    eplot.has_data_labels = True
    eplot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    eplot.data_labels.number_format = '0" 题"'
    eplot.data_labels.font.name = FONT_FAMILY
    eplot.data_labels.font.size = Pt(10.5)
    eplot.data_labels.font.bold = True
    eplot.data_labels.font.color.rgb = TEXT_PRIMARY

    # Distinct colors per point: 32 unexplained highlighted in coral red, others in steel blue
    ser = eplot.series[0]
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = BLUE_BORDER
    pt_colors = [OLIVE_ACCENT, SLATE_ACCENT, OCHRE_ACCENT, RED_ACCENT]
    for p_idx, p_col in enumerate(pt_colors):
        pt = ser.points[p_idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = p_col

    eva = ec.value_axis
    eva.minimum_scale = 0.0
    eva.maximum_scale = 38.0
    eva.major_unit = 10.0
    eva.has_major_gridlines = True
    eva.major_gridlines.format.line.color.rgb = DIVIDER_GRAY
    eva.tick_labels.font.name = FONT_FAMILY
    eva.tick_labels.font.size = Pt(9.5)
    eva.tick_labels.font.color.rgb = TEXT_SECONDARY

    eca = ec.category_axis
    eca.tick_labels.font.name = FONT_FAMILY
    eca.tick_labels.font.size = Pt(10.0)
    eca.tick_labels.font.bold = True
    eca.tick_labels.font.color.rgb = TEXT_PRIMARY

    add_rich_text(
        slide, 0.65, 4.40, 5.80, 1.18,
        [("", "• 9 道 selection_loss_full512_right（20.5%）仅为「全量 512f 对、候选 hard/merge 均错」的代理标签，不等同已验证证据丢失；Run 40 针对这 9 题仅挽回 1/9。\n• 合并净效应为 +3（挽回 4 题 vs 污染 1 题），并非主失分源。", 10.5, TEXT_PRIMARY, TEXT_PRIMARY)],
        line_spacing=1.22, space_after_pt=0,
    )
    add_card(slide, 0.63, 5.66, 5.84, 0.46, RED_BORDER, RED_FILL, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 0.75, 5.70, 5.60, 0.38,
        [("32 道原因未明（72.7%）= 当前最大证据缺口，须先做 CPU 机制拆解", "", 10.8, RED_TITLE, RED_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    # Right Blue Card: 4 Statistical Rules
    add_card(slide, 6.85, 0.88, 6.03, 5.42, BLUE_BORDER, BLUE_FILL, line_pt=1.35, radius=3000)
    add_card(slide, 7.05, 1.06, 5.63, 0.40, BLUE_BORDER, WHITE, line_pt=1.0, radius=8000)
    add_rich_text(
        slide, 7.18, 1.09, 5.37, 0.34,
        [("统计与证据边界的四点判读", "", 13.0, BLUE_TITLE, BLUE_TITLE)],
        space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    rules = [
        ("① 不显著 ≠ 等效：", "对 VMC 的 95% CI 跨度约 14 pp（[−10.6, +3.3]），60 簇样本功效不足以可靠判别 3 pp 级真实差异。"),
        ("② 开发偏差不可事后消除：", "dev32 经多轮开发与调参，事后任何校正（含跨档 9 比较 Holm）都不能把开发集显著性变成独立确认证据。"),
        ("③ 资源失配须单列：", "FluxMem 在 dev32（+25.9% KV）与 blind60（+16.0% KV）均为 unmatched_over_budget，不与 strict 方法直接排名。"),
        ("④ 机制归类须可核验：", "无证据帧或保留索引支持的错题统一标为「原因未明」，严禁只凭题目与答案反猜压缩机制。"),
    ]
    y_r = 1.62
    for rpfx, rbdy in rules:
        add_card(slide, 7.05, y_r, 5.63, 1.04, BLUE_BORDER, WHITE, line_pt=0.9, radius=4000)
        add_rich_text(
            slide, 7.20, y_r + 0.08, 5.33, 0.88,
            [(rpfx, rbdy, 11.2, BLUE_TITLE, TEXT_PRIMARY)],
            line_spacing=1.22, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        y_r += 1.15

    add_bottom_bar(
        slide,
        "结论：",
        "当前最紧迫的不是「盲目再跑一轮 GPU」，而是对 32 道原因未明错题做证据分解，并基于目标增益做下一轮独立确认的样本量功效分析。",
        BLUE_BORDER,
        BLUE_FILL,
        BLUE_TITLE,
    )
    add_footer(slide, "来源：dev32_failure_decomposition/FAILURE_DECOMPOSITION.md · cycle2_query_score_dev7_run40/summary/CYCLE2_DEV7_REPORT.md", "08 / 10")


def build_slide_09_conclusions(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "9", "结论：Cycle 1 能说什么、不能说什么")

    cols = [
        (
            0.45, OLIVE_BORDER, OLIVE_FILL, OLIVE_TITLE, "1", "已证实（有独立证据）",
            [
                "① 独立盲测 + 预注册检验下，候选点估计均未高于三基线：96 vs 98 / 102 / 97（/180），三项 Holm 校正 p=1.0000；STC / VMC 按容差匹配，FluxMem 失配单列。",
                "② 开发集多轮调参的领先不可外推：对 VMC 从 +12.5 pp 反转为 −3.3 pp。",
                "③ 成本结构已定位：候选主成本是全量 ViT（比 STC 慢 656.7 ms）；VMC 在 Run 39 平均前向 5.89 s、Run 34 dev4 过程 KV 观测约 2.84× 主缓存。",
            ],
        ),
        (
            4.67, OCHRE_BORDER, OCHRE_FILL, OCHRE_TITLE, "2", "未证实（仍需新证据）",
            [
                "① 候选是否显著劣于或等效于基线：95% CI 跨越 0（如对 VMC [−10.6, +3.3] pp），功效不足，双向都不能下定论。",
                "② 问题条件化信息的真实价值：Run 40 仅否定了第 0 层 embed_tokens 评分这一种未对齐实现，尚未检验对齐浅层。",
                "③ Cycle 2 方向 A / B 的净收益：均属待检验假设，不预设必然超越。",
            ],
        ),
        (
            8.89, RED_BORDER, RED_FILL, RED_TITLE, "3", "不能宣称（纪律红线）",
            [
                "① 不把「差异不显著（p=1.0）」写成「与基线持平 / 等效」。",
                "② 不宣称「已证实盲选择存在固定天花板」或「已证实 Layer-0 未对齐是全部原因」。",
                "③ 严禁用 Run 39 盲测集回调参数或挑选配置；后续任何改法一律视为新开发周期（Cycle 2），未来确认须排除 ≥176 个已用视频。",
            ],
        ),
    ]
    for cx, bcol, fcol, tcol, num, ctitle, items in cols:
        add_card(slide, cx, 0.88, 3.99, 4.46, bcol, fcol, line_pt=1.35, radius=3000)
        add_badge(slide, cx + 0.18, 1.04, num, size=0.32, font_pt=11)
        add_rich_text(
            slide, cx + 0.58, 1.02, 3.25, 0.36,
            [(ctitle, "", 13.5, tcol, tcol)],
            space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
        )
        yc = 1.52
        for it in items:
            add_card(slide, cx + 0.16, yc, 3.67, 1.16, bcol, WHITE, line_pt=0.9, radius=4000)
            add_rich_text(
                slide, cx + 0.28, yc + 0.06, 3.43, 1.04,
                [("", it, 10.6, TEXT_PRIMARY, TEXT_PRIMARY)],
                line_spacing=1.20, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
            )
            yc += 1.25

    # Dashed Archive Scope Box
    add_card(slide, 0.45, 5.50, 12.43, 0.84, SLATE_BORDER, SLATE_FILL, line_pt=1.2, dashed=True, radius=3000)
    add_rich_text(
        slide, 0.65, 5.56, 12.03, 0.72,
        [("Cycle 1 封存范围：", "冻结代码（Run 39 记录 rely_commit 1927689，后续脚本/归档至 b4021fa）、盲测 manifest（SHA-256 3524de4f52479c35...，待云端补原件本地重算）、逐题输出与运行环境；FluxMem 复现性与 VMC 数值差已完整记入纠错记录，按原样保留、不粉饰。", 10.6, TEXT_PRIMARY, TEXT_SECONDARY)],
        line_spacing=1.22, space_after_pt=0, valign=MSO_ANCHOR.MIDDLE,
    )

    add_bottom_bar(
        slide,
        "总结：",
        "Cycle 1（问题无关盲选择线）正式结项封存；负结果与止损记录为下一步机制分解与样本量规划提供了清晰起点。",
        BLUE_BORDER,
        BLUE_FILL,
        BLUE_TITLE,
    )
    add_footer(slide, "依据：研究方向.md「Cycle 1 结项与 Cycle 2 候选假设」· 纠错记录第 108–110 项", "09 / 10")


def build_slide_10_next_plan(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_slide_header(slide, "10", "后续计划：按优先级推进，先证据、后 GPU、再确认")

    # Native Roadmap Table
    tbl_shape = slide.shapes.add_table(6, 4, Inches(0.45), Inches(0.88), Inches(12.43), Inches(4.62))
    tbl = tbl_shape.table
    widths = [2.45, 3.30, 3.18, 3.50]
    for i, w in enumerate(widths):
        tbl.columns[i].width = Inches(w)

    headers = ["优先级 / 步骤", "目的", "预期验证指标", "风险与停止条件"]
    for c_idx, h_txt in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        style_table_cell(cell, h_txt, 11.5, True, WHITE, BLUE_BORDER, align=PP_ALIGN.LEFT)
        set_cell_borders(cell, "2F5D9A")

    plan_rows = [
        (
            "P0 导师汇报\n（当前节点 / CPU）",
            "以 Cycle 1 盲测负结果 + dev32 分解 + Run 40 止损证据，汇报研究现状并请示 Cycle 2 优先方向。",
            "材料涵盖盲测四方法与 CI、三套数据分列、44 题归因（32 未明）、清晰可检验问题。",
            "措辞严守不把「不显著」写成「持平」；不代发、由本人当面/邮件汇报。",
            BLUE_TITLE,
        ),
        (
            "P0.5 失败分解 + 功效分析\n（CPU，可并行）",
            "拆解 32 道原因未明错题；基于目标效应量估算可靠检测 3–5 pp 差异所需的独立簇数。",
            "44 道错题全部归类或标「不确定」；输出样本量–检验功效曲线。",
            "无帧/索引证据不猜机制；若查看 Run 39 逐题案例，立即将其登记为 Cycle 2 已用数据。",
            OCHRE_TITLE,
        ),
        (
            "P1 方向 A：浅层跨模态对齐问题评分（GPU 小批）",
            "固定单层（如第 2 层原型/分块相关性）、单一评分，检验能否挽回 selection_loss 且不损伤原做对题。",
            "dev7 21 题平均额外选择耗时 ≤ 20 ms/题；净增正且零退化后再预登记扩至 dev32。",
            "21 题小样本易过拟合；无可重复净收益即 STOP，不搜层数与权重。",
            OLIVE_TITLE,
        ),
        (
            "P2 方向 B：免克隆层级 KV 压缩（备选路线）",
            "保留 VMC 高分收益，压低其 5.89 s 前向延时与 ~310 MiB 过程 KV 峰值（先拆阶段开销）。",
            "时间与内存分阶段节约 + 准确率不降；明确区分「等价优化」与「近似算法」。",
            "不与方向 A 并行混改；禁止复用主缓存做有状态代理 forward。",
            PURPLE_TITLE,
        ),
        (
            "P3 冻结 + 新独立确认\n（Cycle 2 结项）",
            "对 Cycle 2 唯一冻结配置做一次性盲测确认，正式判定是否全面超越三核心基线。",
            "严格排除 ≥ 176 个已用视频（116 + 60）及 Cycle 2 新增开发视频；按功效定样本量。",
            "若 Video-MME 剩余长视频不足，提前制定新拆分或跨基准 HERBench / OVO-Bench；盲测后不调参。",
            TEXT_PRIMARY,
        ),
    ]
    for r_idx, (c0, c1, c2, c3, c0_col) in enumerate(plan_rows, 1):
        bg = WHITE if r_idx % 2 == 1 else SLATE_FILL
        for c_idx, txt in enumerate((c0, c1, c2, c3)):
            cell = tbl.cell(r_idx, c_idx)
            style_table_cell(
                cell,
                txt,
                10.5,
                bold=(c_idx == 0),
                color=(c0_col if c_idx == 0 else TEXT_PRIMARY),
                fill=bg,
                align=PP_ALIGN.LEFT,
            )
            set_cell_borders(cell, "D1D5DB")

    # Bottom Ochre Advisor Callout
    add_card(slide, 0.45, 5.66, 12.43, 1.24, OCHRE_BORDER, OCHRE_FILL, line_pt=1.4, radius=3000)
    add_rich_text(
        slide, 0.65, 5.74, 12.03, 1.08,
        [
            ("请导师指导的三个具体问题：", "", 12.0, OCHRE_TITLE, OCHRE_TITLE),
            ("", "① Cycle 2 优先路线：先做方向 A（浅层跨模态对齐问题评分），还是优先做方向 B（免代理克隆的轻量层级 KV 压缩）？", 11.2, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "② 新独立确认集方案：在排除 ≥ 176 个已用视频后，Video-MME 剩余可用长视频若不足功效要求，是否同步引入 HERBench / OVO-Bench 作为第二确认基准？", 11.2, TEXT_PRIMARY, TEXT_PRIMARY),
            ("", "③ 汇报口径与投稿定位：当前 Cycle 1 严谨负结果 + 机制止损的叙事框架，以及向 CVPR / ACM MM / IEEE TMM 等目标投稿的定位是否符合预期？", 11.2, TEXT_PRIMARY, TEXT_PRIMARY),
        ],
        line_spacing=1.20, space_after_pt=2, valign=MSO_ANCHOR.MIDDLE,
    )
    add_footer(slide, "依据：研究方向.md「Run 35–39 审核后的 Cycle 2 准备顺序」&「Run 40 止损决策」（2026-12-09）", "10 / 10")


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    build_slide_01_cover(prs)
    build_slide_02_goals(prs)
    build_slide_03_method(prs)
    build_slide_04_protocol(prs)
    build_slide_05_acc_results(prs)
    build_slide_06_efficiency(prs)
    build_slide_07_mechanisms(prs)
    build_slide_08_analysis(prs)
    build_slide_09_conclusions(prs)
    build_slide_10_next_plan(prs)

    out_path = Path("视觉记忆压缩Cycle1汇报/视觉记忆压缩Cycle1汇报.pptx")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_path))
    print(f"Saved presentation to {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
