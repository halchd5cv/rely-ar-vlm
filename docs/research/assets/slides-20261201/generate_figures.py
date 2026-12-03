"""Generate CVPR-style publication visuals, photo panels, and charts for the 2026-12-01 advisor deck."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

OUT_DIR = Path(__file__).resolve().parent
CROPS = OUT_DIR / "crops"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
})

NAVY = "#16243E"
BLUE = "#2563EB"
BLUE_BG = "#EFF6FF"
TEAL = "#0D9488"
TEAL_BG = "#F0FDFA"
GREEN = "#16A34A"
GREEN_BG = "#F0FDF4"
GOLD = "#D97706"
GOLD_BG = "#FFFBEB"
CORAL = "#E11D48"
CORAL_BG = "#FFF1F2"
VIOLET = "#7C3AED"
SLATE = "#64748B"
LIGHT_GRID = "#E2E8F0"


def _rounded_thumb(img_path: Path, border_color: str, border_px: int = 5, radius: int = 16, size: int = 200) -> np.ndarray:
    im = Image.open(img_path).convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
    mask = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(mask)
    d.rounded_rectangle((0, 0, size - 1, size - 1), radius=radius, fill=255)
    clipped = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    clipped.paste(im, (0, 0), mask)

    out_s = size + 2 * border_px
    canvas = Image.new("RGBA", (out_s, out_s), (255, 255, 255, 0))
    cd = ImageDraw.Draw(canvas)
    cd.rounded_rectangle((0, 0, out_s - 1, out_s - 1), radius=radius + border_px,
                         fill=(255, 255, 255, 255), outline=border_color, width=border_px)
    canvas.paste(clipped, (border_px, border_px), clipped)
    return np.asarray(canvas)


def _add_thumb(ax, img_arr: np.ndarray, x: float, y: float, zoom: float = 0.28):
    oi = OffsetImage(img_arr, zoom=zoom)
    ab = AnnotationBbox(oi, (x, y), frameon=False, zorder=5)
    ax.add_artist(ab)


def _box(ax, x, y, w, h, fc, ec, ls="--", lw=1.6, pad=0.0, r=0.03, zorder=1):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.7, color=LIGHT_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def make_cover_teaser():
    """Slide 1 Right: CVPR-style visual problem teaser with real photos."""
    fig, ax = plt.subplots(figsize=(5.6, 5.65))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 1. Clean Source Box (Gold dashed)
    _box(ax, 0.03, 0.705, 0.94, 0.265, GOLD_BG, GOLD, ls="--", lw=1.8, r=0.03)
    _box(ax, 0.055, 0.915, 0.44, 0.065, GOLD, GOLD, ls="-", lw=0, r=0.015, zorder=3)
    ax.text(0.275, 0.947, "1  源域白底商品 (Clean)", color="#FFFFFF", fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(0.53, 0.947, "1,633 张单品图", color=GOLD, fontsize=8.8, fontweight="bold", ha="left", va="center")

    for idx, (fname, lbl) in enumerate([("clean_top.png", "上衣"), ("clean_glasses.png", "眼镜"), ("clean_ring.png", "戒指")]):
        cx = 0.20 + idx * 0.30
        _add_thumb(ax, _rounded_thumb(CROPS / fname, GOLD, border_px=4, size=175), cx, 0.815, zoom=0.24)
        ax.text(cx, 0.722, lbl, fontsize=8.3, fontweight="bold", color=NAVY, ha="center", va="center")

    # Funnel / domain shift arrow
    ax.annotate("", xy=(0.50, 0.630), xytext=(0.50, 0.700),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color=BLUE, lw=2.4), zorder=6)
    ax.text(0.53, 0.666, "跨域迁移（零目标域调参）", fontsize=8.5, fontweight="bold", color=BLUE, ha="left", va="center")

    # 2. Target Context Box (Blue dashed)
    _box(ax, 0.03, 0.31, 0.94, 0.31, BLUE_BG, BLUE, ls="--", lw=1.8, r=0.03)
    _box(ax, 0.055, 0.565, 0.48, 0.065, BLUE, BLUE, ls="-", lw=0, r=0.015, zorder=3)
    ax.text(0.295, 0.597, "2  真实穿戴上下文 (Context)", color="#FFFFFF", fontsize=9.8, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(0.56, 0.597, "n=191 多目标共现", color=BLUE, fontsize=8.6, fontweight="bold", ha="left", va="center")

    _add_thumb(ax, _rounded_thumb(CROPS / "ctx_multi_wear.png", CORAL, border_px=5, size=210), 0.20, 0.44, zoom=0.255)
    _add_thumb(ax, _rounded_thumb(CROPS / "ctx_street.png", BLUE, border_px=5, size=210), 0.46, 0.44, zoom=0.255)

    # Conflict callout inside Context Box
    _box(ax, 0.61, 0.335, 0.335, 0.21, "#FFFFFF", TEAL, ls="-", lw=1.3, r=0.02, zorder=4)
    ax.text(0.777, 0.505, "核心可靠性矛盾", fontsize=9.0, fontweight="bold", color=NAVY, ha="center", va="center", zorder=5)
    ax.text(0.777, 0.455, "全局：误拒 71.7%", fontsize=8.4, fontweight="bold", color=SLATE, ha="center", va="center", zorder=5)
    ax.text(0.777, 0.405, "局部：误拒 42.4% ↓", fontsize=8.4, fontweight="bold", color=TEAL, ha="center", va="center", zorder=5)
    ax.text(0.777, 0.360, "但混淆 8.9%→22.0% ↑", fontsize=8.2, fontweight="bold", color=CORAL, ha="center", va="center", zorder=5)

    # 3. Bottom Two Mini-Boxes: Near-OOD (Coral) & Small Target Boundary (Violet)
    _box(ax, 0.03, 0.02, 0.455, 0.255, CORAL_BG, CORAL, ls="--", lw=1.6, r=0.025)
    _box(ax, 0.05, 0.22, 0.34, 0.055, CORAL, CORAL, ls="-", lw=0, r=0.015, zorder=3)
    ax.text(0.22, 0.247, "3  开放集近域未知", color="#FFFFFF", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)
    _add_thumb(ax, _rounded_thumb(CROPS / "ood_bag.png", CORAL, border_px=4, size=160), 0.145, 0.125, zoom=0.23)
    _add_thumb(ax, _rounded_thumb(CROPS / "ood_wrist.png", CORAL, border_px=4, size=160), 0.315, 0.125, zoom=0.23)
    ax.text(0.255, 0.04, "未列名类误收 8/56 (14.3%)", fontsize=8.0, fontweight="bold", color=CORAL, ha="center", va="center")

    _box(ax, 0.515, 0.02, 0.455, 0.255, "#F5F3FF", VIOLET, ls="--", lw=1.6, r=0.025)
    _box(ax, 0.535, 0.22, 0.34, 0.055, VIOLET, VIOLET, ls="-", lw=0, r=0.015, zorder=3)
    ax.text(0.705, 0.247, "4  小目标适用边界", color="#FFFFFF", fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=4)
    _add_thumb(ax, _rounded_thumb(CROPS / "ear_clear.png", TEAL, border_px=4, size=160), 0.635, 0.125, zoom=0.23)
    _add_thumb(ax, _rounded_thumb(CROPS / "ear_small_roi.png", VIOLET, border_px=4, size=160), 0.815, 0.125, zoom=0.23)
    ax.text(0.742, 0.04, "清晰裁剪 80% vs 小目标 30%", fontsize=8.0, fontweight="bold", color=VIOLET, ha="center", va="center")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig_cover_teaser.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_three_views():
    """Slide 2: Crisp 3-view visual input strip (Full / Foreground / Bg-erased schematic)."""
    base = Image.open(CROPS / "clean_top.png").convert("RGB").resize((180, 180), Image.Resampling.LANCZOS)
    arr = np.asarray(base).astype(np.float32)

    # Create subtle checkerboard pattern to denote masked/erased pixels clearly
    yy, xx = np.mgrid[0:180, 0:180]
    checker = (((xx // 12) + (yy // 12)) % 2 == 0)[..., None]
    chk_light = np.where(checker, 245.0, 226.0)
    chk_fg_erased = np.where(checker, 215.0, 192.0)

    fg_mask = np.any(arr < 235, axis=2)
    fg_img = np.where(fg_mask[..., None], arr, chk_light)
    bg_img = np.where(fg_mask[..., None], chk_fg_erased, arr * 0.92 + 16.0)

    fig, ax = plt.subplots(figsize=(3.55, 1.48))
    fig.patch.set_facecolor(GOLD_BG)
    ax.set_facecolor(GOLD_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    panels = [
        (base, "整图 Full", BLUE),
        (Image.fromarray(fg_img.astype(np.uint8)), "前景 Fg", TEAL),
        (Image.fromarray(bg_img.astype(np.uint8)), "擦除前景 Bg", GOLD),
    ]
    for idx, (pil_im, lbl, col) in enumerate(panels):
        cx = 0.175 + idx * 0.325
        size = 150
        bpx = 4
        canvas = Image.new("RGBA", (size + 2 * bpx, size + 2 * bpx), (255, 255, 255, 255))
        d = ImageDraw.Draw(canvas)
        d.rectangle((0, 0, size + 2 * bpx - 1, size + 2 * bpx - 1), outline=col, width=bpx)
        canvas.paste(pil_im.resize((size, size), Image.Resampling.LANCZOS), (bpx, bpx))
        _add_thumb(ax, np.asarray(canvas), cx, 0.56, zoom=0.33)
        ax.text(cx, 0.08, lbl, fontsize=8.0, fontweight="bold", color=NAVY, ha="center", va="center")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(OUT_DIR / "fig_three_views.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_patch_mechanism():
    """Slide 4 Left: ClearCLIP 7x7 spatial patch grid schematic on real multi-item photo."""
    fig, ax = plt.subplots(figsize=(4.25, 3.65))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _box(ax, 0.02, 0.02, 0.96, 0.96, BLUE_BG, BLUE, ls="--", lw=1.7, r=0.03)
    _box(ax, 0.05, 0.90, 0.64, 0.075, BLUE, BLUE, ls="-", lw=0, r=0.015, zorder=3)
    ax.text(0.37, 0.937, "ClearCLIP 7×7 局部特征网格（示意）", color="#FFFFFF", fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=4)

    im = Image.open(CROPS / "ctx_multi_wear.png").convert("RGB").resize((280, 280), Image.Resampling.LANCZOS)
    arr = np.asarray(im)
    img_ax = ax.inset_axes([0.07, 0.19, 0.57, 0.66])
    img_ax.imshow(arr)
    img_ax.set_xticks([])
    img_ax.set_yticks([])
    for sp in img_ax.spines.values():
        sp.set_edgecolor(NAVY)
        sp.set_linewidth(1.5)

    step = 280 / 7.0
    for k in range(1, 7):
        img_ax.axvline(k * step, color="#FFFFFF", lw=0.7, alpha=0.55)
        img_ax.axhline(k * step, color="#FFFFFF", lw=0.7, alpha=0.55)

    highlights = [
        (1, 2, BLUE), (1, 3, BLUE), (1, 4, BLUE),
        (2, 2, TEAL), (2, 4, TEAL),
        (5, 1, CORAL), (5, 2, CORAL), (5, 4, CORAL),
    ]
    for r, c, col in highlights:
        rect = mpatches.Rectangle((c * step + 1.5, r * step + 1.5), step - 3, step - 3,
                                  fill=False, edgecolor=col, linewidth=2.3, zorder=5)
        img_ax.add_patch(rect)

    cards = [
        (0.675, 0.69, BLUE,  "眼镜 Patch", "高激活聚焦眼周"),
        (0.675, 0.48, TEAL,  "耳环 Patch", "局部 Top-8 召回"),
        (0.675, 0.27, CORAL, "上衣 Patch", "共现项引发混淆"),
    ]
    for cx, cy, col, t1, t2 in cards:
        _box(ax, cx, cy, 0.275, 0.16, "#FFFFFF", col, ls="-", lw=1.4, r=0.02, zorder=4)
        ax.text(cx + 0.137, cy + 0.105, t1, fontsize=8.3, fontweight="bold", color=col, ha="center", va="center", zorder=5)
        ax.text(cx + 0.137, cy + 0.045, t2, fontsize=7.3, color=NAVY, ha="center", va="center", zorder=5)

    ax.text(0.50, 0.105, "每类取 Top-8 patch Softmax 聚合\n保留局部信号，但无掩码会拾取共现物",
            fontsize=7.6, fontweight="bold", color=NAVY, ha="center", va="center", linespacing=1.35)

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT_DIR / "fig_patch_mechanism.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_ablation_fig():
    """Slide 3: Compact horizontal delta chart for B/32 v1 OOF ablation."""
    fig, ax = plt.subplots(figsize=(5.3, 2.05))
    fig.patch.set_facecolor(GREEN_BG)
    ax.set_facecolor("#FFFFFF")

    labels = ["去 OOD 项", "去源域先验", "Full (基线)", "去一致性 / 背景"]
    vals = [0.5442, 0.6015, 0.6061, 0.6066]
    deltas = [v - 0.6061 for v in vals]
    colors = [CORAL, GOLD, BLUE, TEAL]

    y = np.arange(len(labels))
    bars = ax.barh(y, vals, height=0.56, color=colors, edgecolor="none", alpha=0.92, zorder=3)
    ax.axvline(0.6061, color=NAVY, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)

    for bar, v, d in zip(bars, vals, deltas):
        delta_str = "基准" if abs(d) < 1e-6 else f"{d:+.4f}"
        txt_color = CORAL if d < -0.01 else (TEAL if d > 0 else NAVY)
        ax.text(v + 0.0025, bar.get_y() + bar.get_height() / 2,
                f"{v:.4f} ({delta_str})", va="center", ha="left",
                fontsize=8.8, fontweight="bold", color=txt_color)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0, fontweight="bold")
    ax.set_xlim(0.50, 0.672)
    ax.set_xlabel("Macro-F1 (v1 · OOF, 481 张)", fontsize=8.5, color=SLATE, labelpad=3)
    style_ax(ax)
    ax.grid(axis="y", visible=False)
    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "fig_ablation_v1.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_risk_coverage_fig():
    """Slide 5 Right: CVPR-style Selective Risk vs. Coverage frontier plot."""
    fig, ax = plt.subplots(figsize=(5.55, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    methods = [
        ("native",             28.27, 31.48, 0.2810, SLATE,  "o", (-34, 12)),
        ("global Adapter",     28.27, 29.63, 0.2926, BLUE,   "s", (-28, -28)),
        ("global + raw patch", 43.46, 32.53, 0.3738, VIOLET, "D", (10, -4)),
        ("joint*",             40.31, 25.97, 0.3835, TEAL,   "*", (12, -10)),
        ("patch-local",        57.59, 38.18, 0.4255, CORAL,  "^", (-62, -28)),
    ]

    ax.axhspan(22, 27.5, xmin=0.42, xmax=1.0, color="#ECFDF5", alpha=0.80, zorder=1)
    ax.text(60.5, 22.8, "理想方向：高接收率 + 低错误率 ↘",
            ha="right", va="bottom", fontsize=8.8, fontweight="bold", color="#047857", zorder=2)

    ax.annotate(
        "", xy=(56.7, 38.0), xytext=(29.4, 31.8),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.7, ls="--",
                        connectionstyle="arc3,rad=-0.16"),
        zorder=2,
    )
    ax.text(42.5, 38.4, "+29.3% 接收率，+6.7% 错误率", fontsize=8.3,
            color=CORAL, fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc=CORAL_BG, ec="#FECDD3", lw=0.9))

    ax.annotate(
        "", xy=(39.2, 26.2), xytext=(29.4, 30.8),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.9,
                        connectionstyle="arc3,rad=0.16"),
        zorder=2,
    )
    ax.text(34.5, 25.3, "风险最低\n25.97%", fontsize=8.2,
            color="#0F766E", fontweight="bold", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc=TEAL_BG, ec="#99F6E4", lw=0.9))

    for name, cov, risk, f1, color, marker, offset in methods:
        size = 250 if marker == "*" else 120
        ax.scatter(cov, risk, s=size, color=color, marker=marker,
                   edgecolors="#FFFFFF", linewidths=1.3, zorder=5)
        ax.annotate(
            f"{name}\n(F1={f1:.3f})",
            xy=(cov, risk), xytext=offset, textcoords="offset points",
            fontsize=8.6, fontweight="bold" if name in ("joint*", "patch-local") else "normal",
            color=color if name in ("joint*", "patch-local") else NAVY,
            zorder=6,
        )

    ax.set_xlim(23, 62)
    ax.set_ylim(22, 41.5)
    ax.set_xlabel("接收率 Coverage = (C+W)/191 (%)", fontsize=9.6, fontweight="bold", color=NAVY, labelpad=6)
    ax.set_ylabel("接收后错误率 Selective Risk = W/(C+W) (%)", fontsize=9.6, fontweight="bold", color=NAVY, labelpad=6)
    ax.set_title("五配置工作点分布：接收率 vs. 选择性风险", fontsize=10.6, fontweight="bold", color=NAVY, pad=10)
    style_ax(ax)
    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig_risk_coverage.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_ood_far_fig():
    """Slide 6 Left: OOD FAR breakdown + 95% one-sided UCB vs 6% target."""
    fig, ax = plt.subplots(figsize=(5.3, 2.35))
    fig.patch.set_facecolor(CORAL_BG)
    ax.set_facecolor("#FFFFFF")

    cats = ["已列名近域\n帽 / 包 (2/64)", "v2 总体未知\n全部 (7/134)", "未列名近域\n手套 / 袜子 (8/56)"]
    rates = [3.13, 5.22, 14.29]
    colors = [TEAL, BLUE, CORAL]

    x = np.arange(len(cats))
    bars = ax.bar(x, rates, width=0.50, color=colors, alpha=0.92, zorder=3)

    ax.errorbar([1], [5.22], yerr=[[0.0], [9.59 - 5.22]], fmt="none",
                ecolor=NAVY, elinewidth=1.8, capsize=6, capthick=1.8, zorder=4)
    ax.text(1.0, 9.95, "95% 上界 9.59%", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=NAVY)

    ax.axhline(6.0, color=GOLD, linestyle="--", linewidth=1.4, zorder=2)
    ax.text(-0.42, 6.4, "目标阈值 6%", ha="left", va="bottom",
            fontsize=8.2, fontweight="bold", color=GOLD)

    for i, (b, r) in enumerate(zip(bars, rates)):
        y_pos = r + 0.45 if i != 1 else r / 2
        c = "#FFFFFF" if i == 1 else colors[i]
        va = "center" if i == 1 else "bottom"
        ax.text(b.get_x() + b.get_width() / 2, y_pos, f"{r:.2f}%",
                ha="center", va=va, fontsize=8.8, fontweight="bold", color=c, zorder=5)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.4, fontweight="bold")
    ax.set_ylim(0, 17.5)
    ax.set_ylabel("误接收率 FAR (%)", fontsize=8.8, fontweight="bold", color=NAVY)
    style_ax(ax)
    ax.grid(axis="x", visible=False)
    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_DIR / "fig_ood_far.png", facecolor=fig.get_facecolor())
    plt.close(fig)


def make_earring_crop_fig():
    """Slide 6 Right: Earring Clear (n=15) vs Small (n=10) Original vs Manual Crop."""
    fig, ax = plt.subplots(figsize=(5.3, 2.05))
    fig.patch.set_facecolor(GOLD_BG)
    ax.set_facecolor("#FFFFFF")

    groups = ["清晰组 (n=15)\nnative", "清晰组 (n=15)\npatch-local",
              "小目标组 (n=10)\nnative", "小目标组 (n=10)\npatch-local"]
    orig = [20.0, 13.3, 0.0, 0.0]
    crop = [66.7, 80.0, 30.0, 30.0]

    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, orig, width=w, color="#94A3B8", zorder=3)
    b2 = ax.bar(x + w / 2, crop, width=w, color=[TEAL, TEAL, CORAL, CORAL], alpha=0.92, zorder=3)

    ax.axvline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.2, zorder=2)

    for b, v in zip(b1, orig):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%",
                ha="center", va="bottom", fontsize=8.0, color=SLATE, fontweight="bold")
    for idx, (b, v) in enumerate(zip(b2, crop)):
        c = TEAL if idx < 2 else CORAL
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%",
                ha="center", va="bottom", fontsize=8.4, color=c, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=7.9, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("正确率 (%)", fontsize=8.6, fontweight="bold", color=NAVY)
    handles = [
        mpatches.Patch(color="#94A3B8", label="原图"),
        mpatches.Patch(color=TEAL, label="裁剪·清晰组"),
        mpatches.Patch(color=CORAL, label="裁剪·小目标"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.8, loc="upper right", ncol=3)
    style_ax(ax)
    ax.grid(axis="x", visible=False)
    plt.tight_layout(pad=0.45)
    fig.savefig(OUT_DIR / "fig_earring_crop.png", facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    make_cover_teaser()
    make_three_views()
    make_patch_mechanism()
    make_ablation_fig()
    make_risk_coverage_fig()
    make_ood_far_fig()
    make_earring_crop_fig()
    print("Generated all 7 CVPR visual assets in", OUT_DIR)
