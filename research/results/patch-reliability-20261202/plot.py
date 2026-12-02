"""Render the archived development operating points. Run alongside risk-coverage.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

folder = Path(__file__).resolve().parent
with (folder / "risk-coverage.csv").open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, layout="constrained")
for method, label, color, marker in (("raw_global", "Global", "#28548b", "o"),
                                     ("raw_local", "Global + local", "#ad5029", "^")):
    data = [r for r in rows if r["method"] == method]
    x = [int(r["accepted_context"]) / int(r["n_context"]) for r in data]
    for ax, y in zip(axes, ([float(r["risk"]) for r in data],
                            [int(r["false_accepts"]) / int(r["n_unknown"]) for r in data])):
        ax.plot(x, y, marker=marker, ms=3, lw=.8, color=color, alpha=.85, label=label)
        for i, r in enumerate(data):
            if int(r["accepted_context"]) in (21, 28, 41):
                ax.scatter(x[i], y[i], s=48, marker=marker, color=color, edgecolor="black", linewidth=.65, zorder=4)
for ax, title, ylabel in zip(axes, ("Known worn products (69 images)", "Unknown inputs (134 images)"),
                             ("Errors / accepted known images", "False accepts / all unknown images")):
    ax.set(title=title, ylabel=ylabel, xlabel="Fraction of known worn images accepted", xlim=(0, 1))
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", alpha=.2)
    ax.spines[["right", "top"]].set_visible(False)
axes[1].legend(frameon=False, loc="upper left")
fig.savefig(folder / "risk-coverage.png", dpi=170)
