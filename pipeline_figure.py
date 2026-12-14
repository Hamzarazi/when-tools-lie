#!/usr/bin/env python3
"""Draws the experimental pipeline diagram used as Figure 1 of the report."""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "results/analysis"
os.makedirs(out, exist_ok=True)
TEXT, MUTED = "#191919", "#666666"
fig, ax = plt.subplots(figsize=(7.0, 2.45))
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.axis("off")


def box(x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=8.2, weight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 6.4, sub, ha="center", va="top", fontsize=6.6, color=MUTED, linespacing=1.3)


def arrow(x1, y1, x2, y2, label=None, ly=0.0, color="#444444", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=9, lw=0.9, color=color))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ly, label, ha="center", va="bottom", fontsize=6.4, color=color)


box(0.5, 12, 16.5, 14, "GSM8K", "100 test problems,\nfixed random\nsample", "#f4f4f4", "#9c9c9c")
box(21.5, 9, 19.5, 20, "LLM agent", "Llama 3.1 8B or 3.3 70B\ntemperature 0\nstrategy specific\nsystem prompt", "#e9f2fc", "#257de0")
box(52, 9, 20, 20, "Tool layer", "naive: pass through\nretry: repeat on error\ncrosscheck: query both,\nreport agreement\nor conflict", "#fdeee6", "#f47230")
box(78, 20.5, 21.5, 13, "Calculator A", "primary, schedule A", "#fdecec", "#ec4647")
box(78, 3, 21.5, 13, "Calculator B", "backup, schedule B\n(crosscheck only)", "#fdecec", "#ec4647")

arrow(17.3, 19, 21.2, 19)
arrow(41.4, 23, 51.6, 23, "CALC:\nexpr", 0.4)
arrow(51.6, 15, 41.4, 15, "RESULT:\nvalue", -6.0)
arrow(72.4, 23, 77.7, 27)
arrow(72.4, 15, 77.7, 9.5)
ax.text(88.75, 18.25, "fault injector: type, rate, seed", ha="center", va="center", fontsize=6.4,
        color="#ec4647", style="italic")
ax.text(31.25, 5.2, "ANSWER: n  →  scored against gold;\nevery call and token logged",
        ha="center", va="center", fontsize=6.4, color=MUTED)
fig.savefig(os.path.join(out, "fig_pipeline.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out, "fig_pipeline.png"), bbox_inches="tight", dpi=200)
