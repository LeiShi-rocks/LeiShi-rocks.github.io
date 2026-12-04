"""Item-level trust: held-out R^2 (median and worst draw) and Spearman vs budget."""

import numpy as np

from paper_results import DATASETS, ITEM_ETAS, ITEM_LEVEL
from style import BACON, INK, save, setup

setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
x = np.array(ITEM_ETAS) * 100
for ax, ds in zip(axes, DATASETS):
    d = ITEM_LEVEL[ds]
    ax.plot(x, d["rho"], "-D", color=INK, lw=2, ms=5, mfc="white", label="Spearman ρ (median draw)")
    ax.plot(x, d["r2_med"], "-o", color=BACON, lw=2, ms=5, label="R² (median draw)")
    worst = np.array(d["r2_worst"])
    shown = np.clip(worst, -0.25, None)
    ax.scatter(x, shown, color=BACON, marker="v", s=40, facecolor="white", linewidth=1.5, zorder=3,
               label="R² (worst of 20 draws)")
    for xi, w in zip(x, worst):
        if w < -0.25:
            ax.annotate(f"worst = {w:.2f}", xy=(xi, -0.25), xytext=(xi + 1.5, -0.12), fontsize=8.5, color=BACON,
                        arrowprops=dict(arrowstyle="->", color=BACON, lw=1))
    ax.axhline(0, color="#9CA3AF", lw=1)
    ax.set_title(ds, loc="left")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    ax.set_xlabel("calibration budget η")
    ax.set_ylim(-0.3, 0.9)
axes[0].set_ylabel("held-out score on a locked\n20% human-labeled test set")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05), fontsize=9.5)
fig.tight_layout(rect=(0, 0.06, 1, 1))
save(fig, "item_level.png")
