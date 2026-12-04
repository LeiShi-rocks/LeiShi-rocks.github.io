"""Distribution shift: the transferred model's residual bias per held-out group."""

import numpy as np

from paper_results import SHIFT
from style import BACON, DATASET_COLORS, INK, save, setup

setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
labels = [f"{task}: {group}" for task, group, *_ in SHIFT]
y = np.arange(len(SHIFT))[::-1]
colors = [DATASET_COLORS[task] for task, *_ in SHIFT]

ax = axes[0]
rbar = [s[4] for s in SHIFT]
ax.barh(y, rbar, color=colors, height=0.62)
for yi, v in zip(y, rbar):
    ax.text(v + (0.03 if v >= 0 else -0.03), yi, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=9)
ax.set_xlim(-1.45, 0.75)
ax.set_xlabel("mean residual on held-out group (human − model)")
ax.set_title("Shift creates bias, not just noise", loc="left")
ax.grid(axis="y", visible=False)

ax = axes[1]
r2 = [s[2] for s in SHIFT]
rho = [s[3] for s in SHIFT]
for yi, a, b, c in zip(y, r2, rho, colors):
    ax.plot([a, b], [yi, yi], color="#D1D5DB", lw=2, zorder=1)
    ax.scatter(a, yi, color=c, marker="o", s=45, zorder=3)
    ax.scatter(b, yi, color=c, marker="D", s=40, facecolor="white", linewidth=1.8, zorder=3)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([])
ax.set_xlim(-1.0, 1.0)
ax.set_xlabel("● R² (levels)    ◇ Spearman ρ (ordering)")
ax.set_title("Ordering survives better than levels", loc="left")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "shift.png")
