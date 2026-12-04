"""What the outcome model should see (held-out R^2 by feature family)."""

import numpy as np

from paper_results import DATASETS, FEATURE_FAMILIES, FEATURE_R2, RAW_AVG_R2
from style import BACON, EMB, JUDGE, RAW, save, setup

setup()
import matplotlib.pyplot as plt

colors = [EMB, JUDGE, JUDGE, BACON, BACON]
alphas = [1.0, 0.55, 1.0, 0.55, 1.0]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
y = np.arange(len(FEATURE_FAMILIES))[::-1]
for ax, ds in zip(axes, DATASETS):
    vals = FEATURE_R2[ds]
    for yi, v, c, a in zip(y, vals, colors, alphas):
        ax.barh(yi, v, color=c, alpha=a, height=0.68)
        ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=9)
    raw = RAW_AVG_R2[ds]
    if raw is not None and raw > 0:
        ax.axvline(raw, color=RAW, ls="--", lw=1.6)
        ax.text(raw + 0.015, y[-1] - 0.9, f"raw judge average\n(uncalibrated): {raw:.2f}", color=RAW, fontsize=8.5, ha="left", va="center")
    else:
        note = "raw judge average\n(uncalibrated): R² < 0" if raw is None else f"raw judge average\n(uncalibrated): R² = {raw:.1f}"
        ax.text(0.98, 0.02, note, transform=ax.transAxes, color=RAW, fontsize=8.5, ha="right", va="bottom")
    ax.set_title(ds, loc="left")
    ax.set_xlim(0, 0.82)
    ax.set_xlabel("held-out R²  (higher is better)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(y)
axes[0].set_yticklabels(FEATURE_FAMILIES, fontsize=9.5)
axes[0].set_ylim(y[-1] - 1.6, y[0] + 0.6)
fig.tight_layout()
save(fig, "features.png")
