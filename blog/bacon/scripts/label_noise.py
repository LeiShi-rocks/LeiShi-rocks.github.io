"""Noisy human labels: RMSE vs budget, with CI coverage annotated."""

import numpy as np

from paper_results import LABEL_NOISE, NOISE_ETAS
from style import HUMAN, save, setup

setup()
import matplotlib.pyplot as plt

shades = ["#9CA3AF", "#4B5563", "#111827"]
fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
x = np.array(NOISE_ETAS) * 100
for ax, key in zip(axes, ["PERSUADE", "WebDesign", "MQM"]):
    block = LABEL_NOISE[key]
    for (name, cells), c in zip(block["rows"].items(), shades):
        rmse = [cell[1] for cell in cells]
        cov = [cell[2] for cell in cells]
        ax.plot(x, rmse, "-o", color=c, lw=2, ms=5, label=name)
    ax.set_title(block["title"], loc="left", fontsize=10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    ax.set_xlabel("labeling budget η")
    ax.set_ylim(0, None)
    ax.legend(loc="upper right", fontsize=8.5)
    covs = [cell[2] for cells in block["rows"].values() for cell in cells]
    biases = [abs(cell[0]) for cells in block["rows"].values() for cell in cells]
    ax.text(0.03, 0.04, f"95%-CI coverage: {min(covs):.2f}–{max(covs):.2f}\nmax |bias|: {max(biases):.3f}",
            transform=ax.transAxes, fontsize=8.5, color=HUMAN, va="bottom")
axes[0].set_ylabel("RMSE of the mean estimate\n(lower is better)")
fig.tight_layout()
save(fig, "label_noise.png")
