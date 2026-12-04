"""What full coverage costs on PERSUADE grade 10 (log scale, USD ranges)."""

import numpy as np

from paper_results import COST_LEDGER
from style import BACON, EMB, HUMAN, save, setup

setup()
import matplotlib.pyplot as plt

colors = [EMB, BACON, HUMAN, HUMAN, HUMAN]
fig, ax = plt.subplots(figsize=(8.2, 2.9))
y = np.arange(len(COST_LEDGER))[::-1]
for yi, (name, lo, hi), c in zip(y, COST_LEDGER, colors):
    if lo == hi:
        ax.scatter([lo], [yi], color=c, s=90, zorder=3)
    else:
        ax.plot([lo, hi], [yi, yi], color=c, lw=9, solid_capstyle="round", alpha=0.9)
    label = f"\\${lo:,.2f}" if lo < 1 else (f"\\${lo:,.0f}" if lo == hi else f"\\${lo:,.0f}–\\${hi:,.0f}")
    ax.text(hi * 1.35, yi, label, va="center", fontsize=9.5)
ax.set_xscale("log")
ax.set_xlim(0.15, 1.2e5)
ax.set_yticks(y)
ax.set_yticklabels([c[0] for c in COST_LEDGER])
ax.set_xlabel("cost in USD (log scale; list prices and a crowd-labor estimate)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "cost.png")
