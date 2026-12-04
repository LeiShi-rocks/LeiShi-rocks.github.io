"""One strong judge vs a panel of cheaper judges at equal (or lower) cost.

Plotted quantity: RMSE(panel) / RMSE(GPT-4.1) for the AEE mean estimate, with
the same human labels in both arms. Below 1 means the panel wins.
"""

import numpy as np

from paper_results import COST_MATCHED, ETAS, WEBDESIGN_COST
from style import BACON, DATASET_COLORS, INK, save, setup

setup()
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.6, 3.9))
x = np.array(ETAS) * 100
offsets = {"PERSUADE": -0.9, "MQM": 0.0}
for ds, d in COST_MATCHED.items():
    ratio = np.array(d["panel"]) / np.array(d["single"])
    ax.plot(x + offsets[ds], ratio, "-o", color=DATASET_COLORS[ds], lw=2, ms=6, label=d["label"])

web_wins = 0
for i, (outcome, (single, panel)) in enumerate(WEBDESIGN_COST.items()):
    ratio = np.array(panel) / np.array(single)
    web_wins += int((ratio < 1).sum())
    ax.scatter(x + 0.9, ratio, color=DATASET_COLORS["WebDesign"], s=22, alpha=0.75,
               label="WebDesign: GPT-4.1 (\\$3.17) vs three cheaper judges (\\$1.52), one dot per outcome" if i == 0 else None)
print(f"WebDesign panel wins: {web_wins}/24")

ax.axhline(1.0, color=INK, lw=1)
ax.text(31.5, 0.985, "panel better", va="top", fontsize=9, color=INK)
ax.text(31.5, 1.015, "single judge better", va="bottom", fontsize=9, color=INK)
ax.set_xticks(x)
ax.set_xticklabels([f"{int(v)}%" for v in x])
ax.set_xlim(2.5, 37)
ax.set_xlabel("human labeling budget η (fraction of items labeled)")
ax.set_ylabel("RMSE ratio: panel / GPT-4.1")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8.5)
fig.tight_layout()
save(fig, "cost_matched.png")
