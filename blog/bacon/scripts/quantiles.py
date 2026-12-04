"""Beyond the mean: MSE change of residual-CDF AEE vs the sample quantile.

MQM Q25 is omitted: its MSEs are ~1e-5 or smaller (the source table rounds one to
0.000000), so a percentage change there is not meaningful.
"""

import numpy as np

from paper_results import QUANTILE_MQM, QUANTILE_WEB
from style import BACON, HUMAN, INK, save, setup

setup()
import matplotlib.pyplot as plt

rows = []
for outcome, cells in QUANTILE_WEB.items():
    for eta, (s, a) in zip(["10%", "20%"], cells):
        rows.append((f"WebDesign {outcome} median, η={eta}", 100 * (a - s) / s))
for q, cells in QUANTILE_MQM.items():
    if q == "Q25":
        continue
    for eta, (s, a) in zip(["10%", "20%"], cells):
        rows.append((f"MQM {q}, η={eta}", 100 * (a - s) / s))

fig, ax = plt.subplots(figsize=(7.6, 4.8))
y = np.arange(len(rows))[::-1]
vals = np.array([r[1] for r in rows])
ax.barh(y, vals, color=[BACON if v < 0 else HUMAN for v in vals], height=0.65)
for yi, v in zip(y, vals):
    ax.text(v + (-1.5 if v < 0 else 1.5), yi, f"{v:+.0f}%", va="center", ha="right" if v < 0 else "left", fontsize=8.5)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
ax.set_xlim(-60, 18)
ax.set_xlabel("MSE change vs. sample quantile of human labels\n(negative = BACON better)")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "quantiles.png")
