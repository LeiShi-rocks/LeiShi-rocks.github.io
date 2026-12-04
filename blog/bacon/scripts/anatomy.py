"""ILLUSTRATION with synthetic data: anatomy of the AEE mean estimator.

Left: the outcome model predicts every item; their average is the "plug-in"
term, which inherits the model's bias. Right: on the labeled items only, the
cross-fitted residuals (human - prediction) are averaged; this correction term
cancels the bias in expectation.
"""

import numpy as np

from style import BACON, HUMAN, INK, RAW, save, setup

rng = np.random.default_rng(3)
N, n = 80, 16

y = np.clip(3.2 + rng.normal(scale=0.95, size=N), 1, 6)
# A deliberately miscalibrated model: right ordering, wrong level and slope.
f = 3.55 + 0.6 * (y - 3.2) + rng.normal(scale=0.35, size=N)

order = np.argsort(f)
y, f = y[order], f[order]
labeled = np.zeros(N, bool)
labeled[rng.choice(N, n, replace=False)] = True

plug_in = f.mean()
correction = (y[labeled] - f[labeled]).mean()
estimate = plug_in + correction
truth = y.mean()
print(f"plug-in={plug_in:.3f} correction={correction:+.3f} estimate={estimate:.3f} truth={truth:.3f}")

setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
x = np.arange(N)

ax = axes[0]
ax.scatter(x, f, s=14, color=BACON, zorder=3, label="model prediction $\\hat f(X_i)$, all items")
ax.axhline(plug_in, color=BACON, lw=2, ls="--")
ax.axhline(truth, color=INK, lw=1.2)
ax.text(1, plug_in + 0.08, f"mean prediction = {plug_in:.2f}", color=BACON, va="bottom", fontsize=9.5)
ax.text(N - 1, truth - 0.1, f"true mean = {truth:.2f}", color=INK, va="top", ha="right", fontsize=9.5)
ax.set_title("① Predict every item (cheap, biased)", loc="left")
ax.set_xlabel("items, sorted by prediction")
ax.set_ylabel("score")
ax.set_xticks([])
ax.legend(loc="upper left", fontsize=9)

ax = axes[1]
ax.scatter(x[~labeled], f[~labeled], s=10, color="#D1D5DB", zorder=2)
ax.scatter(x[labeled], f[labeled], s=18, color=BACON, zorder=3, label="prediction")
ax.scatter(x[labeled], y[labeled], s=26, color=HUMAN, marker="D", zorder=4, label="human label")
for xi, fi, yi in zip(x[labeled], f[labeled], y[labeled]):
    ax.plot([xi, xi], [fi, yi], color=HUMAN, lw=1.3, zorder=1)
ax.set_title(f"② Measure the error on {n} human-labeled items", loc="left")
ax.set_xlabel("items, sorted by prediction")
ax.set_xticks([])
ax.legend(loc="upper left", fontsize=9)
ax.text(
    0.98,
    0.04,
    f"mean residual = {correction:+.2f}\n"
    f"estimate = {plug_in:.2f} {correction:+.2f} = {estimate:.2f}\n"
    f"(true mean = {truth:.2f})",
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=10,
    color=INK,
    bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#D1D5DB"),
)
fig.tight_layout()
save(fig, "anatomy.png")
