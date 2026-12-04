"""Hero figure -- ILLUSTRATION with synthetic data.

A toy pool of N items with a human score y. Three AI "judges" see the item's
quality but each adds its own offset plus an item-dependent bias that depends on
an observable item attribute z (think: essay length, picked up by embeddings).

We compare three ways to estimate the pool mean of y:
  * Raw judge average     -- no humans; deterministic for a fixed pool.
  * Human-only            -- sample mean of n uniformly sampled human labels.
  * BACON (AEE)           -- cross-fitted ridge on (judge scores, z) using the
                             same n labels, then mean(prediction) + mean(residual).
"""

import numpy as np

from style import BACON, HUMAN, INK, RAW, save, setup

rng = np.random.default_rng(7)

N, n, TRIALS, K = 4000, 200, 3000, 5

q = rng.normal(size=N)
z = rng.normal(size=N)
y = 3.3 + 0.9 * q + 0.25 * z + rng.normal(scale=0.45, size=N)

offsets, slopes, zbias = [0.55, 0.15, -0.10], [0.5, 0.8, 0.6], [0.35, -0.25, 0.45]
judges = np.column_stack(
    [3.3 + o + s * q + b * z + rng.normal(scale=0.5, size=N) for o, s, b in zip(offsets, slopes, zbias)]
)
judges = np.clip(np.round(judges), 1, 6)
X = np.column_stack([np.ones(N), judges, z])

true_mean = y.mean()
raw_mean = judges.mean()


def ridge(Xtr, ytr, lam=1.0):
    p = Xtr.shape[1]
    pen = lam * np.eye(p)
    pen[0, 0] = 0.0
    return np.linalg.solve(Xtr.T @ Xtr + pen, Xtr.T @ ytr)


def aee(idx):
    beta = ridge(X[idx], y[idx])
    f_all = X @ beta
    folds = np.array_split(rng.permutation(idx), K)
    resid = []
    for k in range(K):
        tr = np.concatenate([folds[j] for j in range(K) if j != k])
        b = ridge(X[tr], y[tr])
        resid.append(y[folds[k]] - X[folds[k]] @ b)
    return f_all.mean() + np.concatenate(resid).mean()


human, bacon = np.empty(TRIALS), np.empty(TRIALS)
for t in range(TRIALS):
    idx = rng.choice(N, size=n, replace=False)
    human[t] = y[idx].mean()
    bacon[t] = aee(idx)

print(f"true={true_mean:.3f} raw={raw_mean:.3f}")
print(f"human: bias={human.mean()-true_mean:+.4f} sd={human.std():.4f}")
print(f"bacon: bias={bacon.mean()-true_mean:+.4f} sd={bacon.std():.4f}")

setup()
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8.2, 3.6))
bins = np.linspace(true_mean - 0.28, raw_mean + 0.08, 70)
ax.set_xlim(true_mean - 0.55, raw_mean + 0.08)
ax.hist(human, bins=bins, color=HUMAN, alpha=0.55, label=f"Human labels only (n = {n})")
ax.hist(bacon, bins=bins, color=BACON, alpha=0.75, label=f"BACON: same {n} labels + judges")
ax.axvline(true_mean, color=INK, lw=1.6)
ax.axvline(raw_mean, color=RAW, lw=3)
ymax = ax.get_ylim()[1]
ax.text(true_mean, ymax * 1.02, "true mean", ha="center", va="bottom", color=INK, fontsize=10)
ax.text(raw_mean, ymax * 1.02, "raw judge average\n(no humans)", ha="center", va="bottom", color=RAW, fontsize=10)
ax.set_xlabel("Estimated pool-average human score (one value per simulated labeling round)")
ax.set_yticks([])
ax.grid(False)
ax.spines["left"].set_visible(False)
ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 0.95), fontsize=9.5)
save(fig, "hero.png")
