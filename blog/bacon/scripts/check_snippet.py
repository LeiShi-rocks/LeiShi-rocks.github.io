"""Runs the code snippet from Section 3 on synthetic data and reports CI coverage
(the article quotes the result: 94% at a nominal 95%). Requires scikit-learn."""

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold

def aee_mean(X, y_lab, lab_idx, k=5, seed=0):
    """Estimate the pool mean of the human score with a 95% CI.
    X: features for all N items (judge scores, uncertainty, embedding PCs).
    y_lab: human labels for the items in lab_idx (a uniform random sample)."""
    N, n = len(X), len(lab_idx)
    X_lab = X[lab_idx]
    # 1) Predict every item with a model fit on all labeled items.
    f_all = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X_lab, y_lab).predict(X)
    # 2) Honest residuals: each labeled item is predicted by a model that never saw it.
    resid = np.empty(n)
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X_lab):
        m = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(X_lab[tr], y_lab[tr])
        resid[te] = y_lab[te] - m.predict(X_lab[te])
    # 3) Plug-in mean + bias correction, with a CLT interval.
    theta = f_all.mean() + resid.mean()
    se = np.sqrt(f_all.var(ddof=1) / N + resid.var(ddof=1) / n)
    return theta, (theta - 1.96 * se, theta + 1.96 * se)

rng = np.random.default_rng(1)
cov = 0; T = 400
for t in range(T):
    N = 4000
    q = rng.normal(size=N); z = rng.normal(size=N)
    y = 3.3 + 0.9*q + 0.25*z + rng.normal(scale=0.45, size=N)
    J = np.column_stack([3.8 + 0.5*q + 0.35*z + rng.normal(scale=.5,size=N), 3.4+0.8*q-0.25*z+rng.normal(scale=.5,size=N)])
    X = np.column_stack([J, z])
    idx = rng.choice(N, 200, replace=False)
    th, (lo, hi) = aee_mean(X, y[idx], idx)
    # superpopulation mean is 3.3
    cov += lo <= 3.3 <= hi
print("coverage vs superpop mean:", cov / T)
