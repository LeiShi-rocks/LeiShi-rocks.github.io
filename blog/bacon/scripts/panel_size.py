"""How many judges? R^2 vs panel size, against the embeddings-only floor."""

from paper_results import DATASETS, EMB_ONLY_R2, PANEL
from style import BACON, EMB, save, setup

setup()
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, ds in zip(axes, DATASETS):
    k, r2 = PANEL[ds]["k"], PANEL[ds]["r2"]
    floor = EMB_ONLY_R2[ds]
    ax.plot(k, r2, "-o", color=BACON, lw=2, ms=5, label="embeddings + k judges")
    ax.axhline(floor, color=EMB, ls="--", lw=1.6, label="embeddings only (0 judges)")
    ax.fill_between(k, floor, r2, color=BACON, alpha=0.10)
    ax.text(k[-1], floor + 0.25 * (r2[-1] - floor), f"judges add +{r2[-1] - floor:.3f}",
            ha="right", va="center", fontsize=9, color=BACON)
    ax.set_title(ds, loc="left")
    ax.set_xlabel("number of judges in the panel")
    ax.set_xticks(k)
    lo = floor - 0.02
    ax.set_ylim(lo, max(r2) + 0.03)
axes[0].set_ylabel("held-out R²")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=9.5)
fig.tight_layout(rect=(0, 0.05, 1, 1))
save(fig, "panel_size.png")
