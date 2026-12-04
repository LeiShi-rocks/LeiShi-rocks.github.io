"""Shared visual language for all article figures.

Color roles are fixed across every figure and the equations in the article:
  BACON (full calibrated model)  -> orange
  Human labels only              -> gray
  Raw AI judges (uncalibrated)   -> blue
  Embeddings only                -> green
  Judge scores only (calibrated) -> purple
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)

BACON = "#D9480F"
HUMAN = "#6B7280"
RAW = "#2563EB"
EMB = "#059669"
JUDGE = "#7C3AED"
LIGHT = "#E5E7EB"
INK = "#111827"

# Used only where datasets (not methods) are compared within one panel.
DATASET_COLORS = {"PERSUADE": "#9D174D", "MQM": "#0E7490", "WebDesign": "#A16207"}


def setup():
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9CA3AF",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#F3F4F6",
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
        }
    )


def save(fig, name):
    path = FIG_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")
