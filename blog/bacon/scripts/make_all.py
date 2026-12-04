"""Regenerate every figure in the article."""

import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "hero.py",
    "anatomy.py",
    "cost.py",
    "features.py",
    "panel_size.py",
    "cost_matched.py",
    "label_noise.py",
    "shift.py",
    "item_level.py",
    "quantiles.py",
    "copy_paper_figures.py",
]

for name in SCRIPTS:
    print(f"== {name}")
    runpy.run_path(str(HERE / name), run_name="__main__")
