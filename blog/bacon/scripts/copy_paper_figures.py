"""Copy three figures from the paper whose underlying result files are not
redistributed with this article (they require the licensed raw datasets and the
full simulation runs). These are the authors' own matplotlib renders, produced
by the BACON analysis code; they are copied unchanged.

Set BACON_PAPER_FIGURES to the paper's figure folder if it is not at the
default relative location.
"""

import os
import shutil
from pathlib import Path

from style import FIG_DIR

src_dir = Path(os.environ.get("BACON_PAPER_FIGURES", Path(__file__).resolve().parents[2] / "BACON-paper" / "figures"))

COPIES = {
    "persuade_grade10_human_vs_llm_score_distribution.png": "paper_persuade_judge_distributions.png",
    "persuade_uniform_dr_bias_sd_rmse.png": "paper_persuade_estimator.png",
    "mqm_uniform_dr_ranking_quality_crossfit.png": "paper_mqm_system_ranking.png",
}

for src, dst in COPIES.items():
    shutil.copyfile(src_dir / src, FIG_DIR / dst)
    print(f"copied {dst}")
