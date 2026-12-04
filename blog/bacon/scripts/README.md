# Figure scripts

Run `python make_all.py` from this folder to regenerate every figure in `../figures/` (requires `numpy` and `matplotlib`).

- `style.py`: shared colors. Orange is BACON, gray is human labels only, blue is raw AI judges, green is embeddings only, and purple is calibrated judge scores only.
- `paper_results.py`: every reported number that is plotted, transcribed from the paper's tables and annotated with its source table.
- `hero.py`, `anatomy.py`: illustrations on synthetic data, labeled as such in the article.
- `cost.py`, `features.py`, `panel_size.py`, `cost_matched.py`, `label_noise.py`, `shift.py`, `item_level.py`, `quantiles.py`: re-plots of the reported results.
- `copy_paper_figures.py`: copies three figures rendered by the BACON analysis code (the PERSUADE judge score distributions, the PERSUADE estimator bias/SD/RMSE, and MQM system ranking). Their raw simulation outputs require the licensed datasets and are not redistributed.
- `check_snippet.py`: runs the code snippet from Section 3 and reports its confidence-interval coverage (requires `scikit-learn`).
