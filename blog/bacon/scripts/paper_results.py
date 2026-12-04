"""Values transcribed from the tables of the BACON paper.

Nothing here is re-computed; every number is copied from the table noted in the
comment above it so that each plotted value can be traced to the source.
"""

DATASETS = ["PERSUADE", "MQM", "WebDesign"]

# "Evidence for uncertainty features" table: held-out R^2 by feature family
# (5-fold, 64 embedding PCs; WebDesign averages six outcomes).
FEATURE_FAMILIES = [
    "Embeddings\nonly",
    "Judge scores\nonly",
    "Scores +\nuncertainty",
    "Scores +\nembeddings",
    "Scores + unc.\n+ embeddings",
]
FEATURE_R2 = {
    "PERSUADE": [0.673, 0.387, 0.396, 0.700, 0.699],
    "MQM": [0.170, 0.318, 0.329, 0.387, 0.393],
    "WebDesign": [0.498, 0.394, 0.413, 0.561, 0.562],
}
# Uncalibrated raw average of all judges (oracle ablation tables).
# PERSUADE: 0.361; WebDesign: -9.719; MQM: reported only as "< 0".
RAW_AVG_R2 = {"PERSUADE": 0.361, "MQM": None, "WebDesign": -9.719}

# "Marginal utility of panel size" tables (mean over sampled panels).
PANEL = {
    "PERSUADE": {"k": [1, 2, 4, 6, 8], "r2": [0.683, 0.688, 0.692, 0.698, 0.699]},
    "MQM": {"k": [1, 2, 3, 4, 5, 6], "r2": [0.304, 0.346, 0.363, 0.376, 0.385, 0.393]},
    "WebDesign": {"k": [1, 2, 3, 4, 5, 6], "r2": [0.527, 0.542, 0.546, 0.553, 0.559, 0.562]},
}
# Embedding-only baseline at 64 PCs (PCA-sensitivity table).
EMB_ONLY_R2 = {"PERSUADE": 0.673, "MQM": 0.170, "WebDesign": 0.498}

# Cost-matched tables: RMSE of the AEE mean estimate (100 paired trials).
ETAS = [0.05, 0.10, 0.20, 0.30]
COST_MATCHED = {
    "PERSUADE": {
        "single": [0.0440, 0.0261, 0.0196, 0.0116],
        "panel": [0.0475, 0.0259, 0.0200, 0.0111],
        "label": "PERSUADE: GPT-4.1 (\\$5.53) vs six cheaper judges (\\$5.20)",
    },
    "MQM": {
        "single": [0.0658, 0.0510, 0.0302, 0.0218],
        "panel": [0.0635, 0.0496, 0.0290, 0.0230],
        "label": "MQM: GPT-4.1 (\\$92.02) vs four cheaper judges (\\$91.12)",
    },
}
WEBDESIGN_COST = {  # GPT-4.1 ($3.17) vs three-judge panel ($1.52)
    "AE": ([0.0806, 0.0615, 0.0357, 0.0272], [0.0798, 0.0633, 0.0347, 0.0268]),
    "TRU": ([0.0952, 0.0595, 0.0394, 0.0242], [0.0879, 0.0557, 0.0352, 0.0228]),
    "TYP": ([0.0897, 0.0488, 0.0298, 0.0259], [0.0792, 0.0464, 0.0301, 0.0251]),
    "EXMPL": ([0.0926, 0.0545, 0.0324, 0.0255], [0.0866, 0.0480, 0.0345, 0.0253]),
    "AVG": ([0.0977, 0.0532, 0.0330, 0.0259], [0.0860, 0.0531, 0.0304, 0.0231]),
    "US": ([0.0822, 0.0495, 0.0380, 0.0279], [0.0800, 0.0491, 0.0379, 0.0262]),
}

# Label-noise table: (bias, RMSE, coverage) at eta = 0.05, 0.10, 0.20.
NOISE_ETAS = [0.05, 0.10, 0.20]
LABEL_NOISE = {
    "PERSUADE": {
        "title": "PERSUADE: ±1 label flips",
        "rows": {
            "5% flipped": [(0.002, 0.049, 0.98), (0.000, 0.030, 0.98), (0.000, 0.023, 0.91)],
            "15% flipped": [(0.006, 0.058, 0.94), (0.004, 0.033, 0.96), (0.003, 0.025, 0.94)],
            "30% flipped": [(0.013, 0.067, 0.93), (0.007, 0.039, 0.94), (0.007, 0.030, 0.91)],
        },
    },
    "WebDesign": {
        "title": "WebDesign: Gaussian label noise",
        "rows": {
            "std 0.10": [(-0.004, 0.076, 0.95), (0.008, 0.053, 0.94), (-0.006, 0.032, 0.98)],
            "std 0.25": [(-0.010, 0.080, 0.95), (0.002, 0.063, 0.96), (-0.009, 0.037, 0.95)],
            "std 0.50": [(-0.017, 0.094, 0.97), (0.011, 0.074, 0.97), (-0.019, 0.050, 0.94)],
        },
    },
    "MQM": {
        "title": "MQM: real raters, fixed rating budget",
        "rows": {
            "1 rater / item": [(-0.005, 0.113, 0.96), (0.005, 0.074, 0.98), (0.000, 0.054, 0.94)],
            "2 raters / item": [(-0.011, 0.129, 0.95), (0.005, 0.100, 0.94), (0.006, 0.064, 0.96)],
            "3 raters / item": [(-0.006, 0.150, 0.93), (-0.007, 0.093, 0.97), (-0.008, 0.073, 0.94)],
        },
    },
}

# Distribution-shift table (leave-one-group-out).
SHIFT = [
    # (task, held-out group, R2, rho, residual bias r_bar)
    ("PERSUADE", "Grade 10", 0.25, 0.65, +0.27),
    ("PERSUADE", "Grade 11", 0.57, 0.74, +0.11),
    ("WebDesign", "University sites", 0.49, 0.72, -0.07),
    ("WebDesign", "Commercial-bank sites", -0.13, 0.60, +0.43),
    ("MQM", "MT engines (mean of 7)", 0.42, 0.73, +0.43),
    ("MQM", "Human translations (mean of 3)", -0.86, 0.52, -1.12),
]

# Item-level acceptance table: held-out quality vs eta.
ITEM_ETAS = [0.05, 0.10, 0.20, 0.30]
ITEM_LEVEL = {
    "PERSUADE": {
        "r2_med": [0.508, 0.624, 0.682, 0.694],
        "r2_worst": [0.311, 0.580, 0.647, 0.683],
        "rho": [0.736, 0.790, 0.822, 0.832],
    },
    "MQM": {
        "r2_med": [0.333, 0.345, 0.364, 0.370],
        "r2_worst": [0.309, 0.336, 0.348, 0.361],
        "rho": [0.608, 0.625, 0.641, 0.649],
    },
    "WebDesign": {
        "r2_med": [0.331, 0.421, 0.495, 0.520],
        "r2_worst": [0.018, -2.188, 0.431, 0.479],
        "rho": [0.601, 0.638, 0.696, 0.712],
    },
}

# Quantile tables: (sample-quantile MSE, residual-CDF AEE MSE).
QUANTILE_WEB = {  # median, eta = 10% then 20%
    "AE": [(0.00821, 0.00703), (0.00380, 0.00350)],
    "TRU": [(0.00879, 0.00749), (0.00421, 0.00360)],
    "TYP": [(0.00905, 0.00564), (0.00344, 0.00220)],
    "EXMPL": [(0.01071, 0.00681), (0.00576, 0.00293)],
    "AVG": [(0.00979, 0.00575), (0.00648, 0.00444)],
    "US": [(0.00606, 0.00533), (0.00310, 0.00296)],
}
QUANTILE_MQM = {  # quantile -> [(eta 10%), (eta 20%)]
    "Q25": [(0.000257, 0.000033), (0.000011, 0.000000)],
    "Q50": [(0.014414, 0.013978), (0.010378, 0.009544)],
    "Q75": [(0.018336, 0.020056), (0.008633, 0.006956)],
}

# Cost ledger for PERSUADE grade 10 (USD ranges).
COST_LEDGER = [
    ("Embeddings, one pass", 0.34, 0.34),
    ("Eight LLM judges, one pass", 16, 21),
    ("One human rating for 10% of essays", 279, 559),
    ("One human rating for every essay", 2792, 5585),
    ("Three human ratings for every essay", 8377, 16754),
]
