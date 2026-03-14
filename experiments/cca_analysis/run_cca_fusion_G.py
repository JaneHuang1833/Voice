#!/usr/bin/env python3
"""
CCA experiment on fusion_G: 20 low-dim acoustic + 8 original PCA.
Compare with fusion_D (low-dim + residual PCA).
"""

import os
import pandas as pd
import numpy as np
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import logging
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

BASE  = "/home/ivyhuang/project/earningscall_full/experiment/0310_lowdim_PCA"
X_PATH = f"{BASE}/fusion_G_dataset_X.csv"
Y_PATH = f"{BASE}/dataset_Y.csv"
OUT_DIR = f"{BASE}/cca_fusion_G"

os.makedirs(OUT_DIR, exist_ok=True)

# Setup logger
logger = logging.getLogger("fusion_G")
logger.setLevel(logging.INFO)
if logger.handlers:
    logger.handlers.clear()
fh = logging.FileHandler(f"{OUT_DIR}/cca_experiment.log")
sh = logging.StreamHandler()
fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
fh.setFormatter(fmt)
sh.setFormatter(fmt)
logger.addHandler(fh)
logger.addHandler(sh)

logger.info("=" * 70)
logger.info("CCA Experiment: fusion_G (low-dim + original PCA)")
logger.info("=" * 70)

X_df = pd.read_csv(X_PATH)
Y_df = pd.read_csv(Y_PATH)

merged = X_df.merge(Y_df, on="meeting_id")
before = len(merged)
merged = merged.dropna()
if len(merged) < before:
    logger.info(f"Dropped {before - len(merged)} NaN rows")
logger.info(f"Aligned samples: {len(merged)}")

X_cols = [c for c in X_df.columns if c != "meeting_id"]
Y_cols = [c for c in Y_df.columns if c != "meeting_id"]

X_raw = merged[X_cols].values
Y_raw = merged[Y_cols].values

scaler_X = StandardScaler()
scaler_Y = StandardScaler()
X_s = scaler_X.fit_transform(X_raw)
Y_s = scaler_Y.fit_transform(Y_raw)

logger.info(f"X features: {len(X_cols)}, Y features: {len(Y_cols)}")

max_comp = min(len(X_cols), len(Y_cols), 10)
results = []
best_score = -np.inf
best_n = 1
best_model = None

for n_comp in range(1, max_comp + 1):
    try:
        cca = CCA(n_components=n_comp, max_iter=1000)
        cca.fit(X_s, Y_s)
        X_c, Y_c = cca.transform(X_s, Y_s)

        canonical_corrs = [pearsonr(X_c[:, i], Y_c[:, i])[0] for i in range(n_comp)]
        avg_corr = np.mean(canonical_corrs)

        kfold = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = []
        for tr, va in kfold.split(X_s):
            cca_cv = CCA(n_components=n_comp, max_iter=1000)
            cca_cv.fit(X_s[tr], Y_s[tr])
            Xv, Yv = cca_cv.transform(X_s[va], Y_s[va])
            cv_scores.append(np.mean([pearsonr(Xv[:, i], Yv[:, i])[0] for i in range(n_comp)]))

        cv_mean = np.mean(cv_scores)
        cv_std  = np.std(cv_scores)
        results.append({"n_components": n_comp, "avg_canonical_corr": avg_corr,
                        "cv_mean": cv_mean, "cv_std": cv_std})

        logger.info(f"n={n_comp}: corr={avg_corr:.4f}, CV={cv_mean:.4f}±{cv_std:.4f}")

        if cv_mean > best_score:
            best_score = cv_mean
            best_n = n_comp
            best_model = cca
            logger.info(f"  ★ New best")

    except Exception as e:
        logger.error(f"n={n_comp} failed: {e}")

logger.info(f"\nBest: n_components={best_n}, CV={best_score:.4f}")

X_c, Y_c = best_model.transform(X_s, Y_s)
canonical_corrs = [pearsonr(X_c[:, i], Y_c[:, i]) for i in range(best_n)]

pred_rows = []
for i, yc in enumerate(Y_cols):
    lr = LinearRegression()
    lr.fit(X_c, Y_s[:, i])
    y_pred = lr.predict(X_c)
    r2 = r2_score(Y_s[:, i], y_pred)
    corr, pval = pearsonr(Y_s[:, i], y_pred)
    pred_rows.append({"target": yc, "r2": r2, "corr": corr, "pval": pval})
    logger.info(f"  {yc}: R²={r2:.4f}, corr={corr:.4f}")

best_pred = max(pred_rows, key=lambda x: x["r2"])
logger.info(f"\nBest predicted: {best_pred['target']} R²={best_pred['r2']:.4f}")

X_var_total = np.sum(np.var(X_s, axis=0))
for i in range(best_n):
    var_pct = np.var(X_c[:, i]) / X_var_total * 100
    logger.info(f"X canonical variate {i+1} explains {var_pct:.2f}% of X variance")

pd.DataFrame(best_model.x_weights_, index=X_cols,
             columns=[f"Component_{i+1}" for i in range(best_n)]
             ).to_csv(f"{OUT_DIR}/cca_X_loadings.csv")
pd.DataFrame(best_model.y_weights_, index=Y_cols,
             columns=[f"Component_{i+1}" for i in range(best_n)]
             ).to_csv(f"{OUT_DIR}/cca_Y_loadings.csv")
pd.DataFrame(results).to_csv(f"{OUT_DIR}/cca_model_comparison.csv", index=False)
pd.DataFrame(pred_rows).to_csv(f"{OUT_DIR}/cca_prediction_metrics.csv", index=False)

logger.info(f"✓ Results saved to {OUT_DIR}/")

# Print comparison
print("\n" + "=" * 70)
print("COMPARISON: fusion_G vs fusion_D")
print("=" * 70)
print(f"fusion_G (low-dim + original PCA):  CV={best_score:.4f}, corr={canonical_corrs[0][0]:.4f}, best_R²={best_pred['r2']:.4f}")
print(f"fusion_D (low-dim + residual PCA):  CV=0.1858, corr=0.2284, best_R²=0.0360")
print(f"\nDifference: ΔCV={best_score - 0.1858:.4f}, Δcorr={canonical_corrs[0][0] - 0.2284:.4f}, ΔR²={best_pred['r2'] - 0.0360:.4f}")
