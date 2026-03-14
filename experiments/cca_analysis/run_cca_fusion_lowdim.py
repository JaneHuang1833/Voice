#!/usr/bin/env python3
"""
CCA experiments on fusion feature sets D, E, F (low-dim acoustic features).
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
Y_PATH = f"{BASE}/dataset_Y.csv"


def setup_logger(name, log_file):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers.clear()
    fh = logging.FileHandler(log_file)
    sh = logging.StreamHandler()
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def run_cca_experiment(X_path, Y_path, out_dir, label):
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger(label, f"{out_dir}/cca_experiment.log")

    logger.info("=" * 70)
    logger.info(f"CCA Experiment: {label}")
    logger.info("=" * 70)

    X_df = pd.read_csv(X_path)
    Y_df = pd.read_csv(Y_path)

    merged = X_df.merge(Y_df, on="meeting_id")
    # Drop any remaining NaN rows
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
                 ).to_csv(f"{out_dir}/cca_X_loadings.csv")
    pd.DataFrame(best_model.y_weights_, index=Y_cols,
                 columns=[f"Component_{i+1}" for i in range(best_n)]
                 ).to_csv(f"{out_dir}/cca_Y_loadings.csv")
    pd.DataFrame(results).to_csv(f"{out_dir}/cca_model_comparison.csv", index=False)
    pd.DataFrame(pred_rows).to_csv(f"{out_dir}/cca_prediction_metrics.csv", index=False)

    logger.info(f"✓ Results saved to {out_dir}/")
    return {"label": label, "best_n": best_n, "best_cv": best_score,
            "best_corr": canonical_corrs[0][0],
            "best_pred_target": best_pred["target"],
            "best_pred_r2": best_pred["r2"]}


if __name__ == "__main__":
    print("=" * 70)
    print("CCA Fusion Experiments: D, E, F (Low-dim Acoustic Features)")
    print("=" * 70)

    experiments = [
        ("fusion_D", f"{BASE}/fusion_D_dataset_X.csv", f"{BASE}/cca_fusion_D"),
        ("fusion_E", f"{BASE}/fusion_E_dataset_X.csv", f"{BASE}/cca_fusion_E"),
        ("fusion_F", f"{BASE}/fusion_F_dataset_X.csv", f"{BASE}/cca_fusion_F"),
    ]

    summary = []
    for label, x_path, out_dir in experiments:
        print(f"\n{'='*70}")
        print(f"Running: {label}")
        print(f"{'='*70}")
        result = run_cca_experiment(x_path, Y_PATH, out_dir, label)
        summary.append(result)

    print("\n" + "=" * 70)
    print("SUMMARY COMPARISON")
    print("=" * 70)
    print(f"{'Label':<12} {'Best_n':>6} {'CV_score':>10} {'Corr':>8} {'Best_R2':>8} {'Best_target'}")
    print("-" * 70)
    for r in summary:
        print(f"{r['label']:<12} {r['best_n']:>6} {r['best_cv']:>10.4f} "
              f"{r['best_corr']:>8.4f} {r['best_pred_r2']:>8.4f} {r['best_pred_target']}")

    print("\nBaselines (from 0310_3emopro_PCA):")
    print(f"  fusion_B (emo+residual): CV=0.1428, corr=0.1795, best_R²=0.0217")
    print(f"  PCA baseline:            CV=0.1243, corr=0.1407, best_R²=0.0165")
    print(f"  Emotion baseline:        CV=0.1107, corr=0.1534, best_R²=0.0147")

    pd.DataFrame(summary).to_csv(f"{BASE}/cca_fusion_summary_lowdim.csv", index=False)
    print(f"\n✓ Summary saved to {BASE}/cca_fusion_summary_lowdim.csv")
