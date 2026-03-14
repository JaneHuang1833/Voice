#!/usr/bin/env python3
"""
CCA Comparison: Experiment A (plain PCA) vs B (sPCA-vol) vs C (sPCA-all)

For each experiment:
  - 5-fold cross-validation
  - n_components ∈ {1, ..., 8}
  - Metric: mean canonical correlation on validation fold

Output:
  cca_comparison_results.csv   — per-experiment, per-n_components CV metrics
  cca_comparison_report.md     — summary report
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from scipy.stats import pearsonr
from datetime import datetime
import logging
import warnings
import sys

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler("cca_comparison.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

np.random.seed(42)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path("/home/ivyhuang/project/earningscall_full/experiment")
EXP_A = BASE / "0305_pca_returns_extended"
EXP_BC = BASE / "0312_sPCA"
OUTPUT_DIR = EXP_BC
N_SPLITS = 5
MAX_COMPONENTS = 8


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_experiment(x_path: Path, y_path: Path, label: str):
    """Load X and Y, return aligned feature matrices and meeting IDs."""
    df_X = pd.read_csv(x_path)
    df_Y = pd.read_csv(y_path)
    # align on meeting_id
    common = list(
        dict.fromkeys(
            m for m in df_X["meeting_id"] if m in set(df_Y["meeting_id"])
        )
    )
    df_X = df_X.set_index("meeting_id").loc[common].reset_index()
    df_Y = df_Y.set_index("meeting_id").loc[common].reset_index()
    assert (df_X["meeting_id"] == df_Y["meeting_id"]).all()
    X = df_X.drop(columns=["meeting_id"]).values.astype(np.float64)
    Y = df_Y.drop(columns=["meeting_id"]).values.astype(np.float64)
    logger.info(f"  [{label}] X={X.shape}, Y={Y.shape}, meetings={len(common)}")
    return X, Y, common, list(df_X.columns[1:]), list(df_Y.columns[1:])


def run_cca_cv(X: np.ndarray, Y: np.ndarray, n_components: int,
               n_splits: int = N_SPLITS):
    """5-fold CV: return (cv_mean, cv_std, full_model, full_avg_corr)."""
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_s = scaler_X.fit_transform(X)
    Y_s = scaler_Y.fit_transform(Y)

    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = []

    for train_idx, val_idx in kfold.split(X_s):
        X_tr, X_va = X_s[train_idx], X_s[val_idx]
        Y_tr, Y_va = Y_s[train_idx], Y_s[val_idx]
        cca = CCA(n_components=n_components, max_iter=1000)
        cca.fit(X_tr, Y_tr)
        Xc_va, Yc_va = cca.transform(X_va, Y_va)
        corrs = [
            pearsonr(Xc_va[:, i], Yc_va[:, i])[0] for i in range(n_components)
        ]
        cv_scores.append(np.mean(corrs))

    # full-data fit for canonical correlations
    cca_full = CCA(n_components=n_components, max_iter=1000)
    cca_full.fit(X_s, Y_s)
    Xc, Yc = cca_full.transform(X_s, Y_s)
    full_corrs = [pearsonr(Xc[:, i], Yc[:, i])[0] for i in range(n_components)]

    return (
        float(np.mean(cv_scores)),
        float(np.std(cv_scores)),
        cca_full,
        float(np.mean(full_corrs)),
        full_corrs,
    )


def run_prediction_analysis(X: np.ndarray, Y: np.ndarray, y_cols,
                             best_cca: CCA):
    """Use best CCA to predict each Y column; return R² per column."""
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score

    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    X_s = scaler_X.fit_transform(X)
    Y_s = scaler_Y.fit_transform(Y)

    Xc, _ = best_cca.transform(X_s, Y_s)
    r2_scores = {}
    for i, col in enumerate(y_cols):
        lr = LinearRegression()
        lr.fit(Xc, Y_s[:, i])
        y_pred = lr.predict(Xc)
        r2_scores[col] = float(r2_score(Y_s[:, i], y_pred))
    return r2_scores


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("CCA Comparison: A (PCA) vs B (sPCA-vol) vs C (sPCA-all)")
    logger.info("=" * 70)

    # ── load experiments ────────────────────────────────────────────────────────
    logger.info("\n[Loading data]")
    experiments = {
        "A_pca": (EXP_A / "dataset_X.csv", EXP_A / "dataset_Y.csv"),
        "B_spca_vol": (EXP_BC / "dataset_X_spca_vol.csv", EXP_BC / "dataset_Y.csv"),
        "C_spca_all": (EXP_BC / "dataset_X_spca_all.csv", EXP_BC / "dataset_Y.csv"),
    }

    exp_data = {}
    for label, (x_path, y_path) in experiments.items():
        exp_data[label] = load_experiment(x_path, y_path, label)

    # ── find common meetings across A, B, C for fair comparison ────────────────
    sets = [set(exp_data[k][2]) for k in exp_data]
    common_all = sorted(sets[0].intersection(*sets[1:]))
    logger.info(f"\nCommon meetings across A/B/C: {len(common_all)}")

    # ── run CCA for each experiment × n_components ─────────────────────────────
    all_results = []
    best_models = {}   # label → (n_best, cca_model, X, Y, y_cols)

    for label, (X, Y, ids, x_cols, y_cols) in exp_data.items():
        logger.info(f"\n{'='*70}")
        logger.info(f"Experiment {label}  ({X.shape[0]} meetings, {X.shape[1]} X-features)")
        logger.info("=" * 70)

        # restrict to common meetings
        id_arr = np.array(ids)
        mask = np.isin(id_arr, common_all)
        X_c = X[mask]
        Y_c = Y[mask]
        logger.info(f"  After restricting to common: X={X_c.shape}, Y={Y_c.shape}")

        best_cv, best_n, best_model_obj = -np.inf, None, None

        for n_comp in range(1, min(MAX_COMPONENTS, X.shape[1], Y.shape[1]) + 1):
            try:
                cv_mean, cv_std, cca_full, avg_corr, corrs = run_cca_cv(
                    X_c, Y_c, n_comp
                )
                logger.info(
                    f"  n_comp={n_comp}: cv={cv_mean:.4f}±{cv_std:.4f}, "
                    f"full_corr={avg_corr:.4f}"
                )
                row = {
                    "experiment": label,
                    "n_components": n_comp,
                    "cv_mean": cv_mean,
                    "cv_std": cv_std,
                    "full_avg_corr": avg_corr,
                    "full_corrs": str([round(c, 4) for c in corrs]),
                }
                all_results.append(row)

                if cv_mean > best_cv:
                    best_cv = cv_mean
                    best_n = n_comp
                    best_model_obj = (cca_full, X_c, Y_c, y_cols)
                    logger.info(f"  ★ New best n_comp={n_comp}, cv={cv_mean:.4f}")

            except Exception as e:
                logger.error(f"  Error n_comp={n_comp}: {e}")

        best_models[label] = (best_n, best_cv, best_model_obj)
        logger.info(f"\n  → Best: n_comp={best_n}, cv={best_cv:.4f}")

    # ── prediction R² for best model per experiment ────────────────────────────
    logger.info("\n[Prediction R² analysis]")
    pred_results = {}
    for label, (best_n, best_cv, model_tuple) in best_models.items():
        if model_tuple is None:
            continue
        cca_full, X_c, Y_c, y_cols = model_tuple
        r2s = run_prediction_analysis(X_c, Y_c, y_cols, cca_full)
        best_r2_col = max(r2s, key=r2s.get)
        pred_results[label] = {
            "r2_scores": r2s,
            "best_r2_col": best_r2_col,
            "best_r2_val": r2s[best_r2_col],
        }
        logger.info(
            f"  {label}: best R²={r2s[best_r2_col]:.4f} ({best_r2_col})"
        )

    # ── save results CSV ────────────────────────────────────────────────────────
    df_results = pd.DataFrame(all_results)
    df_results.to_csv(OUTPUT_DIR / "cca_comparison_results.csv", index=False)
    logger.info(f"\n✓ Saved cca_comparison_results.csv")

    # per-experiment best summary
    summary_rows = []
    for label, (best_n, best_cv, model_tuple) in best_models.items():
        pr = pred_results.get(label, {})
        summary_rows.append({
            "experiment": label,
            "n_meetings": int(sum(np.isin(np.array(exp_data[label][2]), common_all))),
            "n_x_features": exp_data[label][0].shape[1],
            "best_n_components": best_n,
            "best_cv_score": round(best_cv, 4),
            "best_r2": round(pr.get("best_r2_val", np.nan), 4),
            "best_r2_target": pr.get("best_r2_col", ""),
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(OUTPUT_DIR / "cca_comparison_summary.csv", index=False)
    logger.info("✓ Saved cca_comparison_summary.csv")

    # ── generate markdown report ───────────────────────────────────────────────
    report = []
    report.append("# sPCA CCA Comparison Report")
    report.append(f"\n**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n**Common meetings (A∩B∩C)**: {len(common_all)}\n")

    report.append("## Experiment Summary\n")
    report.append("| Experiment | X features | Best n_comp | Best CV | Best R² | Best target |")
    report.append("|------------|-----------|-------------|---------|---------|-------------|")
    for r in summary_rows:
        report.append(
            f"| {r['experiment']} | {r['n_x_features']} | "
            f"{r['best_n_components']} | {r['best_cv_score']:.4f} | "
            f"{r['best_r2']:.4f} | {r['best_r2_target']} |"
        )
    report.append("")

    report.append("## CV Scores by n_components\n")
    for exp_label in experiments:
        rows = df_results[df_results["experiment"] == exp_label].sort_values("n_components")
        report.append(f"### {exp_label}\n")
        report.append("| n_comp | CV mean | CV std | Full avg corr |")
        report.append("|--------|---------|--------|---------------|")
        for _, rw in rows.iterrows():
            report.append(
                f"| {int(rw['n_components'])} | {rw['cv_mean']:.4f} | "
                f"{rw['cv_std']:.4f} | {rw['full_avg_corr']:.4f} |"
            )
        report.append("")

    report.append("## Prediction R² (best model per experiment)\n")
    report.append("| Experiment | Target | R² |")
    report.append("|------------|--------|----|")
    for exp_label in experiments:
        if exp_label not in pred_results:
            continue
        r2s = pred_results[exp_label]["r2_scores"]
        for col, val in sorted(r2s.items(), key=lambda x: -x[1]):
            report.append(f"| {exp_label} | {col} | {val:.4f} |")
    report.append("")

    report.append("## Baseline (Exp A) Reference\n")
    report.append("- Source: `experiment/0305_pca_returns_extended/`")
    report.append("- Method: plain PCA on 1024-dim embeddings, 8 PCs\n")

    report.append("## Key Findings\n")
    best_exp = max(summary_rows, key=lambda r: r["best_cv_score"])
    report.append(f"- **Best overall**: {best_exp['experiment']} "
                  f"(CV={best_exp['best_cv_score']:.4f})")
    for r in summary_rows:
        a_cv = next((x["best_cv_score"] for x in summary_rows if x["experiment"] == "A_pca"), 0)
        delta = r["best_cv_score"] - a_cv
        sign = "+" if delta >= 0 else ""
        report.append(f"- {r['experiment']} vs A: Δcv = {sign}{delta:.4f}")
    report.append("")

    report_text = "\n".join(report)
    report_path = OUTPUT_DIR / "cca_comparison_report.md"
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info(f"✓ Saved cca_comparison_report.md")

    # ── final console summary ───────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("COMPARISON COMPLETE")
    logger.info("=" * 70)
    for r in summary_rows:
        logger.info(
            f"  {r['experiment']:20s}  cv={r['best_cv_score']:.4f}  "
            f"R²={r['best_r2']:.4f}  ({r['best_r2_target']})"
        )
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
