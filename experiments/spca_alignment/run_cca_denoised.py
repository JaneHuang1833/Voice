#!/usr/bin/env python3
"""
CCA Comparison: A (plain PCA baseline) vs D/E/F (denoised sPCA variants)

Loads all datasets from 0313_sPCA_denoised/ + baseline from 0305_pca_returns_extended/.
5-fold CV, n_components ∈ {1..8}. Outputs comparison CSV + markdown report.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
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
        logging.FileHandler("cca_denoised.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)
np.random.seed(42)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_A  = Path("/home/ivyhuang/project/earningscall_full/experiment/0305_pca_returns_extended")
BASE_BC = Path("/home/ivyhuang/project/earningscall_full/experiment/0312_sPCA")
BASE_D  = Path("/home/ivyhuang/project/earningscall_full/experiment/0313_sPCA_denoised")
OUT     = BASE_D
N_SPLITS = 5
MAX_COMP = 8


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_XY(x_path: Path, y_path: Path):
    df_X = pd.read_csv(x_path)
    df_Y = pd.read_csv(y_path)
    common = [m for m in df_X["meeting_id"] if m in set(df_Y["meeting_id"])]
    df_X = df_X.set_index("meeting_id").loc[common].reset_index()
    df_Y = df_Y.set_index("meeting_id").loc[common].reset_index()
    X = df_X.drop(columns=["meeting_id"]).values.astype(np.float64)
    Y = df_Y.drop(columns=["meeting_id"]).values.astype(np.float64)
    y_cols = [c for c in df_Y.columns if c != "meeting_id"]
    return X, Y, y_cols, len(common)


def cca_cv(X, Y, n_comp):
    sx, sy = StandardScaler(), StandardScaler()
    Xs = sx.fit_transform(X)
    Ys = sy.fit_transform(Y)
    scores = []
    for tr, va in KFold(n_splits=N_SPLITS, shuffle=True, random_state=42).split(Xs):
        m = CCA(n_components=n_comp, max_iter=1000)
        m.fit(Xs[tr], Ys[tr])
        xc, yc = m.transform(Xs[va], Ys[va])
        scores.append(np.mean([pearsonr(xc[:, i], yc[:, i])[0] for i in range(n_comp)]))
    # full-data model
    m_full = CCA(n_components=n_comp, max_iter=1000)
    m_full.fit(Xs, Ys)
    xc_f, yc_f = m_full.transform(Xs, Ys)
    full_corr = np.mean([pearsonr(xc_f[:, i], yc_f[:, i])[0] for i in range(n_comp)])
    return float(np.mean(scores)), float(np.std(scores)), m_full, float(full_corr), sx, sy


def best_r2(X, Y, y_cols, cca_model, sx, sy):
    Xs = sx.transform(X)
    Ys = sy.transform(Y)
    xc, _ = cca_model.transform(Xs, Ys)
    r2s = {}
    for i, col in enumerate(y_cols):
        lr = LinearRegression().fit(xc, Ys[:, i])
        r2s[col] = float(r2_score(Ys[:, i], lr.predict(xc)))
    best_col = max(r2s, key=r2s.get)
    return r2s, best_col, r2s[best_col]


# ── Experiment registry ────────────────────────────────────────────────────────
def get_experiments():
    exps = {
        "A_pca":      (BASE_A  / "dataset_X.csv",            BASE_A  / "dataset_Y.csv"),
        "B_spca_vol": (BASE_BC / "dataset_X_spca_vol.csv",   BASE_BC / "dataset_Y.csv"),
        "D_k1":       (BASE_D  / "dataset_X_D_k1.csv",       BASE_D  / "dataset_Y.csv"),
        "D_k3":       (BASE_D  / "dataset_X_D_k3.csv",       BASE_D  / "dataset_Y.csv"),
        "D_k5":       (BASE_D  / "dataset_X_D_k5.csv",       BASE_D  / "dataset_Y.csv"),
        "E_top50":    (BASE_D  / "dataset_X_E_top50.csv",     BASE_D  / "dataset_Y.csv"),
        "E_top100":   (BASE_D  / "dataset_X_E_top100.csv",    BASE_D  / "dataset_Y.csv"),
        "E_top200":   (BASE_D  / "dataset_X_E_top200.csv",    BASE_D  / "dataset_Y.csv"),
        "E_top300":   (BASE_D  / "dataset_X_E_top300.csv",    BASE_D  / "dataset_Y.csv"),
        "F_k3_top100":(BASE_D  / "dataset_X_F_k3_top100.csv",BASE_D  / "dataset_Y.csv"),
    }
    return exps


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("CCA: A (PCA baseline) vs D/E/F (denoised sPCA)")
    logger.info("=" * 70)

    exps = get_experiments()
    all_rows = []
    summary  = []

    for label, (xp, yp) in exps.items():
        logger.info(f"\n{'='*70}")
        logger.info(f"Experiment: {label}")
        logger.info("=" * 70)

        try:
            X, Y, y_cols, n_mtg = load_XY(xp, yp)
        except FileNotFoundError as e:
            logger.warning(f"  Skipping {label}: {e}")
            continue

        logger.info(f"  X={X.shape}, Y={Y.shape}")

        best_cv, best_n, best_model_info = -np.inf, None, None

        for n_comp in range(1, min(MAX_COMP, X.shape[1], Y.shape[1]) + 1):
            try:
                cv_m, cv_s, m_full, full_c, sx, sy = cca_cv(X, Y, n_comp)
                logger.info(f"  n_comp={n_comp}: cv={cv_m:.4f}±{cv_s:.4f}, full_corr={full_c:.4f}")
                all_rows.append({
                    "experiment": label, "n_components": n_comp,
                    "cv_mean": cv_m, "cv_std": cv_s, "full_avg_corr": full_c,
                })
                if cv_m > best_cv:
                    best_cv, best_n = cv_m, n_comp
                    best_model_info = (m_full, X, Y, y_cols, sx, sy)
                    logger.info(f"  ★ best n_comp={n_comp}, cv={cv_m:.4f}")
            except Exception as e:
                logger.error(f"  n_comp={n_comp} error: {e}")

        if best_model_info:
            m_full, X, Y, y_cols, sx, sy = best_model_info
            r2s, bcol, bval = best_r2(X, Y, y_cols, m_full, sx, sy)
            logger.info(f"  → best n_comp={best_n}, cv={best_cv:.4f}, "
                        f"best R²={bval:.4f} ({bcol})")
            summary.append({
                "experiment": label, "n_meetings": n_mtg,
                "n_x_features": X.shape[1],
                "best_n_components": best_n,
                "best_cv_score": round(best_cv, 4),
                "best_r2": round(bval, 4),
                "best_r2_target": bcol,
            })

    # ── save CSVs ───────────────────────────────────────────────────────────────
    df_all  = pd.DataFrame(all_rows)
    df_sum  = pd.DataFrame(summary)
    df_all.to_csv(OUT / "cca_denoised_results.csv", index=False)
    df_sum.to_csv(OUT / "cca_denoised_summary.csv", index=False)
    logger.info("\n✓ Saved cca_denoised_results.csv")
    logger.info("✓ Saved cca_denoised_summary.csv")

    # ── markdown report ─────────────────────────────────────────────────────────
    a_cv = next((r["best_cv_score"] for r in summary if r["experiment"] == "A_pca"), 0)
    lines = [
        "# sPCA Denoised CCA Comparison Report",
        f"\n**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"\n**Baseline (A_pca) CV**: {a_cv:.4f}\n",
        "## Summary\n",
        "| Experiment | Description | Best n_comp | Best CV | ΔCV vs A | Best R² | Target |",
        "|------------|-------------|-------------|---------|----------|---------|--------|",
    ]
    desc_map = {
        "A_pca":       "普通 PCA (baseline)",
        "B_spca_vol":  "sPCA, Y=vol (无降噪)",
        "D_k1":        "sPCA, Y降噪 k=1",
        "D_k3":        "sPCA, Y降噪 k=3",
        "D_k5":        "sPCA, Y降噪 k=5",
        "E_top50":     "sPCA+阈值 top-50",
        "E_top100":    "sPCA+阈值 top-100",
        "E_top200":    "sPCA+阈值 top-200",
        "E_top300":    "sPCA+阈值 top-300",
        "F_k3_top100": "sPCA+Y降噪k=3+top-100",
    }
    for r in summary:
        delta = r["best_cv_score"] - a_cv
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| {r['experiment']} | {desc_map.get(r['experiment'],'')} | "
            f"{r['best_n_components']} | {r['best_cv_score']:.4f} | "
            f"{sign}{delta:.4f} | {r['best_r2']:.4f} | {r['best_r2_target']} |"
        )
    lines += [
        "",
        "## CV by n_components\n",
    ]
    for exp_label in [r["experiment"] for r in summary]:
        rows = df_all[df_all["experiment"] == exp_label].sort_values("n_components")
        if rows.empty:
            continue
        lines += [
            f"### {exp_label}\n",
            "| n_comp | CV mean | CV std | Full corr |",
            "|--------|---------|--------|-----------|",
        ]
        for _, rw in rows.iterrows():
            lines.append(
                f"| {int(rw['n_components'])} | {rw['cv_mean']:.4f} | "
                f"{rw['cv_std']:.4f} | {rw['full_avg_corr']:.4f} |"
            )
        lines.append("")

    # best experiment
    if summary:
        best = max(summary, key=lambda r: r["best_cv_score"])
        lines += [
            "## Key Finding\n",
            f"- **Best**: {best['experiment']} (CV={best['best_cv_score']:.4f}, "
            f"ΔCV vs A = {best['best_cv_score']-a_cv:+.4f})",
            f"- Best R² target (consistent): {best['best_r2_target']}",
        ]

    (OUT / "cca_denoised_report.md").write_text("\n".join(lines))
    logger.info("✓ Saved cca_denoised_report.md")

    logger.info("\n" + "=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("=" * 70)
    for r in summary:
        delta = r["best_cv_score"] - a_cv
        logger.info(f"  {r['experiment']:20s}  cv={r['best_cv_score']:.4f}  "
                    f"Δ={delta:+.4f}  R²={r['best_r2']:.4f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
