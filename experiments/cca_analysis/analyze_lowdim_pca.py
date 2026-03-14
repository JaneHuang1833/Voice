#!/usr/bin/env python3
"""
Low-dim acoustic features vs PCA analysis.
Steps: correlation, OLS/Lasso/Ridge regression, PC semantic profiles, fusion construction.
"""

import os
import shutil
import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression, LassoCV, RidgeCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

BASE = "/home/ivyhuang/project/earningscall_full/experiment"
LOWDIM_PATH = f"{BASE}/0310_lowdim_PCA/dataset_lowdim_X.csv"
PCA_PATH    = f"{BASE}/0305_pca_returns_extended/dataset_X.csv"
EMO_PATH    = f"{BASE}/0305_emotion_returns/dataset_X.csv"
EMO_OLS_PATH = f"{BASE}/0310_3emopro_PCA/regression_ols.csv"
Y_SRC       = f"{BASE}/0305_emotion_returns/dataset_Y.csv"
OUT_PATH    = f"{BASE}/0310_lowdim_PCA"

os.makedirs(OUT_PATH, exist_ok=True)


# ─── Step 1: Load & align ────────────────────────────────────────────────────

print("=" * 70)
print("Step 1: Loading data")
print("=" * 70)

lowdim_X = pd.read_csv(LOWDIM_PATH)
pca_X    = pd.read_csv(PCA_PATH)
emo_X    = pd.read_csv(EMO_PATH)

print(f"Low-dim X shape: {lowdim_X.shape}")
print(f"PCA X shape:     {pca_X.shape}")
print(f"Emotion X shape: {emo_X.shape}")

merged = lowdim_X.merge(pca_X, on="meeting_id")
print(f"Merged (lowdim+PCA): {merged.shape}")

lowdim_cols = [c for c in lowdim_X.columns if c != "meeting_id"]
pca_cols    = [c for c in pca_X.columns if c != "meeting_id"]
emo_cols    = [c for c in emo_X.columns if c != "meeting_id"]

# Drop rows with any NaN in lowdim features
before = len(merged)
merged = merged.dropna(subset=lowdim_cols)
print(f"After dropping NaN rows: {len(merged)} (dropped {before - len(merged)})")

LOWDIM = merged[lowdim_cols].values
PCA    = merged[pca_cols].values

scaler_lowdim = StandardScaler()
scaler_pca    = StandardScaler()
LOWDIM_s = scaler_lowdim.fit_transform(LOWDIM)
PCA_s    = scaler_pca.fit_transform(PCA)

print(f"\nLow-dim features ({len(lowdim_cols)}): {lowdim_cols}")
print(f"PCA features ({len(pca_cols)}): {pca_cols}")


# ─── Step 2: Pearson correlation matrix (20 × 8) ─────────────────────────────

print("\n" + "=" * 70)
print("Step 2: Pearson correlation analysis")
print("=" * 70)

corr_mat = np.zeros((len(lowdim_cols), len(pca_cols)))
pval_mat = np.zeros((len(lowdim_cols), len(pca_cols)))

for i, lc in enumerate(lowdim_cols):
    for j, pc in enumerate(pca_cols):
        r, p = pearsonr(merged[lc], merged[pc])
        corr_mat[i, j] = r
        pval_mat[i, j] = p

corr_df = pd.DataFrame(corr_mat, index=lowdim_cols, columns=pca_cols)
pval_df = pd.DataFrame(pval_mat, index=lowdim_cols, columns=pca_cols)

corr_df.to_csv(f"{OUT_PATH}/correlation_matrix.csv")
pval_df.to_csv(f"{OUT_PATH}/correlation_pvalues.csv")
print("✓ Saved correlation_matrix.csv and correlation_pvalues.csv")

for pc in pca_cols:
    top = corr_df[pc].abs().nlargest(3)
    print(f"\n{pc} top correlations:")
    for feat, val in top.items():
        p = pval_df.loc[feat, pc]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {feat}: r={corr_df.loc[feat, pc]:.4f} {sig}")


# ─── Step 3: Regression (OLS / Lasso / Ridge) per PC ────────────────────────

print("\n" + "=" * 70)
print("Step 3: Regression analysis per PC")
print("=" * 70)

# Load emotion OLS R² for comparison
emo_ols_df = pd.read_csv(EMO_OLS_PATH).set_index("pc")
emo_r2 = {pc: emo_ols_df.loc[pc, "r2"] if pc in emo_ols_df.index else None for pc in pca_cols}

ols_rows, lasso_rows, ridge_rows = [], [], []
fitted_models = {}

for j, pc in enumerate(pca_cols):
    y = PCA_s[:, j]

    # OLS
    ols = LinearRegression()
    ols.fit(LOWDIM_s, y)
    y_hat_ols = ols.predict(LOWDIM_s)
    r2_ols = 1 - np.sum((y - y_hat_ols)**2) / np.sum((y - np.mean(y))**2)
    ols_row = {"pc": pc, "r2": r2_ols}
    for i, lc in enumerate(lowdim_cols):
        ols_row[lc] = ols.coef_[i]
    ols_rows.append(ols_row)

    # Lasso
    lasso = LassoCV(cv=5, max_iter=5000, random_state=42)
    lasso.fit(LOWDIM_s, y)
    y_hat_lasso = lasso.predict(LOWDIM_s)
    r2_lasso = 1 - np.sum((y - y_hat_lasso)**2) / np.sum((y - np.mean(y))**2)
    nonzero = [lc for i, lc in enumerate(lowdim_cols) if lasso.coef_[i] != 0]
    lasso_row = {"pc": pc, "alpha": lasso.alpha_, "r2": r2_lasso,
                 "n_nonzero": len(nonzero), "nonzero_features": "|".join(nonzero)}
    for i, lc in enumerate(lowdim_cols):
        lasso_row[lc] = lasso.coef_[i]
    lasso_rows.append(lasso_row)

    # Ridge
    alphas = np.logspace(-3, 4, 50)
    ridge = RidgeCV(alphas=alphas, cv=5)
    ridge.fit(LOWDIM_s, y)
    y_hat_ridge = ridge.predict(LOWDIM_s)
    r2_ridge = 1 - np.sum((y - y_hat_ridge)**2) / np.sum((y - np.mean(y))**2)
    ridge_row = {"pc": pc, "alpha": ridge.alpha_, "r2": r2_ridge}
    for i, lc in enumerate(lowdim_cols):
        ridge_row[lc] = ridge.coef_[i]
    ridge_rows.append(ridge_row)

    best_r2 = max(r2_ols, r2_lasso, r2_ridge)
    if best_r2 == r2_ols:
        best_name, y_hat_best = "ols", y_hat_ols
    elif best_r2 == r2_lasso:
        best_name, y_hat_best = "lasso", y_hat_lasso
    else:
        best_name, y_hat_best = "ridge", y_hat_ridge

    fitted_models[pc] = {"best": best_name, "y_hat": y_hat_best,
                         "r2_ols": r2_ols, "r2_lasso": r2_lasso, "r2_ridge": r2_ridge,
                         "lasso_nonzero": nonzero}

    emo_r2_str = f"{emo_r2[pc]:.4f}" if emo_r2[pc] is not None else "N/A"
    print(f"{pc}: OLS R²={r2_ols:.4f} (emo={emo_r2_str}), "
          f"Lasso R²={r2_lasso:.4f} (α={lasso.alpha_:.4f}, nz={len(nonzero)}), "
          f"Ridge R²={r2_ridge:.4f} → best={best_name}")

pd.DataFrame(ols_rows).to_csv(f"{OUT_PATH}/regression_ols.csv", index=False)
pd.DataFrame(lasso_rows).to_csv(f"{OUT_PATH}/regression_lasso.csv", index=False)
pd.DataFrame(ridge_rows).to_csv(f"{OUT_PATH}/regression_ridge.csv", index=False)

summary_rows = [{"pc": pc,
                 "r2_ols": fitted_models[pc]["r2_ols"],
                 "r2_lasso": fitted_models[pc]["r2_lasso"],
                 "r2_ridge": fitted_models[pc]["r2_ridge"],
                 "best_method": fitted_models[pc]["best"],
                 "emo_r2_ols": emo_r2[pc]}
                for pc in pca_cols]
pd.DataFrame(summary_rows).to_csv(f"{OUT_PATH}/regression_summary.csv", index=False)
print("\n✓ Saved regression_ols/lasso/ridge/summary.csv")


# ─── Step 4: PC semantic profiles ────────────────────────────────────────────

print("\n" + "=" * 70)
print("Step 4: PC semantic profiles (low-dim)")
print("=" * 70)

ols_df = pd.DataFrame(ols_rows).set_index("pc")

lines = ["# PC Semantic Profiles — Low-dim Acoustic Features\n\n",
         f"Generated: 2026-03-10\n\n",
         "Based on OLS regression of 20 low-dim acoustic features onto each PCA component.\n\n",
         "## R² Comparison: Low-dim vs Emotion Features\n\n",
         "| PC | Low-dim OLS R² | Emotion OLS R² |\n",
         "|----|--------------|--------------|\n"]

for pc in pca_cols:
    ld_r2 = fitted_models[pc]["r2_ols"]
    em_r2 = emo_r2[pc] if emo_r2[pc] is not None else float("nan")
    lines.append(f"| {pc} | {ld_r2:.4f} | {em_r2:.4f} |\n")

lines.append("\n")

for pc in pca_cols:
    r2 = fitted_models[pc]["r2_ols"]
    coefs = ols_df.loc[pc, lowdim_cols].astype(float)
    top3_coef = coefs.abs().nlargest(3)
    top3_corr = corr_df[pc].abs().nlargest(3)

    lines.append(f"## {pc}  (OLS R² = {r2:.4f})\n\n")
    lines.append("**Top regression coefficients (standardized):**\n\n")
    for feat in top3_coef.index:
        lines.append(f"- {feat}: coef={coefs[feat]:.4f}, r={corr_df.loc[feat, pc]:.4f}\n")
    lines.append("\n**Top Pearson correlations:**\n\n")
    for feat in top3_corr.index:
        p = pval_df.loc[feat, pc]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        lines.append(f"- {feat}: r={corr_df.loc[feat, pc]:.4f} {sig}\n")
    lines.append("\n")

with open(f"{OUT_PATH}/pc_semantic_profiles_lowdim.md", "w") as f:
    f.writelines(lines)
print("✓ Saved pc_semantic_profiles_lowdim.md")


# ─── Step 5: Fusion feature construction ─────────────────────────────────────

print("\n" + "=" * 70)
print("Step 5: Building fusion feature sets D, E, F")
print("=" * 70)

meeting_ids_series = merged["meeting_id"]

# Residuals: pca_k - OLS prediction (in standardized space)
residual_pca_s = np.zeros_like(PCA_s)
for j, pc in enumerate(pca_cols):
    residual_pca_s[:, j] = PCA_s[:, j] - fitted_models[pc]["y_hat"]

# Back to original scale (mean=0 residuals, scale by pca std)
residual_pca = residual_pca_s * scaler_pca.scale_

# fusion_D: 20 low-dim features + 8 residual PCA (28 dims)
fusion_D = pd.DataFrame({"meeting_id": meeting_ids_series.values})
for i, lc in enumerate(lowdim_cols):
    fusion_D[lc] = LOWDIM[:, i]
for j, pc in enumerate(pca_cols):
    fusion_D[f"residual_{pc}"] = residual_pca[:, j]
fusion_D.to_csv(f"{OUT_PATH}/fusion_D_dataset_X.csv", index=False)
print(f"✓ fusion_D: {fusion_D.shape[1]-1} features (20 low-dim + 8 residual PCA)")

# fusion_E: 18 emotion + 20 low-dim + 8 residual PCA (46 dims)
# Align emotion features to the same meeting_ids as merged
emo_aligned = emo_X.set_index("meeting_id").reindex(meeting_ids_series.values)
fusion_E = pd.DataFrame({"meeting_id": meeting_ids_series.values})
for ec in emo_cols:
    fusion_E[ec] = emo_aligned[ec].values
for i, lc in enumerate(lowdim_cols):
    fusion_E[lc] = LOWDIM[:, i]
for j, pc in enumerate(pca_cols):
    fusion_E[f"residual_{pc}"] = residual_pca[:, j]
# Drop rows where emotion features are NaN
before_e = len(fusion_E)
fusion_E = fusion_E.dropna()
print(f"  fusion_E: dropped {before_e - len(fusion_E)} rows with NaN emotion features")
fusion_E.to_csv(f"{OUT_PATH}/fusion_E_dataset_X.csv", index=False)
print(f"✓ fusion_E: {fusion_E.shape[1]-1} features (18 emo + 20 low-dim + 8 residual PCA), {len(fusion_E)} rows")

# fusion_F: Lasso-selected low-dim features + 8 residual PCA
lasso_selected = set()
for pc in pca_cols:
    lasso_selected.update(fitted_models[pc]["lasso_nonzero"])
lasso_selected = sorted(lasso_selected)
print(f"\nLasso-selected low-dim features ({len(lasso_selected)}): {lasso_selected}")

fusion_F = pd.DataFrame({"meeting_id": meeting_ids_series.values})
for lc in lasso_selected:
    fusion_F[lc] = merged[lc].values
for j, pc in enumerate(pca_cols):
    fusion_F[f"residual_{pc}"] = residual_pca[:, j]
fusion_F.to_csv(f"{OUT_PATH}/fusion_F_dataset_X.csv", index=False)
print(f"✓ fusion_F: {fusion_F.shape[1]-1} features ({len(lasso_selected)} Lasso low-dim + 8 residual PCA)")

# Copy Y dataset
shutil.copy(Y_SRC, f"{OUT_PATH}/dataset_Y.csv")
print(f"\n✓ Copied dataset_Y.csv to {OUT_PATH}/")

print("\n" + "=" * 70)
print("analyze_lowdim_pca.py COMPLETE")
print("=" * 70)
