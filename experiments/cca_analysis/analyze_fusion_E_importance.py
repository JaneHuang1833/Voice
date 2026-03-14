#!/usr/bin/env python3
"""
fusion_E feature importance analysis.
- X loadings: absolute weight ranking, grouped by feature type
- Y loadings: which market outcomes are most linked
- Correlation between each X feature and the canonical variate
- Grouped contribution: emotion vs low-dim vs residual PCA
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

BASE = "/home/ivyhuang/project/earningscall_full/experiment/0310_lowdim_PCA"

X_loadings = pd.read_csv(f"{BASE}/cca_fusion_E/cca_X_loadings.csv", index_col=0)
Y_loadings = pd.read_csv(f"{BASE}/cca_fusion_E/cca_Y_loadings.csv", index_col=0)
pred_metrics = pd.read_csv(f"{BASE}/cca_fusion_E/cca_prediction_metrics.csv")
X_df = pd.read_csv(f"{BASE}/fusion_E_dataset_X.csv")
Y_df = pd.read_csv(f"{BASE}/dataset_Y.csv")

# Align
merged = X_df.merge(Y_df, on="meeting_id").dropna()
X_cols = [c for c in X_df.columns if c != "meeting_id"]
Y_cols = [c for c in Y_df.columns if c != "meeting_id"]

X_s = StandardScaler().fit_transform(merged[X_cols].values)
Y_s = StandardScaler().fit_transform(merged[Y_cols].values)

w = X_loadings["Component_1"].values  # (46,)
X_variate = X_s @ w                   # canonical variate scores

# ─── 1. X feature importance: absolute loading ───────────────────────────────
print("=" * 70)
print("X FEATURE IMPORTANCE (|loading| on Component 1)")
print("=" * 70)

imp = X_loadings["Component_1"].abs().sort_values(ascending=False)
print(f"\nTop 20 features:")
for feat, val in imp.head(20).items():
    sign = "+" if X_loadings.loc[feat, "Component_1"] > 0 else "-"
    print(f"  {sign}{val:.4f}  {feat}")

# ─── 2. Grouped contribution ─────────────────────────────────────────────────
print("\n" + "=" * 70)
print("GROUPED CONTRIBUTION (sum of |loading|)")
print("=" * 70)

emo_feats     = [c for c in X_cols if not c.startswith("residual_") and
                 not any(c.startswith(p) for p in [
                     "zero_crossings","frame_energy","acf","word_counts",
                     "vowel_counts","complex_word","spectral","loudness","sharpness","mfcc"])]
lowdim_feats  = [c for c in X_cols if any(c.startswith(p) for p in [
                     "zero_crossings","frame_energy","acf","word_counts",
                     "vowel_counts","complex_word","spectral","loudness","sharpness","mfcc"])]
residual_feats = [c for c in X_cols if c.startswith("residual_")]

groups = {"Emotion (18)": emo_feats, "Low-dim acoustic (20)": lowdim_feats,
          "Residual PCA (8)": residual_feats}

total_abs = imp.sum()
for gname, gfeats in groups.items():
    gsum = X_loadings.loc[gfeats, "Component_1"].abs().sum()
    pct = gsum / total_abs * 100
    top1 = X_loadings.loc[gfeats, "Component_1"].abs().idxmax()
    top1_val = X_loadings.loc[top1, "Component_1"]
    print(f"  {gname}: sum|w|={gsum:.4f} ({pct:.1f}%)  top={top1} ({top1_val:+.4f})")

# ─── 3. Correlation of each feature with canonical variate ───────────────────
print("\n" + "=" * 70)
print("STRUCTURE COEFFICIENTS (r between feature and canonical variate)")
print("=" * 70)

struct_rows = []
for i, feat in enumerate(X_cols):
    r, p = pearsonr(X_s[:, i], X_variate)
    struct_rows.append({"feature": feat, "r": r, "abs_r": abs(r), "p": p})

struct_df = pd.DataFrame(struct_rows).sort_values("abs_r", ascending=False)
struct_df.to_csv(f"{BASE}/cca_fusion_E/feature_structure_coefficients.csv", index=False)

print(f"\nTop 20 by |r|:")
for _, row in struct_df.head(20).iterrows():
    sig = "***" if row["p"] < 0.001 else "**" if row["p"] < 0.01 else "*" if row["p"] < 0.05 else "ns"
    print(f"  r={row['r']:+.4f} {sig}  {row['feature']}")

print("\nGrouped structure coefficients (mean |r|):")
for gname, gfeats in groups.items():
    sub = struct_df[struct_df["feature"].isin(gfeats)]
    mean_r = sub["abs_r"].mean()
    top1 = sub.iloc[0]
    print(f"  {gname}: mean|r|={mean_r:.4f}  top={top1['feature']} (r={top1['r']:+.4f})")

# ─── 4. Y loadings ───────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Y LOADINGS (market outcomes linked to Component 1)")
print("=" * 70)

y_imp = Y_loadings["Component_1"].abs().sort_values(ascending=False)
print(f"\nAll Y features ranked:")
for feat, val in y_imp.items():
    sign = "+" if Y_loadings.loc[feat, "Component_1"] > 0 else "-"
    r2 = pred_metrics.set_index("target").loc[feat, "r2"] if feat in pred_metrics["target"].values else float("nan")
    print(f"  {sign}{val:.4f}  {feat}  (R²={r2:.4f})")

# ─── 5. Save summary ─────────────────────────────────────────────────────────
summary_lines = [
    "# fusion_E Feature Importance Analysis\n\n",
    "## Top X Features (by |loading|)\n\n",
]
for feat, val in imp.head(15).items():
    sign = "+" if X_loadings.loc[feat, "Component_1"] > 0 else "-"
    summary_lines.append(f"- {sign}{val:.4f}  {feat}\n")

summary_lines.append("\n## Grouped Contribution\n\n")
for gname, gfeats in groups.items():
    gsum = X_loadings.loc[gfeats, "Component_1"].abs().sum()
    pct = gsum / total_abs * 100
    summary_lines.append(f"- {gname}: {pct:.1f}% of total |loading|\n")

summary_lines.append("\n## Top Y Features (by |loading|)\n\n")
for feat, val in y_imp.head(10).items():
    sign = "+" if Y_loadings.loc[feat, "Component_1"] > 0 else "-"
    summary_lines.append(f"- {sign}{val:.4f}  {feat}\n")

with open(f"{BASE}/cca_fusion_E/feature_importance_summary.md", "w") as f:
    f.writelines(summary_lines)

print(f"\n✓ Saved feature_structure_coefficients.csv")
print(f"✓ Saved feature_importance_summary.md")
