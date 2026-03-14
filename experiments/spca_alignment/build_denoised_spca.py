#!/usr/bin/env python3
"""
sPCA with Denoising — Experiment 0313_sPCA_denoised

Three denoising strategies tested on top of sPCA:

  D (Y denoising):  先对 Y 做 PCA 提取公共因子，用重构 Ŷ 估计 γ̂
                    → 去掉个股特有噪声，γ̂ 更稳定
                    → 测试 k = 1, 3, 5 个 Y 因子

  E (γ̂ thresholding): 用原始 Y (volatility_post_5d) 估计 γ̂，
                       但只保留 |γ̂| 最大的 top-K 维度，其余置 0
                       → 防止噪声维度稀释信号
                       → 测试 K = 50, 100, 200, 300

  F (combined D+E): Y 降噪 (最佳 k) + γ̂ 阈值截断 (最佳 K)

所有数据直接复用 0312_sPCA/embeddings_1024.csv（已读取完毕，无需再访问 E 盘）
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(message)s",
    handlers=[
        logging.FileHandler("build_denoised_spca.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
SRC = Path("/home/ivyhuang/project/earningscall_full/experiment/0312_sPCA")
OUT = Path("/home/ivyhuang/project/earningscall_full/experiment/0313_sPCA_denoised")
N_COMPONENTS = 8

# ── Experiment parameters ──────────────────────────────────────────────────────
Y_FACTOR_KS  = [1, 3, 5]          # Exp D: Y-PCA factors
THRESH_TOPS  = [50, 100, 200, 300] # Exp E: keep top-K dims
VOL_TARGET   = "volatility_post_5d"


# ── sPCA building blocks ───────────────────────────────────────────────────────
def compute_gamma(X_std: np.ndarray, y_or_Y: np.ndarray) -> np.ndarray:
    """
    Vectorized OLS: γ̂_i = (X̃_i · ỹ) / (T−1)
    y_or_Y: (T,) single target  →  returns γ̂ (1024,)
             (T, k) multi-target →  returns mean |γ̂| across columns (1024,)
    """
    T = X_std.shape[0]
    if y_or_Y.ndim == 1:
        y_std = (y_or_Y - y_or_Y.mean()) / (y_or_Y.std() + 1e-10)
        return (X_std.T @ y_std) / (T - 1)          # (1024,)  — signed
    else:
        Y_std = (y_or_Y - y_or_Y.mean(axis=0)) / (y_or_Y.std(axis=0) + 1e-10)
        gammas = (X_std.T @ Y_std) / (T - 1)        # (1024, k)
        return np.abs(gammas).mean(axis=1)           # (1024,)  — unsigned mean


def build_spca(X_std: np.ndarray, gamma: np.ndarray,
               top_k: int = 0, label: str = "") -> np.ndarray:
    """
    W = X̃ · diag(γ̂)  [optionally keep only top-K dims]
    PCA on W → N_COMPONENTS PCs.  Returns (T, N_COMPONENTS).
    """
    g = gamma.copy()
    if top_k > 0:
        thresh = np.sort(np.abs(g))[-top_k]          # keep top-K by |γ|
        g[np.abs(g) < thresh] = 0.0
        logger.info(f"  [{label}] threshold |γ̂| ≥ {thresh:.4f}, "
                    f"nonzero dims = {(g != 0).sum()}")

    W = X_std * g[np.newaxis, :]
    W -= W.mean(axis=0)
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    feats = pca.fit_transform(W)
    cum_var = np.cumsum(pca.explained_variance_ratio_)[-1]
    logger.info(f"  [{label}] sPCA cumvar = {cum_var*100:.2f}%")
    return feats


def save_dataset(feats: np.ndarray, ids: list, name: str):
    df = pd.DataFrame(feats, columns=[f"spca_{i+1}" for i in range(N_COMPONENTS)])
    df.insert(0, "meeting_id", ids)
    df.to_csv(OUT / f"dataset_X_{name}.csv", index=False)
    logger.info(f"  ✓ Saved dataset_X_{name}.csv  {df.shape}")
    return df


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("sPCA Denoised Dataset Builder — Experiment 0313")
    logger.info("=" * 70)

    # ── load pre-computed embeddings (no E-drive access needed) ────────────────
    logger.info(f"\n[Load] Reading embeddings_1024.csv from 0312_sPCA...")
    emb_df = pd.read_csv(SRC / "embeddings_1024.csv")
    ids    = list(emb_df["meeting_id"])
    emb    = emb_df.drop(columns=["meeting_id"]).values.astype(np.float64)
    logger.info(f"  embeddings: {emb.shape}")

    logger.info(f"[Load] Reading dataset_Y.csv from 0312_sPCA...")
    df_Y = pd.read_csv(SRC / "dataset_Y.csv")
    df_Y = df_Y.set_index("meeting_id").loc[ids].reset_index()
    Y_raw = df_Y.drop(columns=["meeting_id"]).values.astype(np.float64)
    y_cols = [c for c in df_Y.columns if c != "meeting_id"]
    logger.info(f"  Y: {Y_raw.shape}")

    # copy aligned Y to output dir
    df_Y.to_csv(OUT / "dataset_Y.csv", index=False)
    logger.info("  ✓ Copied dataset_Y.csv")

    # ── standardize X ──────────────────────────────────────────────────────────
    logger.info("\n[Standardize] X (embeddings)...")
    scaler = StandardScaler()
    X_std = scaler.fit_transform(emb)              # (T, 1024)

    vol_idx = y_cols.index(VOL_TARGET)
    y_vol   = Y_raw[:, vol_idx]

    # ═══════════════════════════════════════════════════════════════════════════
    # Exp D: Y denoising via PCA (k = 1, 3, 5)
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("Exp D: Y denoising (PCA common factors)")
    logger.info("=" * 70)

    Y_std_full = (Y_raw - Y_raw.mean(axis=0)) / (Y_raw.std(axis=0) + 1e-10)

    for k in Y_FACTOR_KS:
        logger.info(f"\n  --- k={k} Y factors ---")
        # PCA on Y → reconstruct using top-k factors
        pca_y = PCA(n_components=k, random_state=42)
        Y_scores   = pca_y.fit_transform(Y_std_full)     # (T, k)  — factor scores
        Y_recon    = pca_y.inverse_transform(Y_scores)   # (T, 21) — denoised Ŷ
        y_ev = pca_y.explained_variance_ratio_
        logger.info(f"  Y PCA k={k}: explained = "
                    f"{[f'{v*100:.1f}%' for v in y_ev]}, "
                    f"cumulative = {np.sum(y_ev)*100:.1f}%")

        # compute γ̂ using denoised Y (multi-column → mean |γ̂|)
        gamma_d = compute_gamma(X_std, Y_recon)
        logger.info(f"  γ̂ mean|·|={gamma_d.mean():.4f}, max={gamma_d.max():.4f}, "
                    f"top-5 dims={np.argsort(gamma_d)[-5:][::-1].tolist()}")

        # save weights
        pd.DataFrame({"dim": range(1, 1025), "gamma": gamma_d}).to_csv(
            OUT / f"spca_weights_D_k{k}.csv", index=False)

        feats = build_spca(X_std, gamma_d, label=f"D_k{k}")
        save_dataset(feats, ids, f"D_k{k}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Exp E: γ̂ hard thresholding (keep top-K dims, Y = vol target)
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info(f"Exp E: γ̂ hard thresholding (Y = {VOL_TARGET})")
    logger.info("=" * 70)

    gamma_vol = compute_gamma(X_std, y_vol)        # signed, single target
    logger.info(f"  base γ̂: mean|·|={np.abs(gamma_vol).mean():.4f}, "
                f"max={np.abs(gamma_vol).max():.4f}")

    for K in THRESH_TOPS:
        logger.info(f"\n  --- top-K={K} dims ---")
        feats = build_spca(X_std, gamma_vol, top_k=K, label=f"E_top{K}")
        save_dataset(feats, ids, f"E_top{K}")

    # ═══════════════════════════════════════════════════════════════════════════
    # Exp F: Y denoising (k=3) + thresholding (top-100)  — combined
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("Exp F: Y denoising (k=3) + γ̂ thresholding (top-100)")
    logger.info("=" * 70)

    pca_y3   = PCA(n_components=3, random_state=42)
    Y_recon3 = pca_y3.inverse_transform(pca_y3.fit_transform(Y_std_full))
    gamma_f  = compute_gamma(X_std, Y_recon3)
    feats_f  = build_spca(X_std, gamma_f, top_k=100, label="F_k3_top100")
    save_dataset(feats_f, ids, "F_k3_top100")

    logger.info("\n" + "=" * 70)
    logger.info("Build complete. Files saved to experiment/0313_sPCA_denoised/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
