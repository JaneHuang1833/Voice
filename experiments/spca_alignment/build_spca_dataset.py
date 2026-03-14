#!/usr/bin/env python3
"""
sPCA Dataset Builder (Experiment 0312_sPCA)

Algorithm (from plan.md §Algorithm):
  1. Standardize X: T × 1024 embedding matrix, zero-mean unit-variance per column → X̃
  2. Compute scaling weights: for each i=1..1024, OLS y = ν_i + γ_i * X̃_i + ε
     → γ̂_i = (X̃_i · y) / (T-1)  (correlation coefficient when y also standardized)
  3. Scaled PCA: W = X̃ · diag(γ̂), PCA on W → top r PCs

Experiments:
  B: target = volatility_post_5d  → dataset_X_spca_vol.csv
  C: target = mean |γ̂| across all Y columns → dataset_X_spca_all.csv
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
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('build_spca_dataset.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
E_DRIVE    = Path("/mnt/e/sp500_emotions")
SOURCE_Y   = Path("/home/ivyhuang/project/earningscall_full/experiment"
                  "/0305_pca_returns_extended/dataset_Y.csv")
OUTPUT_DIR = Path("/home/ivyhuang/project/earningscall_full/experiment/0312_sPCA")
N_COMPONENTS = 8


# ── Helper: load one meeting's averaged embedding ─────────────────────────────
def load_meeting_embedding(ticker: str, year: str, quarter: str):
    """Return 1024-dim mean embedding for a meeting, or None if unavailable."""
    period = f"{year}{quarter}"
    csv_path = E_DRIVE / ticker / period / f"{ticker}_{period}_a_segments.csv"
    if not csv_path.exists():
        return None
    try:
        df = pd.read_csv(csv_path)
        emb_cols = [c for c in df.columns if c.startswith("Embedding_")]
        if not emb_cols:
            return None
        return df[emb_cols].values.mean(axis=0)      # shape: (1024,)
    except Exception as e:
        logger.warning(f"Error loading {ticker} {period}: {e}")
        return None


# ── Step 1: collect all embeddings ────────────────────────────────────────────
def collect_embeddings(df_Y: pd.DataFrame):
    """Load embeddings for every meeting in df_Y; return (embeddings_matrix, valid_ids)."""
    embeddings, ids = [], []
    skipped = 0

    for i, row in enumerate(df_Y.itertuples(index=False)):
        mid = row.meeting_id
        parts = mid.split("_")
        ticker  = "_".join(parts[:-1])
        period  = parts[-1]
        year    = period[:4]
        quarter = period[4:]

        emb = load_meeting_embedding(ticker, year, quarter)
        if emb is not None:
            embeddings.append(emb)
            ids.append(mid)
        else:
            skipped += 1

        if (i + 1) % 500 == 0:
            logger.info(f"  progress {i+1}/{len(df_Y)}: "
                        f"{len(embeddings)} collected, {skipped} skipped")

    logger.info(f"Done: {len(embeddings)} embeddings, {skipped} skipped")
    return np.array(embeddings, dtype=np.float32), ids


# ── Step 2: compute sPCA weights ──────────────────────────────────────────────
def compute_spca_weights_single(X_std: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Vectorized OLS: γ̂_i = (X̃_i · ỹ) / (T-1)
    X_std: (T, 1024), already zero-mean unit-variance
    y    : (T,), will be standardized inside
    Returns γ̂ of shape (1024,)
    """
    T = X_std.shape[0]
    y_std = (y - y.mean()) / (y.std() + 1e-10)     # standardize y
    # matrix multiply: X_std.T @ y_std gives (1024,) vector
    gamma = (X_std.T @ y_std) / (T - 1)            # shape: (1024,)
    return gamma


def compute_spca_weights_all_y(X_std: np.ndarray, Y_mat: np.ndarray) -> np.ndarray:
    """
    For each Y column compute |γ̂|; return column-wise mean → (1024,).
    Y_mat: (T, n_y)
    """
    T = X_std.shape[0]
    # standardize each Y column
    Y_std = (Y_mat - Y_mat.mean(axis=0)) / (Y_mat.std(axis=0) + 1e-10)
    # X_std.T @ Y_std → (1024, n_y)
    gammas = (X_std.T @ Y_std) / (T - 1)           # (1024, n_y)
    gamma_mean_abs = np.abs(gammas).mean(axis=1)    # (1024,)
    return gamma_mean_abs


# ── Step 3: build sPCA features ───────────────────────────────────────────────
def build_spca_features(X_std: np.ndarray, gamma: np.ndarray,
                        n_components: int = N_COMPONENTS) -> np.ndarray:
    """
    W = X̃ · diag(γ̂), PCA on W → n_components PCs.
    Returns (T, n_components).
    """
    W = X_std * gamma[np.newaxis, :]    # (T, 1024), column-wise scaling
    # center W (PCA expects centered data; sklearn does it internally, but be explicit)
    W = W - W.mean(axis=0)
    pca = PCA(n_components=n_components, random_state=42)
    features = pca.fit_transform(W)

    ev = pca.explained_variance_ratio_
    logger.info(f"  sPCA explained variance: "
                f"{[f'{v*100:.2f}%' for v in ev]} "
                f"(cumulative: {np.cumsum(ev)[-1]*100:.2f}%)")
    return features


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    logger.info("=" * 70)
    logger.info("sPCA Dataset Builder — Experiment 0312_sPCA")
    logger.info("=" * 70)

    # --- load Y ---
    logger.info(f"\nLoading Y dataset: {SOURCE_Y}")
    df_Y_full = pd.read_csv(SOURCE_Y)
    logger.info(f"Y shape: {df_Y_full.shape}")

    # --- collect embeddings from E drive ---
    logger.info("\n[Step 1] Collecting embeddings from E drive...")
    emb_matrix, valid_ids = collect_embeddings(df_Y_full)
    logger.info(f"Embeddings matrix: {emb_matrix.shape}")

    # save raw embeddings
    emb_df = pd.DataFrame(
        emb_matrix,
        columns=[f"Embedding_{i+1}" for i in range(emb_matrix.shape[1])]
    )
    emb_df.insert(0, "meeting_id", valid_ids)
    emb_df.to_csv(OUTPUT_DIR / "embeddings_1024.csv", index=False)
    logger.info(f"✓ Saved embeddings_1024.csv ({emb_df.shape})")

    # --- align Y to valid meetings ---
    df_Y = df_Y_full[df_Y_full["meeting_id"].isin(valid_ids)].copy()
    df_Y = df_Y.set_index("meeting_id").loc[valid_ids].reset_index()
    assert (df_Y["meeting_id"].values == np.array(valid_ids)).all(), "Alignment error!"
    logger.info(f"Aligned Y shape: {df_Y.shape}")

    # save aligned Y
    df_Y.to_csv(OUTPUT_DIR / "dataset_Y.csv", index=False)
    logger.info("✓ Saved dataset_Y.csv")

    # --- standardize X ---
    logger.info("\n[Step 2] Standardizing embeddings...")
    scaler = StandardScaler()
    X_std = scaler.fit_transform(emb_matrix.astype(np.float64))   # (T, 1024)
    logger.info(f"X_std shape: {X_std.shape}")

    Y_mat = df_Y.drop(columns=["meeting_id"]).values.astype(np.float64)
    y_cols = [c for c in df_Y.columns if c != "meeting_id"]

    # ── Experiment B: single target = volatility_post_5d ──────────────────────
    logger.info("\n[Step 3-B] Computing sPCA weights for volatility_post_5d...")
    if "volatility_post_5d" not in y_cols:
        raise ValueError("volatility_post_5d not found in Y dataset!")
    vol_idx = y_cols.index("volatility_post_5d")
    y_vol   = Y_mat[:, vol_idx]

    gamma_vol = compute_spca_weights_single(X_std, y_vol)
    logger.info(f"  |γ̂| stats: mean={np.abs(gamma_vol).mean():.4f}, "
                f"max={np.abs(gamma_vol).max():.4f}, "
                f"top-5 dims={np.argsort(np.abs(gamma_vol))[-5:][::-1].tolist()}")

    # save weights
    pd.DataFrame({"dim": np.arange(1, 1025), "gamma": gamma_vol}).to_csv(
        OUTPUT_DIR / "spca_weights_vol.csv", index=False)
    logger.info("✓ Saved spca_weights_vol.csv")

    # build sPCA features
    logger.info("  Building sPCA features (B)...")
    spca_vol = build_spca_features(X_std, gamma_vol)

    df_B = pd.DataFrame(spca_vol, columns=[f"spca_{i+1}" for i in range(N_COMPONENTS)])
    df_B.insert(0, "meeting_id", valid_ids)
    df_B.to_csv(OUTPUT_DIR / "dataset_X_spca_vol.csv", index=False)
    logger.info(f"✓ Saved dataset_X_spca_vol.csv {df_B.shape}")

    # ── Experiment C: all Y columns, mean |γ̂| ─────────────────────────────────
    logger.info("\n[Step 3-C] Computing sPCA weights across all Y columns...")
    gamma_all = compute_spca_weights_all_y(X_std, Y_mat)
    logger.info(f"  mean|γ̂| stats: mean={gamma_all.mean():.4f}, "
                f"max={gamma_all.max():.4f}, "
                f"top-5 dims={np.argsort(gamma_all)[-5:][::-1].tolist()}")

    # save weights
    pd.DataFrame({"dim": np.arange(1, 1025), "gamma_mean_abs": gamma_all}).to_csv(
        OUTPUT_DIR / "spca_weights_all.csv", index=False)
    logger.info("✓ Saved spca_weights_all.csv")

    # build sPCA features
    logger.info("  Building sPCA features (C)...")
    spca_all = build_spca_features(X_std, gamma_all)

    df_C = pd.DataFrame(spca_all, columns=[f"spca_{i+1}" for i in range(N_COMPONENTS)])
    df_C.insert(0, "meeting_id", valid_ids)
    df_C.to_csv(OUTPUT_DIR / "dataset_X_spca_all.csv", index=False)
    logger.info(f"✓ Saved dataset_X_spca_all.csv {df_C.shape}")

    # ── Summary ────────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 70)
    logger.info("Build complete. Output files in experiment/0312_sPCA/:")
    logger.info(f"  embeddings_1024.csv   — {emb_df.shape[0]} meetings × 1024 dims")
    logger.info(f"  dataset_Y.csv         — {df_Y.shape[0]} meetings × {df_Y.shape[1]-1} targets")
    logger.info(f"  dataset_X_spca_vol.csv— {df_B.shape[0]} meetings × {N_COMPONENTS} sPCA(B) features")
    logger.info(f"  dataset_X_spca_all.csv— {df_C.shape[0]} meetings × {N_COMPONENTS} sPCA(C) features")
    logger.info(f"  spca_weights_vol.csv  — 1024 γ̂ (volatility_post_5d)")
    logger.info(f"  spca_weights_all.csv  — 1024 mean|γ̂| (all Y)")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
