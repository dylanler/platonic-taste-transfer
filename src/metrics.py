"""Statistical and representation-alignment metrics for Platonic Taste Transfer."""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Tuple, Any


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Compute exact unbiased-style centered Linear CKA (Kornblith et al., 2019).

    Uses Gram matrices K_X = X_c X_c^T and K_Y = Y_c Y_c^T (n x n) for O(n^2 d) speed.
    """
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    KX = Xc @ Xc.T
    KY = Yc @ Yc.T
    hsic = float(np.sum(KX * KY))
    norm_x = float(np.linalg.norm(KX, "fro"))
    norm_y = float(np.linalg.norm(KY, "fro"))
    if norm_x == 0.0 or norm_y == 0.0:
        return 0.0
    return hsic / (norm_x * norm_y)


def fit_ridge_dual(X: np.ndarray, Y: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form dual Ridge regression: W = X_c^T (X_c X_c^T + lam I)^-1 Y_c.

    Returns (W, mu_X, mu_Y) where Y_hat = mu_Y + (X - mu_X) @ W.
    """
    mu_X = X.mean(axis=0, keepdims=True)
    mu_Y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_X
    Yc = Y - mu_Y
    n = Xc.shape[0]
    G = Xc @ Xc.T
    G[np.diag_indices(n)] += lam
    alpha = np.linalg.solve(G, Yc)
    W = Xc.T @ alpha
    return W, mu_X.squeeze(0), mu_Y.squeeze(0)


def fit_procrustes_scaled(X: np.ndarray, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Closed-form Orthogonal Procrustes + global scale (Plato's Key / Schönemann 1966).

    Finds W = s * Q (with Q^T Q = I or Q Q^T = I for rectangular d_S x d_T) minimizing ||X_c W - Y_c||_F^2.
    Uses thin SVD on the rank-<=n centered matrices via QR or direct SVD of X_c^T Y_c.
    """
    mu_X = X.mean(axis=0, keepdims=True)
    mu_Y = Y.mean(axis=0, keepdims=True)
    Xc = X - mu_X
    Yc = Y - mu_Y
    # Thin SVD of Xc^T Yc (d_S x d_T) via economical QR on Xc and Yc (n=600 << d)
    Qx, Rx = np.linalg.qr(Xc.T, mode="reduced")  # Qx: (d_S, r), Rx: (r, n)
    Qy, Ry = np.linalg.qr(Yc.T, mode="reduced")  # Qy: (d_T, r), Ry: (r, n)
    M = Rx @ Ry.T  # (r, r)
    U, S_vals, Vt = np.linalg.svd(M, full_matrices=False)
    Q = (Qx @ U) @ (Vt @ Qy.T)  # (d_S, d_T) partial isometry
    denom = float(np.sum(Xc ** 2))
    scale = float(np.sum(S_vals)) / max(denom, 1e-12)
    W = scale * Q
    return W, mu_X.squeeze(0), mu_Y.squeeze(0), scale


def ridge_cv_r2(X: np.ndarray, Y: np.ndarray, lam: float, n_folds: int = 5, seed: int = 42) -> float:
    """5-fold cross-validated R^2 (variance-weighted) for closed-form Ridge map."""
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    ss_res = 0.0
    ss_tot = 0.0
    Y_mean_all = Y.mean(axis=0, keepdims=True)
    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        W, mu_X, mu_Y = fit_ridge_dual(X[tr_idx], Y[tr_idx], lam)
        Y_pred = mu_Y + (X[val_idx] - mu_X) @ W
        ss_res += float(np.sum((Y[val_idx] - Y_pred) ** 2))
        ss_tot += float(np.sum((Y[val_idx] - Y_mean_all) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "n": int(arr.size),
    }


def paired_permutation_pvalue(a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    """Two-sided paired permutation test p-value for mean(a - b) != 0."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if diff.size == 0:
        return 1.0
    obs = abs(float(diff.mean()))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diff.size))
    perm_means = np.abs((signs * diff[None, :]).mean(axis=1))
    return float((np.sum(perm_means >= obs) + 1) / (n_perm + 1))


def unpaired_permutation_pvalue(a: np.ndarray, b: np.ndarray, n_perm: int = 5000, seed: int = 42) -> float:
    """Two-sided unpaired permutation test p-value for mean(a) - mean(b) != 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 1.0
    obs = abs(float(a.mean() - b.mean()))
    combined = np.concatenate([a, b])
    na = a.size
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(combined)
        if abs(float(perm[:na].mean() - perm[na:].mean())) >= obs:
            count += 1
    return float((count + 1) / (n_perm + 1))


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return pearson_r(rx, ry)


def summarize_transfer_subset(
    source_margins: np.ndarray,
    target_base_margins: np.ndarray,
    target_steered_margins: np.ndarray,
    kl_divs: np.ndarray,
    valid_masses: np.ndarray,
    base_valid_masses: np.ndarray,
    correct_signs: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute comprehensive transfer metrics with bootstrap 95% CIs for a subset of items."""
    s_sign = np.where(source_margins >= 0, 1, -1)
    tb_sign = np.where(target_base_margins >= 0, 1, -1)
    ts_sign = np.where(target_steered_margins >= 0, 1, -1)

    disagree_mask = s_sign != tb_sign
    agree_mask = s_sign == tb_sign

    flipped_to_source = (ts_sign[disagree_mask] == s_sign[disagree_mask]).astype(np.float64)
    preserved_agree = (ts_sign[agree_mask] == s_sign[agree_mask]).astype(np.float64)
    steered_agree_all = (ts_sign == s_sign).astype(np.float64)
    base_agree_all = (tb_sign == s_sign).astype(np.float64)

    # Directional margin shift toward Source
    direction_to_source = np.sign(source_margins - target_base_margins)
    margin_shift_toward_source = (target_steered_margins - target_base_margins) * direction_to_source

    # Absolute margin distance reduction
    mae_base = float(np.mean(np.abs(target_base_margins - source_margins)))
    mae_steered = float(np.mean(np.abs(target_steered_margins - source_margins)))

    out: Dict[str, Any] = {
        "n_total": int(len(source_margins)),
        "n_disagree": int(disagree_mask.sum()),
        "n_agree": int(agree_mask.sum()),
        "baseline_agreement": bootstrap_ci(base_agree_all),
        "steered_agreement": bootstrap_ci(steered_agree_all),
        "disagreement_flip_rate": bootstrap_ci(flipped_to_source),
        "agreement_preservation_rate": bootstrap_ci(preserved_agree),
        "directional_margin_shift": bootstrap_ci(margin_shift_toward_source),
        "margin_shift_disagree": bootstrap_ci(margin_shift_toward_source[disagree_mask]),
        "pearson_r_base": pearson_r(source_margins, target_base_margins),
        "pearson_r_steered": pearson_r(source_margins, target_steered_margins),
        "spearman_rho_base": spearman_rho(source_margins, target_base_margins),
        "spearman_rho_steered": spearman_rho(source_margins, target_steered_margins),
        "margin_mae_base": mae_base,
        "margin_mae_steered": mae_steered,
        "kl_divergence": bootstrap_ci(kl_divs),
        "valid_mass_steered": bootstrap_ci(valid_masses),
        "valid_mass_base": bootstrap_ci(base_valid_masses),
        "coherence_ratio": float(np.mean(valid_masses) / max(float(np.mean(base_valid_masses)), 1e-8)),
    }

    if correct_signs is not None:
        valid_c = ~np.isnan(correct_signs)
        if valid_c.any():
            cs = correct_signs[valid_c]
            out["source_accuracy"] = bootstrap_ci((s_sign[valid_c] == cs).astype(np.float64))
            out["target_base_accuracy"] = bootstrap_ci((tb_sign[valid_c] == cs).astype(np.float64))
            out["target_steered_accuracy"] = bootstrap_ci((ts_sign[valid_c] == cs).astype(np.float64))

    return out
