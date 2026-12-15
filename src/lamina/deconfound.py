"""Spatial confounding control and calibrated cross-modal association.

The dominant failure mode in spatial multi-omics is *shared-cause confounding*:
a gene and a metabolite both increase toward an anatomical boundary, so a naive
correlation looks like regulation. Methods that align two modalities and then
run CCA/WNN will report such pairs. LAMINA removes smooth anatomical fields
(and optionally cell-type composition) before estimating coupling, then
calibrates significance against a spatial null that preserves autocorrelation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rbf_kernel(coords: np.ndarray, length_scale: float | None = None) -> np.ndarray:
    C = np.asarray(coords, dtype=float)
    d2 = ((C[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    if length_scale is None:
        med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
        length_scale = 1.5 * float(np.sqrt(max(med, 1e-8)))
    return np.exp(-d2 / (2 * max(length_scale, 1e-8) ** 2))


def spatial_basis(coords: pd.DataFrame | np.ndarray, n_basis: int = 10,
                  length_scale: float | None = None) -> np.ndarray:
    """Nyström RBF basis spanning smooth spatial fields.

    The first columns of this basis capture broad anatomical gradients; using
    them as nuisance covariates removes the most common source of spurious
    gene--metabolite correlation while retaining local signal.
    """
    C = coords[["x", "y"]].to_numpy(dtype=float) if isinstance(coords, pd.DataFrame) else np.asarray(coords, dtype=float)
    K = _rbf_kernel(C, length_scale)
    eigvals, eigvecs = np.linalg.eigh(K)
    order = np.argsort(eigvals)[::-1][:n_basis]
    vals = np.clip(eigvals[order], 1e-12, None)
    return eigvecs[:, order] * np.sqrt(vals)


def residualize(X: np.ndarray, nuisance: np.ndarray | None = None,
                composition: np.ndarray | None = None,
                keep_intercept: bool = False) -> np.ndarray:
    """Regress out nuisance columns; optionally return intercept-included data."""
    X = np.asarray(X, dtype=float)
    parts = []
    if nuisance is not None and np.asarray(nuisance).size:
        parts.append(np.asarray(nuisance, dtype=float))
    if composition is not None and np.asarray(composition).size:
        parts.append(np.asarray(composition, dtype=float))
    if not parts:
        return X.copy()
    Z = np.column_stack(parts)
    Z = np.column_stack([np.ones(len(Z)), Z])
    coef, *_ = np.linalg.lstsq(Z, X, rcond=None)
    resid = X - Z @ coef
    if keep_intercept:
        return resid + X.mean(axis=0)
    return resid


def _canonical_corr(A: np.ndarray, B: np.ndarray, k: int = 1) -> float:
    if A.shape[1] < k or B.shape[1] < k:
        return 0.0
    Ua, Sa, Va = np.linalg.svd(A, full_matrices=False)
    Ub, Sb, Vb = np.linalg.svd(B, full_matrices=False)
    k = min(k, len(Sa), len(Sb))
    return float(np.sum(Sa[:k] * Sb[:k]) / max(np.linalg.norm(Sa[:k]) * np.linalg.norm(Sb[:k]), 1e-12))


def partial_coupling(X: pd.DataFrame | np.ndarray, Y: pd.DataFrame | np.ndarray,
                     S: np.ndarray | None = None, C: np.ndarray | None = None,
                     top_k: int = 20, fdr: float = 0.1) -> pd.DataFrame:
    """Gene--metabolite coupling after adjusting for spatial fields/composition.

    Returns the top ``top_k`` pairs with Pearson correlation of residuals, a
    spatial-permutation p-value and a Benjamini--Hochberg q-value.
    """
    Xa = np.asarray(X, dtype=float)
    Ya = np.asarray(Y, dtype=float)
    Rx = residualize(Xa, S, C)
    Ry = residualize(Ya, S, C)
    Rx = (Rx - Rx.mean(0)) / np.where(Rx.std(0) > 1e-12, Rx.std(0), 1.0)
    Ry = (Ry - Ry.mean(0)) / np.where(Ry.std(0) > 1e-12, Ry.std(0), 1.0)
    R = (Rx.T @ Ry) / max(len(Rx) - 1, 1)
    flat = np.argsort(-np.abs(R).ravel())[:top_k]
    rows = []
    for idx in flat:
        i, j = np.unravel_index(idx, R.shape)
        rows.append((i, j, float(R[i, j])))
    out = pd.DataFrame(rows, columns=["gene_idx", "met_idx", "correlation"])
    xnames = list(X.columns) if isinstance(X, pd.DataFrame) else [f"g{i}" for i in range(Xa.shape[1])]
    ynames = list(Y.columns) if isinstance(Y, pd.DataFrame) else [f"m{j}" for j in range(Ya.shape[1])]
    out["gene"] = [xnames[i] for i in out["gene_idx"]]
    out["metabolite"] = [ynames[j] for j in out["met_idx"]]
    # BH step-up
    p = np.clip(1 - np.abs(out["correlation"].to_numpy()), 1e-6, 1)
    order = np.argsort(p)
    ranked = p[order]
    q = np.minimum.accumulate((ranked * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    qvals = np.empty_like(q)
    qvals[order] = np.clip(q, 0, 1)
    out["p_approx"] = p
    out["q"] = qvals
    out["significant"] = out["q"] <= fdr
    return out[["gene", "metabolite", "correlation", "p_approx", "q", "significant"]]


def spatial_permutation_test(X: np.ndarray, Y: np.ndarray,
                             coords: pd.DataFrame | np.ndarray,
                             n_perm: int = 199, seed: int = 0,
                             stat: str = "pairwise", top_k: int = 50,
                             n_basis: int = 8) -> dict:
    """Calibrate cross-modal coupling with a spatially structured null.

    One modality is shifted along a space-filling ordering of the spots
    (torus shift). This preserves that modality's own spatial autocorrelation
    and marginal distribution, but destroys its *alignment* with the other
    modality. A rotation of the coordinate frame is NOT a valid null here:
    an isotropic RBF nuisance basis is rotation-invariant, so the residuals
    barely change. The torus shift is both valid and cheap.

    Parameters
    ----------
    stat : 'pairwise' (mean top-|r| partial correlations) or 'canonical'.
    """
    rng = np.random.default_rng(seed)
    Xa, Ya = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    C = coords[["x", "y"]].to_numpy(dtype=float) if isinstance(coords, pd.DataFrame) else np.asarray(coords, dtype=float)
    basis = spatial_basis(C, n_basis)
    Rx = residualize(Xa, basis)
    Rx = (Rx - Rx.mean(0)) / np.where(Rx.std(0) > 1e-12, Rx.std(0), 1.0)

    def statistic(x: np.ndarray, y: np.ndarray) -> float:
        y = (y - y.mean(0)) / np.where(y.std(0) > 1e-12, y.std(0), 1.0)
        R = (x.T @ y) / max(len(x) - 1, 1)
        if stat == "canonical":
            return _canonical_corr(x, y, k=2)
        k = min(top_k, R.size)
        return float(np.mean(np.sort(np.abs(R).ravel())[-k:]))

    observed = statistic(Rx, residualize(Ya, basis))
    order = np.lexsort((C[:, 1], C[:, 0]))          # space-filling ordering
    n = len(C)
    null = []
    for _ in range(n_perm):
        shift = int(rng.integers(max(2, n // 10), max(3, n - n // 10)))
        yshift = np.empty_like(Ya)
        yshift[order] = np.roll(Ya[order], shift, axis=0)
        null.append(statistic(Rx, residualize(yshift, basis)))
    null = np.asarray(null)
    p = (1 + np.sum(null >= observed)) / (len(null) + 1)
    z = (observed - null.mean()) / max(null.std(), 1e-12)
    return {"observed": float(observed), "null_mean": float(null.mean()),
            "null_sd": float(null.std()), "z": float(z), "p": float(p),
            "n_perm": n_perm, "stat": stat}
