"""Section registration and cross-modal correspondence.

Existing ST--SM tools register the MSI image to the ST image using landmarks or
intensity-based image matching, then bin pixels into spots. LAMINA instead
learns a *soft, partial, knowledge-bridged* correspondence directly between
spot profiles and pixel profiles:

    cost(i,j) = 1 - cos( gene-space(ST_i), gene-space(SM_j) )
                + spatial_mismatch(i,j)

The metabolite->gene bridge comes from the biochemical prior, so registration
is constrained by biology rather than by morphology alone. Unmatched spots and
pixels are allowed through slack rows/columns (partial alignment), which is
essential for consecutive sections with tears or different tissue coverage.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def _center(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X.mean(axis=0)
    return X - mu, mu


def procrustes_2d(source: np.ndarray, target: np.ndarray,
                  allow_scale: bool = True,
                  weights: np.ndarray | None = None) -> dict:
    """Weighted least-squares affine/similarity registration in 2D.

    Returns a dict with ``transform`` callable, ``matrix`` (2x2), ``shift``,
    ``scale`` and ``rmsd``.
    """
    X = np.asarray(source, dtype=float)
    Y = np.asarray(target, dtype=float)
    w = np.ones(len(X)) if weights is None else np.asarray(weights, dtype=float)
    w = w / max(w.sum(), 1e-12)
    Xc, mx = _center(X)
    Yc, my = _center(Y)
    if len(X) == len(Y):
        Sx = Xc.T @ (w[:, None] * Xc)
        Sxy = Xc.T @ (w[:, None] * Yc)
        A = solve(Sx + 1e-10 * np.eye(2), Sxy, assume_a="pos").T  # 2x2
        if allow_scale:
            scale = np.linalg.norm(A, ord="fro") / np.sqrt(2)
        else:
            scale = 1.0
        if scale > 1e-12:
            A = A / scale
    else:
        # Different point counts (typical for ST spots vs MSI pixels):
        # centroid + isotropic scale alignment, rotation fixed to identity.
        A = np.eye(2)
        rx = np.sqrt(np.mean(np.sum(Xc ** 2, axis=1)))
        ry = np.sqrt(np.mean(np.sum(Yc ** 2, axis=1)))
        scale = ry / max(rx, 1e-12) if allow_scale else 1.0
    shift = my - scale * (mx @ A.T)

    def transform(P: np.ndarray) -> np.ndarray:
        return scale * np.asarray(P, dtype=float) @ A.T + shift

    pred = transform(X)
    if len(pred) == len(Y):
        rmsd = float(np.sqrt(np.sum(w[:, None] * (pred - Y) ** 2)))
    else:
        d, _ = cKDTree(Y).query(pred, k=1)
        rmsd = float(np.sqrt(np.mean(d ** 2)))
    return {"matrix": A, "scale": float(scale), "shift": shift,
            "transform": transform, "rmsd": rmsd}


def _tps_kernel(r: np.ndarray) -> np.ndarray:
    # U(r) = r^2 log(r^2); 0 at r=0
    out = np.zeros_like(r)
    nz = r > 1e-12
    out[nz] = r[nz] ** 2 * np.log(r[nz] ** 2)
    return out


def fit_tps(source: np.ndarray, target: np.ndarray, lam: float = 1e-3) -> dict:
    """Fit a regularised thin-plate spline between 2D landmark sets."""
    X = np.asarray(source, dtype=float)
    Y = np.asarray(target, dtype=float)
    n = len(X)
    if n < 3:
        raise ValueError("TPS needs at least 3 landmark pairs")
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    K = _tps_kernel(d)
    P = np.hstack([np.ones((n, 1)), X])
    L = np.zeros((n + 3, n + 3))
    L[:n, :n] = K + lam * np.eye(n)
    L[:n, n:] = P
    L[n:, :n] = P.T
    rhs = np.vstack([Y, np.zeros((3, 2))])
    coef = solve(L + 1e-10 * np.eye(n + 3), rhs, assume_a="sym")
    return {"coef": coef, "source": X, "lam": lam}


def tps_warp(points: np.ndarray, fit: dict) -> np.ndarray:
    """Apply a fitted TPS warp to arbitrary 2D points."""
    P = np.asarray(points, dtype=float)
    src, coef = fit["source"], fit["coef"]
    d = np.sqrt(((P[:, None, :] - src[None, :, :]) ** 2).sum(axis=2))
    K = _tps_kernel(d)
    aug = np.hstack([np.ones((len(P), 1)), P])
    return K @ coef[:len(src)] + aug @ coef[len(src):]


def sinkhorn(cost: np.ndarray, reg: float = 0.05,
             p: np.ndarray | None = None, q: np.ndarray | None = None,
             n_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    """Entropic optimal-transport coupling matrix (rows -> columns).

    Lower ``reg`` gives sharper (more one-to-one) matching. Convergence of the
    marginal violation is checked every 10 iterations.
    """
    C = np.asarray(cost, dtype=float)
    n, m = C.shape
    p = np.full(n, 1.0 / n) if p is None else np.asarray(p, dtype=float)
    q = np.full(m, 1.0 / m) if q is None else np.asarray(q, dtype=float)
    p, q = p / p.sum(), q / q.sum()
    # log-domain stabilisation
    logK = -(C - C.min()) / max(reg, 1e-12)
    f = np.zeros(n)
    g = np.zeros(m)
    for it in range(n_iter):
        f = np.log(p + 1e-300) - np.logaddexp.reduce(logK + g[None, :], axis=1)
        g = np.log(q + 1e-300) - np.logaddexp.reduce(logK + f[:, None], axis=0)
        if it % 10 == 0:
            T = np.exp(logK + f[:, None] + g[None, :])
            if max(np.abs(T.sum(axis=1) - p).max(),
                   np.abs(T.sum(axis=0) - q).max()) < tol:
                break
    return np.exp(logK + f[:, None] + g[None, :])


@dataclass
class SectionAlignment:
    """Result of aligning a ST section to an MSI section."""

    correspondence: pd.DataFrame       # spots x pixels, soft coupling
    coords_st_aligned: pd.DataFrame    # ST coordinates in common frame
    coords_msi_aligned: pd.DataFrame   # warped MSI coordinates in common frame
    tps: dict | None
    affine: dict
    diagnostics: dict


def _standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    X = X - X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    return X / np.where(sd > 1e-12, sd, 1.0)


def align_sections(coords_st: pd.DataFrame, features_st: np.ndarray | pd.DataFrame,
                   coords_msi: pd.DataFrame, features_msi: np.ndarray | pd.DataFrame,
                   bridge: np.ndarray | pd.DataFrame | None = None,
                   w_feature: float = 1.0, w_space: float = 0.35,
                   reg: float = 0.02, n_iter: int = 3,
                   unmatched: float = 0.6, n_landmarks: int = 20,
                   seed: int = 0) -> SectionAlignment:
    """Iteratively align two modalities with feature + spatial soft OT.

    ``bridge`` maps MSI features into the ST feature space; for LAMINA this is
    the metabolite->gene prior operator. If omitted, both feature matrices are
    reduced to ``min(n_genes, n_peaks)`` PCA components before comparison.
    """
    rng = np.random.default_rng(seed)
    Xs = np.asarray(features_st, dtype=float)
    Xm = np.asarray(features_msi, dtype=float)
    if bridge is not None:
        B = np.asarray(bridge, dtype=float)
        if B.shape[1] == Xm.shape[1]:       # metabolite x gene bridge
            Xm = Xm @ B.T
        elif B.shape[0] == Xm.shape[1]:     # gene x metabolite bridge
            Xm = Xm @ B
        else:
            raise ValueError("bridge dimensions do not match the MSI feature space")
    if Xm.shape[1] != Xs.shape[1]:
        from sklearn.decomposition import PCA
        k = min(Xs.shape[1], Xm.shape[1], 20)
        Xs = PCA(n_components=k, random_state=seed).fit_transform(Xs)
        Xm = PCA(n_components=k, random_state=seed).fit_transform(Xm)

    Cs = coords_st[["x", "y"]].to_numpy(dtype=float)
    Cm = coords_msi[["x", "y"]].to_numpy(dtype=float)
    scale = np.median(np.linalg.norm(Cs - Cs.mean(axis=0), axis=1))
    scale = max(scale, 1e-8)

    aff = procrustes_2d(Cm, Cs)
    Cm_cur = aff["transform"](Cm)
    Zs, Zm = _standardize(Xs), _standardize(Xm)

    T = None
    for _ in range(n_iter):
        feat_sim = Zs @ Zm.T / max(Zs.shape[1], 1)          # cosine-like
        d2 = ((Cs[:, None, :] - Cm_cur[None, :, :]) ** 2).sum(axis=2)
        cost = w_feature * (1.0 - feat_sim) + w_space * d2 / (scale ** 2)
        # Partial alignment: slack rows/columns absorb unmatched observations.
        # ``unmatched`` controls how much mass is allowed to fall into slack.
        n, m = len(Cs), len(Cm_cur)
        eta = float(unmatched)
        slack_c = np.full((n, n), 1.0)
        slack_r = np.full((m, m), 1.0)
        aug = np.block([[cost, slack_c], [slack_r, np.zeros((m, n))]])
        p_aug = np.concatenate([np.full(n, (1 - eta) / n), np.full(m, eta / m)])
        q_aug = np.concatenate([np.full(m, (1 - eta) / m), np.full(n, eta / n)])
        Tfull = sinkhorn(aug, reg=reg, p=p_aug, q=q_aug)
        T = Tfull[:n, :m]
        denom = T.sum(axis=1, keepdims=True) + 1e-12
        wts = (T @ Cm_cur) / denom
        good = (T.sum(axis=1) > 1e-6) & np.isfinite(wts).all(axis=1)
        if good.sum() >= 3:
            Cm_cur = aff["transform"](Cm)

    # Build landmarks from highest-confidence correspondences for TPS.
    tps = None
    if T is not None:
        pairs = np.argwhere(T > np.quantile(T[T > 0], 0.98)) if np.any(T > 0) else np.empty((0, 2))
        if len(pairs) >= 3:
            choose = rng.choice(len(pairs), size=min(n_landmarks, len(pairs)), replace=False)
            src = Cm_cur[pairs[choose, 1]]
            tgt = Cs[pairs[choose, 0]]
            if np.linalg.norm(src - src.mean(axis=0)) > 1e-6:
                try:
                    tps = fit_tps(src, tgt, lam=1e-2)
                    Cm_cur = tps_warp(Cm_cur, tps)
                except np.linalg.LinAlgError:  # pragma: no cover
                    tps = None

    # Hard assignment diagnostics on the final coupling.
    row, col = linear_sum_assignment(-T) if T is not None else (np.array([]), np.array([]))
    d = np.linalg.norm(Cs[row] - Cm_cur[col], axis=1) if len(row) else np.array([np.nan])
    diag = {
        "mean_correspondence_distance": float(np.nanmean(d) / scale),
        "median_correspondence_distance": float(np.nanmedian(d) / scale),
        "matched_fraction": float((T.sum(axis=1) > 0.25 / len(Cs)).mean()) if T is not None else 0.0,
        "affine_rmsd": aff["rmsd"] / scale,
        "n_tps_landmarks": 0 if tps is None else len(tps["source"]),
    }
    cs_df = pd.DataFrame(Cs, index=coords_st.index, columns=["x", "y"])
    cm_df = pd.DataFrame(Cm_cur, index=coords_msi.index, columns=["x", "y"])
    Tdf = pd.DataFrame(T, index=coords_st.index, columns=coords_msi.index) if T is not None else None
    return SectionAlignment(Tdf, cs_df, cm_df, tps, aff, diag)


def alignment_metrics(alignment: SectionAlignment) -> dict:
    """Expose alignment diagnostics as a plain dict for benchmarking."""
    return dict(alignment.diagnostics)
