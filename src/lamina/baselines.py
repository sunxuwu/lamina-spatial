"""Published-workflow baselines re-implemented inside LAMINA for fair benchmarking.

These are *algorithmic surrogates*, not the official distributions of the
published packages.  Each follows the steps described in the corresponding
paper and consumes exactly the same inputs, coordinates and priors as LAMINA;
this removes data-handling differences from the comparison.  The surrogate
nature is stated explicitly in the manuscript and in Supplementary Table 6.

* ``nearest``            : no registration; nearest MSI pixel + Pearson r.
* ``magpie_like``        : landmark affine + TPS, KNN reassignment, Pearson
                           gene-peak correlation network (Williams et al.).
* ``hacca_like``         : two-stage geometric alignment + CCA transfer of
                           high-correlated feature pairs (Xu et al.).
* ``spatialmeta_like``   : alignment + reassignment + shared latent space;
                           CCA is used as the deterministic linear surrogate
                           of the CVAE bottleneck (Tian et al.).
* ``lamina_full``        : the proposed method.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.linalg import solve
from sklearn.cross_decomposition import CCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from .registration import align_sections, fit_tps, tps_warp, procrustes_2d
from .model import LaminaModel, map_msi_to_st
from .prior import normalize_prior
from .deconfound import residualize, spatial_basis, partial_coupling
from .niche import find_niches


def _z(A):
    A = np.asarray(A, float)
    return (A - A.mean(0)) / np.maximum(A.std(0), 1e-9)


def _corrmat(A, B):
    A, B = _z(A), _z(B)
    C = (A.T @ B) / max(len(A) - 1, 1)
    return np.abs(np.clip(C, -1, 1))


def _nearest_correspondence(Cs, Cm, st_idx, msi_idx):
    dist, nn = cKDTree(np.asarray(Cm, float)).query(np.asarray(Cs, float), k=1)
    T = np.zeros((len(st_idx), len(msi_idx)))
    T[np.arange(len(st_idx)), nn] = 1.0
    return pd.DataFrame(T, index=st_idx, columns=msi_idx)


def _cca_scores(X, Y, k=4):
    """Coupling derived from a shared canonical latent space."""
    Xz, Yz = _z(X), _z(Y)
    k = max(1, min(k, Xz.shape[1], Yz.shape[1], len(Xz) - 2))
    cca = CCA(n_components=k, scale=False, max_iter=1000)
    A, B = cca.fit_transform(Xz, Yz)
    # Canonical loadings: correlations of each original feature with the
    # canonical variates.  Their outer product maps the shared latent back to
    # a gene x metabolite score matrix (the "high-correlated feature pairs"
    # used by haCCA-style workflows).
    Lx = (Xz.T @ A) / max(len(Xz) - 1, 1)   # signed, genes x k
    Ly = (Yz.T @ B) / max(len(Yz) - 1, 1)   # signed, metabolites x k
    scores = np.abs(Lx @ Ly.T)
    return scores, cca


def _hacca_feature_scores(Xz, Yz, k=6, top_pairs=4000):
    """haCCA-style high-correlated feature-pair CCA, mapped back to the full matrix."""
    corr = _corrmat(Xz, Yz)
    n = min(top_pairs, corr.size)
    flat = np.argpartition(corr.ravel(), -n)[-n:]
    gi = np.unique(np.unravel_index(flat, corr.shape)[0])
    mi = np.unique(np.unravel_index(flat, corr.shape)[1])
    scores, _ = _cca_scores(Xz[:, gi], Yz[:, mi], k=k)
    out = np.zeros((Xz.shape[1], Yz.shape[1]), float)
    out[np.ix_(gi, mi)] = scores
    return out


def _latent_cca_scores(Xz, Yz, k=6, latent=30, seed=0):
    """Linear CVAE surrogate: CCA on truncated latent variables."""
    from sklearn.decomposition import TruncatedSVD
    la = min(latent, Xz.shape[1] - 1, len(Xz) - 2)
    lb = min(latent, Yz.shape[1] - 1, len(Yz) - 2)
    UA = TruncatedSVD(n_components=la, random_state=seed).fit_transform(Xz)
    UB = TruncatedSVD(n_components=lb, random_state=seed).fit_transform(Yz)
    kk = max(1, min(k, la, lb))
    cca = CCA(n_components=kk, scale=False, max_iter=1000)
    U, V = cca.fit_transform(UA, UB)
    Lx = (Xz.T @ U) / max(len(Xz) - 1, 1)
    Ly = (Yz.T @ V) / max(len(Yz) - 1, 1)
    return np.abs(Lx @ Ly.T)


def _cluster_ari(X, Y, coords, truth, n_niches=None, seed=0):
    n_niches = n_niches or int(len(np.unique(np.asarray(truth))))
    Z = np.hstack([_z(X), _z(Y)])
    labs = KMeans(n_clusters=n_niches, n_init=10, random_state=seed).fit_predict(Z)
    return adjusted_rand_score(np.asarray(truth), labs)


def run_baseline(name: str, X: pd.DataFrame, Y: pd.DataFrame,
                 Cs: pd.DataFrame, Cm: pd.DataFrame,
                 prior=None, truth_coupling=None, truth_domains=None,
                 seed: int = 0) -> dict:
    """Run one baseline and return coupling scores plus diagnostics."""
    t0 = time.time()
    Xa, Ya = X.to_numpy(float), Y.to_numpy(float)
    bridge = normalize_prior(prior, "row") if prior is not None else None
    align = None
    if name == "nearest":
        T = _nearest_correspondence(Cs, Cm, X.index, Y.index)
        scores = _corrmat(Xa, map_msi_to_st(Y, T).to_numpy(float))
        ari = np.nan
    elif name == "magpie_like":
        # Landmark affine registration followed by sparse TPS refinement, as in
        # MAGPIE; the nearest-neighbour aggregation reproduces their CCF grid.
        aff = procrustes_2d(Cm.to_numpy(float), Cs.to_numpy(float))
        C_aff = aff["transform"](Cm.to_numpy(float))
        m = min(120, len(Cs))
        anchor = np.random.default_rng(seed).choice(len(Cs), m, replace=False)
        tps = fit_tps(C_aff[anchor], Cs.to_numpy(float)[anchor], lam=1e-3)
        C_tps = tps_warp(C_aff, tps)
        T = _nearest_correspondence(Cs, pd.DataFrame(C_tps, index=Y.index), X.index, Y.index)
        Ys = map_msi_to_st(Y, T).to_numpy(float)
        scores = _corrmat(Xa, Ys)
        ari = (_cluster_ari(Xa, Ys, Cs, truth_domains, seed=seed)
               if truth_domains is not None else np.nan)
        align = {"tps_anchor_rmse": float(np.sqrt(np.mean((tps_warp(C_aff[anchor], tps) - Cs.to_numpy(float)[anchor]) ** 2)))}
    elif name == "hacca_like":
        al = align_sections(Cs, Xa, Cm, Ya, bridge=None, seed=seed)
        Ys = map_msi_to_st(Y, al.correspondence).to_numpy(float)
        scores = _hacca_feature_scores(_z(Xa), _z(Ys), k=6, top_pairs=4000)
        ari = (_cluster_ari(Xa, Ys, Cs, truth_domains, seed=seed)
               if truth_domains is not None else np.nan)
        align = al
    elif name == "spatialmeta_like":
        al = align_sections(Cs, Xa, Cm, Ya, bridge=bridge, seed=seed)
        Ys = map_msi_to_st(Y, al.correspondence).to_numpy(float)
        # CVAE bottleneck surrogate: CCA on truncated latent variables,
        # then reconstruction-based cross-modal association (deterministic).
        scores = _latent_cca_scores(_z(Xa), _z(Ys), k=6, latent=30, seed=seed)
        ari = (_cluster_ari(Xa, Ys, Cs, truth_domains, seed=seed)
               if truth_domains is not None else np.nan)
        align = al
    elif name == "lamina_full":
        al = align_sections(Cs, Xa, Cm, Ya, bridge=bridge, seed=seed)
        Ys = map_msi_to_st(Y, al.correspondence)
        fit = LaminaModel(n_factors=4, lambda_p=1.5, lambda_s=.4,
                          n_basis=8).fit(X, Ys, Cs, prior=prior)
        scores = np.abs(fit.conditional_coupling.to_numpy(float))
        fit_sp = LaminaModel(n_factors=4, lambda_p=1.5, lambda_s=.4,
                             deconfound=False, n_iter=120).fit(X, Ys, Cs, prior=prior)
        n_niches = int(len(np.unique(np.asarray(truth_domains)))) if truth_domains is not None else 4
        niches = find_niches(fit_sp, Cs, n_niches=n_niches, seed=seed)
        ari = (adjusted_rand_score(np.asarray(truth_domains), niches.to_numpy())
               if truth_domains is not None else np.nan)
        align = al
    else:
        raise ValueError(name)

    rt = time.time() - t0
    out = {"method": name, "scores": scores, "ARI": ari, "runtime_s": rt,
           "alignment": align}
    if truth_coupling is not None:
        tr = np.asarray(truth_coupling, dtype=int).ravel()
        s = scores.ravel()
        from sklearn.metrics import average_precision_score
        out["AUPRC"] = float(average_precision_score(tr, s))
        out["true_median"] = float(np.median(s[tr == 1]))
        out["null_median"] = float(np.median(s[tr == 0]))
    return out
