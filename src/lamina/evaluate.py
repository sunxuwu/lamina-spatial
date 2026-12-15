"""Simulation ground truth and benchmarking utilities.

The simulator deliberately builds three kinds of gene--metabolite association:

* **coupled**: supported by the biochemical prior and driven by the same latent
  spatial programme (should be recovered);
* **confounded**: not supported by the prior, but both features vary along the
  same anatomical gradient (naive correlation finds them; LAMINA should not);
* **independent**: noise-only (should stay near zero).

This is the benchmark design missing from existing ST--SM tools, which usually
evaluate registration visually and integration by label transfer only.
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, adjusted_rand_score

from .prior import toy_pathway_prior, GeneMetabolitePrior, normalize_prior
from .registration import align_sections
from .model import LaminaModel, map_msi_to_st
from .niche import find_niches
from .deconfound import spatial_basis, residualize


def simulate_pair(seed: int = 0, n_x: int = 18, n_y: int = 14,
                  n_genes: int = 60, n_mets: int = 40,
                  n_factors: int = 4, noise: float = 0.35,
                  confound: float = 1.6) -> dict:
    """Generate a paired ST/MSI benchmark with known deformation and couplings."""
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(n_x), np.arange(n_y))
    C = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    C += rng.normal(0, 0.06, C.shape)
    n = len(C)

    Ztrue = np.column_stack([
        (C[:, 0] > C[:, 1]).astype(float),
        (C[:, 0] + C[:, 1] > (n_x + n_y) * 0.45).astype(float),
        np.sin(C[:, 0] / n_x * np.pi),
        np.cos(C[:, 1] / n_y * np.pi),
    ])
    Ztrue = (Ztrue - Ztrue.mean(0)) / np.maximum(Ztrue.std(0), 1e-9)

    prior = toy_pathway_prior([f"G{i}" for i in range(n_genes)],
                              [f"M{j}" for j in range(n_mets)],
                              n_modules=n_factors, seed=seed + 11)
    Omega = prior.array.copy()

    U = np.zeros((n_genes, n_factors))
    V = np.zeros((n_mets, n_factors))
    for f in range(n_factors):
        gidx = rng.choice(n_genes, size=max(4, n_genes // n_factors), replace=False)
        midx = rng.choice(n_mets, size=max(3, n_mets // n_factors), replace=False)
        U[gidx, f] = rng.normal(0, 1, len(gidx))
        V[midx, f] = rng.normal(0, 0.9, len(midx))
    X = Ztrue @ U.T + rng.normal(0, noise, (n, n_genes))
    Y = Ztrue @ V.T + rng.normal(0, noise, (n, n_mets))

    # Confounding: two unrelated features driven by the same anatomical axis.
    grad = (C[:, 0] - C[:, 0].mean()) / max(C[:, 0].std(), 1e-9)
    g0, m0 = 0, 0
    Omega[g0, m0] = 0.0
    X[:, g0] += confound * grad
    Y[:, m0] += confound * grad
    prior = GeneMetabolitePrior(
        pd.DataFrame(Omega, index=prior.genes, columns=prior.metabolites))

    # MSI section: affine + mild nonlinear deformation + different sampling.
    theta, sc = 0.12, 0.94
    R = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta), np.cos(theta)]]) * sc
    Cm = (C - C.mean(0)) @ R.T + C.mean(0) + np.array([1.2, -0.8])
    Cm[:, 0] += 0.05 * np.sin(C[:, 1] / 3)

    n_pix = int(n * 1.4)
    pix_idx = rng.choice(n, size=n_pix, replace=True)
    Cpix = Cm[pix_idx] + rng.normal(0, 0.12, (n_pix, 2))
    Ypix = Y[pix_idx] + rng.normal(0, noise * 0.5, (n_pix, n_mets))

    st = pd.DataFrame(X, index=[f"S{i}" for i in range(n)], columns=prior.genes)
    msi = pd.DataFrame(Ypix, index=[f"P{i}" for i in range(n_pix)],
                       columns=prior.metabolites)
    coords_st = pd.DataFrame(C, index=st.index, columns=["x", "y"])
    coords_msi = pd.DataFrame(Cpix, index=msi.index, columns=["x", "y"])
    domains = pd.Series((Ztrue[:, 0] > 0).astype(int)
                        + 2 * (Ztrue[:, 1] > 0).astype(int), index=st.index)

    true_corr = pd.DataFrame(0.0, index=st.index, columns=msi.index)
    for i, p in enumerate(pix_idx):
        true_corr.iloc[p, i] = 1.0 / max((pix_idx == p).sum(), 1)
    true_corr = (true_corr > 0).astype(float)

    return {
        "st": st, "msi": msi, "coords_st": coords_st, "coords_msi": coords_msi,
        "prior": prior,
        "true_coupling": pd.DataFrame((Omega > 0).astype(int),
                                      index=prior.genes, columns=prior.metabolites),
        "true_domains": domains, "true_correspondence": true_corr,
        "confounded_pair": (prior.genes[g0], prior.metabolites[m0]),
        "Ztrue": Ztrue,
    }


def alignment_metrics(alignment, truth: pd.DataFrame) -> dict:
    """Mean distance between matched ST spots and their true MSI pixels."""
    idx = [i for i in truth.index if i in alignment.correspondence.index]
    cols = [c for c in truth.columns if c in alignment.correspondence.columns]
    if not idx or not cols:
        return {"mean_true_distance": np.nan, "median_true_distance": np.nan}
    T = alignment.correspondence.loc[idx, cols].to_numpy(float)
    Cs = alignment.coords_st_aligned.loc[idx].to_numpy(float)
    Cm = alignment.coords_msi_aligned.loc[cols].to_numpy(float)
    rowmax = np.argmax(T, axis=1)
    d = np.linalg.norm(Cs - Cm[rowmax], axis=1)
    return {"mean_true_distance": float(np.mean(d)),
            "median_true_distance": float(np.median(d))}


def benchmark(seed: int = 0, verbose: bool = False) -> pd.DataFrame:
    """Compare LAMINA with realistic baselines on the simulated benchmark."""
    sim = simulate_pair(seed=seed)
    X, Y = sim["st"], sim["msi"]
    Cs, Cm = sim["coords_st"], sim["coords_msi"]
    prior = sim["prior"]
    truth = sim["true_coupling"].to_numpy().ravel()
    bridge = normalize_prior(prior, "row")
    Xa, Ya = X.to_numpy(float), Y.to_numpy(float)

    # Baseline 0: nearest pixel using raw (unregistered) coordinates.
    t0 = time.time()
    _, nn = cKDTree(Cm.to_numpy()).query(Cs.to_numpy(), k=1)
    Tnaive = np.zeros((len(X), len(Y)))
    Tnaive[np.arange(len(X)), nn] = 1.0
    Ynaive = map_msi_to_st(Y, pd.DataFrame(Tnaive, index=X.index, columns=Y.index)).to_numpy(float)
    Rx = residualize(Xa, spatial_basis(Cs, 8))
    Ry = residualize(Ynaive, spatial_basis(Cs, 8))
    Rx = (Rx - Rx.mean(0)) / np.maximum(Rx.std(0), 1e-9)
    Ry = (Ry - Ry.mean(0)) / np.maximum(Ry.std(0), 1e-9)
    c0 = np.abs((Rx.T @ Ry) / len(Rx)).ravel()
    t_naive = time.time() - t0

    # Baseline 1: affine + OT alignment without knowledge bridge/deconfounding.
    t0 = time.time()
    al1 = align_sections(Cs, Xa, Cm, Ya, bridge=None, seed=seed)
    Y1 = map_msi_to_st(Y, al1.correspondence).to_numpy(float)
    Rxy = np.corrcoef(Xa.T, Y1.T)
    nb = X.shape[1]
    c1 = np.nan_to_num(np.abs(Rxy[:nb, nb:]), nan=0.0).ravel()
    t_affine = time.time() - t0

    # Baseline 2: prior-bridged alignment + plain cross-modal correlation (no deconfounding).
    t0 = time.time()
    al2 = align_sections(Cs, Xa, Cm, Ya, bridge=bridge, seed=seed)
    Y2 = map_msi_to_st(Y, al2.correspondence).to_numpy(float)
    Xz = (Xa - Xa.mean(0)) / np.maximum(Xa.std(0), 1e-9)
    Yz = (Y2 - Y2.mean(0)) / np.maximum(Y2.std(0), 1e-9)
    c2 = np.abs((Xz.T @ Yz) / len(Xz)).ravel()
    t_cca = time.time() - t0

    # LAMINA: knowledge-bridged alignment + deconfounded coupled factors.
    t0 = time.time()
    al3 = align_sections(Cs, Xa, Cm, Ya, bridge=bridge, seed=seed)
    Y3 = map_msi_to_st(Y, al3.correspondence)
    fit = LaminaModel(n_factors=4, lambda_p=1.5, lambda_s=0.4,
                      n_basis=8).fit(X, Y3, Cs, prior=prior)
    c3 = np.abs(fit.conditional_coupling.to_numpy().ravel())
    # Niche detection uses the spatial (non-residualised) representation;
    # association testing uses the deconfounded representation above.
    fit_spatial = LaminaModel(n_factors=4, lambda_p=1.5, lambda_s=0.4,
                              deconfound=False, n_iter=120).fit(
        X, Y3, Cs, prior=prior)
    niches = find_niches(fit_spatial, Cs, n_niches=4, seed=seed)
    ari = adjusted_rand_score(sim["true_domains"].to_numpy(), niches.to_numpy())
    t_lamina = time.time() - t0

    g0, m0 = sim["confounded_pair"]
    flat_idx = list(X.columns).index(g0) * Y.shape[1] + list(Y.columns).index(m0)

    def row(name, scores, t, align=None):
        pos, neg = scores[truth == 1], scores[truth == 0]
        return {
            "method": name,
            "coupling_AUPRC": average_precision_score(truth, scores),
            "confounded_pair_score": float(scores[flat_idx]),
            "true_pair_median": float(np.median(pos)) if len(pos) else np.nan,
            "null_pair_median": float(np.median(neg)) if len(neg) else np.nan,
            "ARI": ari if name == "LAMINA" else np.nan,
            "alignment_error": (alignment_metrics(align, sim["true_correspondence"])["mean_true_distance"]
                                if align is not None else np.nan),
            "runtime_s": t,
        }

    results = pd.DataFrame([
        row("naive_nearest", c0, t_naive),
        row("affine_OT_no_prior", c1, t_affine, al1),
        row("prior_bridge_correlation", c2, t_cca, al2),
        row("LAMINA", c3, t_lamina, al3),
    ])
    if verbose:
        print(results.to_string(index=False))
    return results
