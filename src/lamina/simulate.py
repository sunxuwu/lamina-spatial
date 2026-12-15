"""Multi-cohort, multi-section benchmarks with explicit ground truth.

Three *simulated* cohorts are provided.  They are not substitutes for real
data; they exist because no published ST+SM study supplies the joint ground
truth (true couplings, true deformation, true domains) required to compare
methods quantitatively.  Every simulated cohort is deterministically
regenerated from a seed and is fully described in Supplementary Table 2.

Cohorts
-------
cortex   : adult-brain-like layered tissue; 4 consecutive sections; one
           deliberately confounded gene--metabolite pair per section.
plant    : leaf-like tissue with vein programmes and phenylpropanoid /
           flavonoid / terpenoid prior modules; 3 sections; stronger noise.
tumour   : tumour boundary with partial section overlap (tissue tear) and a
           cell-composition field that confounds a second feature pair.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from .prior import toy_pathway_prior, GeneMetabolitePrior


def _base_geometry(rng, n_x, n_y, shape="rect"):
    gx, gy = np.meshgrid(np.arange(n_x), np.arange(n_y))
    C = np.column_stack([gx.ravel(), gy.ravel()]).astype(float)
    keep = np.ones(len(C), dtype=bool)
    if shape == "leaf":
        # elliptical leaf blade with a midrib
        cx, cy = (n_x - 1) / 2, (n_y - 1) / 2
        keep = (((C[:, 0] - cx) / (cx + .5)) ** 2 +
                ((C[:, 1] - cy) / (cy + .5)) ** 2) <= 1.0
    elif shape == "tumour":
        # irregular boundary: retain one side of a wavy interface
        keep = C[:, 0] < n_x * 0.62 + 1.6 * np.sin(C[:, 1] / 2.4)
    C = C[keep] + rng.normal(0, .05, (keep.sum(), 2))
    return C


def _fields(C, kind, n_x, n_y):
    x, y = C[:, 0], C[:, 1]
    if kind == "cortex":
        F = [np.sin((x + 1) / n_x * np.pi),
             np.cos((y + 1) / n_y * np.pi),
             (x > y).astype(float),
             1 / (1 + np.exp(-(x + y - .9 * (n_x + n_y)) / 2.0))]
    elif kind == "plant":
        cx = (n_x - 1) / 2
        F = [np.exp(-((x - cx) / 1.6) ** 2),               # midrib / vasculature
             np.cos(y / n_y * np.pi),                       # distal-proximal axis
             np.sin(x / n_x * np.pi) * np.cos(y / n_y * np.pi),
             ((x - cx) ** 2 + (y - (n_y - 1) / 2) ** 2) / n_x ** 2]
    else:  # tumour
        r = np.sqrt((x - n_x * .34) ** 2 + (y - n_y * .5) ** 2)
        F = [1 / (1 + np.exp((r - n_x * .22) / 2.0)),       # tumour core
             (y / n_y),                                     # anatomical axis
             np.sin(x / 3.0),                               # stromal interface
             np.cos(y / 3.5)]
    F = np.column_stack(F)
    return (F - F.mean(0)) / np.maximum(F.std(0), 1e-9)


def simulate_cohort(name: str = "cortex", seed: int = 0,
                    n_sections: int = 4, n_genes: int = 60,
                    n_mets: int = 40, n_factors: int = 4,
                    noise: float = .35, confound: float = 1.6,
                    n_x: int = 18, n_y: int = 14,
                    tear_frac: float = .22) -> dict:
    """Create a serial-section cohort with shared latent truth."""
    if name not in {"cortex", "plant", "tumour"}:
        raise ValueError("name must be cortex/plant/tumour")
    rng = np.random.default_rng(seed + 991)
    shape = {"cortex": "rect", "plant": "leaf", "tumour": "tumour"}[name]
    C0 = _base_geometry(rng, n_x, n_y, shape)
    F = _fields(C0, name, n_x, n_y)
    genes = [f"G{i}" for i in range(n_genes)]
    mets = [f"M{j}" for j in range(n_mets)]
    prior0 = toy_pathway_prior(genes, mets, n_modules=n_factors, seed=seed + 11)
    Omega = prior0.array.copy()

    U = np.zeros((n_genes, n_factors))
    V = np.zeros((n_mets, n_factors))
    for f in range(n_factors):
        gi = rng.choice(n_genes, max(4, n_genes // n_factors), replace=False)
        mi = rng.choice(n_mets, max(3, n_mets // n_factors), replace=False)
        U[gi, f] = rng.normal(0, 1, len(gi))
        V[mi, f] = rng.normal(0, .9, len(mi))

    # Two deliberately non-prior pairs: anatomical/composition confounders.
    conf_pairs = [(0, 0)]
    if name == "tumour":
        conf_pairs.append((1, 1))
    for g, m in conf_pairs:
        Omega[g, m] = 0.0
    prior = GeneMetabolitePrior(pd.DataFrame(Omega, index=genes, columns=mets))

    sections = []
    for s in range(n_sections):
        rs = np.random.default_rng(seed * 100 + s)
        theta = .08 * s + rs.normal(0, .03)
        scale = 1.0 - .015 * s
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]]) * scale
        Cs = (C0 - C0.mean(0)) @ R.T + C0.mean(0) + np.array([.9 * s, -.6 * s])
        Cs[:, 0] += .35 * np.sin(C0[:, 1] / 3.0 + s * .3)

        Fs = F.copy()
        if name == "plant":
            Fs[:, 0] += rs.normal(0, .08, len(Fs))
        X = Fs @ U.T + rs.normal(0, noise, (len(Cs), n_genes))
        Y = Fs @ V.T + rs.normal(0, noise, (len(Cs), n_mets))
        for (g, m) in conf_pairs:
            if m == 0:
                driver = (Cs[:, 0] - Cs[:, 0].mean()) / max(Cs[:, 0].std(), 1e-9)
            else:
                driver = Fs[:, 0] + rs.normal(0, .2, len(Cs))
            X[:, g] += confound * driver
            Y[:, m] += confound * driver

        # MSI section: independent sampling + mild nonlinear deformation.
        keep = np.ones(len(Cs), dtype=bool)
        if name == "tumour" and s > 0:
            # tissue tear: 12-22% of the section has no counterpart
            thresh = 1.0 - tear_frac * (.85 + .15 * (s % 2))
            tear = Cs[:, 1] > np.quantile(Cs[:, 1], thresh)
            keep &= ~tear
        Cpix_true = Cs.copy()
        pix = rs.choice(np.flatnonzero(keep), size=int(keep.sum() * 1.35), replace=True)
        Cm = Cpix_true[pix] + rs.normal(0, .12, (len(pix), 2))
        Cm[:, 1] += .2 * np.sin(Cpix_true[pix, 0] / 4.0)
        Ypix = Y[pix] + rs.normal(0, noise * .5, (len(pix), n_mets))

        st = pd.DataFrame(X, index=[f"S{s}_{i}" for i in range(len(Cs))], columns=genes)
        msi = pd.DataFrame(Ypix, index=[f"P{s}_{i}" for i in range(len(pix))], columns=mets)
        coords_st = pd.DataFrame(Cs, index=st.index, columns=["x", "y"])
        coords_msi = pd.DataFrame(Cm, index=msi.index, columns=["x", "y"])
        true_corresp = pd.DataFrame(0.0, index=st.index, columns=msi.index)
        for i, p in enumerate(pix):
            true_corresp.iloc[p, i] = 1.0 / max((pix == p).sum(), 1)
        true_corresp = (true_corresp > 0).astype(float)
        domains = pd.Series((F[:, 1] > 0).astype(int), index=st.index)
        sections.append({
            "st": st, "msi": msi, "coords_st": coords_st, "coords_msi": coords_msi,
            "true_correspondence": true_corresp, "true_domains": domains,
            "fields": Fs,
        })

    return {
        "name": name, "sections": sections, "prior": prior,
        "true_coupling": pd.DataFrame((Omega > 0).astype(int), index=genes, columns=mets),
        "confounded_pairs": conf_pairs,
        "U": U, "V": V, "fields": F,
        "coords_base": pd.DataFrame(C0, columns=["x", "y"]),
    }


def simulate_cortex(seed=0, **kw):
    return simulate_cohort("cortex", seed=seed, **kw)


def simulate_plant(seed=0, **kw):
    d = dict(n_genes=54, n_mets=36, noise=.55, confound=1.3, n_sections=3)
    d.update(kw)
    return simulate_cohort("plant", seed=seed, **d)


def simulate_tumour(seed=0, **kw):
    d = dict(n_genes=64, n_mets=44, noise=.42, confound=1.9, n_sections=4)
    d.update(kw)
    return simulate_cohort("tumour", seed=seed, **d)
