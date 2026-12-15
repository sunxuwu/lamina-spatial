"""Metabolic--transcriptional niche (MTN) detection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial import cKDTree

from .model import LaminaFit


def find_niches(fit: LaminaFit, coords: pd.DataFrame | np.ndarray,
                n_niches: int = 5, spatial_weight: float = 0.5,
                smooth: bool = True, seed: int = 0) -> pd.Series:
    """Cluster the shared latent space into MTNs with spatial regularisation."""
    Z = fit.z.to_numpy(float)
    C = coords[["x", "y"]].to_numpy(float) if isinstance(coords, pd.DataFrame) else np.asarray(coords, float)
    Zs = StandardScaler().fit_transform(Z)
    Cs = StandardScaler().fit_transform(C)
    Feat = np.hstack([Zs, spatial_weight * Cs])
    labels = KMeans(n_clusters=n_niches, n_init=10, random_state=seed).fit_predict(Feat)
    if smooth:
        _, neigh = cKDTree(C).query(C, k=min(7, len(C)))
        new = labels.copy()
        for i in range(len(C)):
            votes = labels[neigh[i]]
            counts = np.bincount(votes, minlength=n_niches)
            if counts.max() > len(votes) / 2:
                new[i] = counts.argmax()
        labels = new
    return pd.Series(labels, index=fit.z.index, name="mtn")


def niche_markers(X: pd.DataFrame, labels: pd.Series,
                  top_n: int = 5) -> pd.DataFrame:
    """Rank features by one-vs-rest standardised effect per niche."""
    Xa = X.loc[labels.index].to_numpy(float)
    lab = labels.to_numpy()
    rows = []
    for c in np.unique(lab):
        inside, outside = Xa[lab == c], Xa[lab != c]
        if len(outside) == 0:
            continue
        diff = inside.mean(axis=0) - outside.mean(axis=0)
        pooled = np.sqrt((inside.var(axis=0) + outside.var(axis=0)) / 2 + 1e-12)
        stat = diff / pooled
        order = np.argsort(-stat)[:top_n]
        for j in order:
            rows.append((c, X.columns[j], float(stat[j]), float(inside[:, j].mean())))
    return pd.DataFrame(rows, columns=["niche", "feature", "effect", "mean_in_niche"])
