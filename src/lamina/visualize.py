"""Publication-ready diagnostic plots (matplotlib only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .model import LaminaFit


def _coords(coords) -> np.ndarray:
    return (coords[["x", "y"]].to_numpy(float) if isinstance(coords, pd.DataFrame)
            else np.asarray(coords, float))


def plot_domains(fit: LaminaFit, coords, labels: pd.Series | None = None,
                 ax: plt.Axes | None = None, title: str = "LAMINA niches"):
    C = _coords(coords)
    lab = labels.to_numpy() if labels is not None else np.zeros(len(C))
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(C[:, 0], C[:, 1], c=lab, cmap="tab10", s=18, edgecolor="none")
    ax.set_xlabel("x (CCF)"); ax.set_ylabel("y (CCF)"); ax.set_title(title)
    plt.colorbar(sc, ax=ax, label="niche")
    return ax


def plot_coupling(fit: LaminaFit, top: int = 12, ax: plt.Axes | None = None,
                  prior=None):
    C = fit.coupling.abs().to_numpy()
    idx = np.argsort(-C.ravel())[:top]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))
    names = [f"{fit.coupling.index[i]}–{fit.coupling.columns[j]}"
             for i, j in (np.unravel_index(k, C.shape) for k in idx)]
    vals = C.ravel()[idx]
    ax.barh(names[::-1], vals[::-1], color="#4472a8")
    ax.set_xlabel("|coupling score|"); ax.set_title("Top gene–metabolite couplings")
    ax.tick_params(axis="y", labelsize=8)
    return ax


def plot_alignment(alignment, coords_st, coords_msi,
                   ax: plt.Axes | None = None, max_lines: int = 120):
    Cs = _coords(coords_st)
    Cm = alignment.coords_msi_aligned.to_numpy(float)
    T = alignment.correspondence.to_numpy(float)
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(Cs[:, 0], Cs[:, 1], s=10, c="#2b6cb0", label="ST (reference)")
    ax.scatter(Cm[:, 0], Cm[:, 1], s=6, c="#c05621", alpha=.6, label="MSI (warped)")
    rows, cols = np.where(T > np.quantile(T[T > 0], 0.99)) if np.any(T > 0) else ([], [])
    for i, j in zip(rows[:max_lines], cols[:max_lines]):
        ax.plot([Cs[i, 0], Cm[j, 0]], [Cs[i, 1], Cm[j, 1]], color="grey", lw=.3, alpha=.4)
    ax.legend(fontsize=8); ax.set_title("Cross-modal correspondence")
    return ax


def plot_objective(fit: LaminaFit, ax: plt.Axes | None = None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(fit.objective_history, color="#2c7a7b")
    ax.set_xlabel("iteration"); ax.set_ylabel("objective")
    ax.set_title("LAMINA convergence")
    return ax
