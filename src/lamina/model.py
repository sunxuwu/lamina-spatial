"""The LAMINA factor model.

Mathematical sketch
-------------------
For S serial sections with a shared latent tissue coordinate system, observe

    X_s in R^{n_s x G}   (spot-level gene expression)
    Y_s in R^{n_s x M}   ( metabolite intensities mapped to the same spots)

We model

    X_s ~ Z_s U^T,     Y_s ~ Z_s V^T,
    Z_s spatially smoothed on section s,
    U ~ Omega_row V    and    V ~ Omega_col U,

where Omega is the gene--metabolite biochemical prior. Smooth anatomical and
composition fields are projected out of X and Y before fitting. The objective

    sum_s ||X_s - Z_s U^T||^2 + lambda_y ||Y_s - Z_s V^T||^2
    + lambda_s sum_s tr(Z_s^T L_s Z_s)
    + lambda_p ( ||U - Omega_row V||^2_Wg + ||V - Omega_col U||^2_Wm )
    + lambda_l2 (||U||^2 + ||V||^2)

is minimised by alternating least squares with closed-form updates. Two things
follow: (i) cross-modal coupling is estimated *across all serial sections at
once* rather than per pair, and (ii) a gene--metabolite pair needs both spatial
co-variation and (soft) biochemical support to receive a high coupling score.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial import cKDTree

from .deconfound import spatial_basis, residualize
from .prior import GeneMetabolitePrior, normalize_prior


def map_msi_to_st(Y_msi: pd.DataFrame | np.ndarray,
                  correspondence: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Aggregate pixel-level intensities into ST spots with soft weights T."""
    T = np.asarray(correspondence, dtype=float)
    Y = np.asarray(Y_msi, dtype=float)
    T = T / np.where(T.sum(axis=1, keepdims=True) > 0, T.sum(axis=1, keepdims=True), 1.0)
    out = T @ Y
    cols = list(Y_msi.columns) if isinstance(Y_msi, pd.DataFrame) else [f"m{j}" for j in range(Y.shape[1])]
    idx = correspondence.index if isinstance(correspondence, pd.DataFrame) else None
    return pd.DataFrame(out, index=idx, columns=cols)


def spatial_graph(coords: pd.DataFrame | np.ndarray, k: int = 6) -> np.ndarray:
    """Binary kNN adjacency and its graph Laplacian."""
    C = coords[["x", "y"]].to_numpy(dtype=float) if isinstance(coords, pd.DataFrame) else np.asarray(coords, dtype=float)
    k = min(k, len(C) - 1)
    _, idx = cKDTree(C).query(C, k=k + 1)
    W = np.zeros((len(C), len(C)))
    for i in range(len(C)):
        W[i, idx[i, 1:]] = 1.0
    W = 0.5 * (W + W.T)
    return np.diag(W.sum(axis=1)) - W


@dataclass
class LaminaFit:
    """Fitted LAMINA model."""

    z: pd.DataFrame                       # latent factors per spot (CCF)
    gene_loadings: pd.DataFrame
    metabolite_loadings: pd.DataFrame
    coupling: pd.DataFrame                # gene x metabolite factor coupling
    conditional_coupling: pd.DataFrame | None = None  # prior-boosted partial correlation
    objective_history: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    variance_explained: dict = field(default_factory=dict)
    nuisance: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def factor_variance(self, modality: str = "st") -> np.ndarray:
        """Per-spot reconstruction error by factor."""
        return np.asarray(self.variance_explained.get(modality, []))

    def summary(self) -> dict:
        return {
            "n_spots": self.z.shape[0],
            "n_factors": self.z.shape[1],
            "n_iter": self.n_iter,
            "converged": self.converged,
            "final_objective": self.objective_history[-1] if self.objective_history else None,
            "var_explained_st": self.variance_explained.get("st"),
            "var_explained_msi": self.variance_explained.get("msi"),
        }


class LaminaModel:
    """Knowledge-anchored, spatial, deconfounded coupled factor model.

    Parameters
    ----------
    n_factors : number of shared latent factors.
    lambda_y : relative weight of the metabolomics reconstruction.
    lambda_s : spatial smoothness penalty on latent factors.
    lambda_p : biochemical prior penalty strength (0 disables the prior).
    lambda_l2 : ridge on feature loadings.
    n_basis : number of RBF nuisance fields removed from both modalities.
    n_iter / tol : optimiser settings.
    """

    def __init__(self, n_factors: int = 6, lambda_y: float = 1.0,
                 lambda_s: float = 0.5, lambda_p: float = 1.0,
                 lambda_l2: float = 1e-3, n_basis: int = 4,
                 n_iter: int = 300, tol: float = 1e-6,
                 deconfound: bool = True, random_state: int = 0):
        self.n_factors = n_factors
        self.lambda_y = lambda_y
        self.lambda_s = lambda_s
        self.lambda_p = lambda_p
        self.lambda_l2 = lambda_l2
        self.n_basis = n_basis
        self.n_iter = n_iter
        self.tol = tol
        self.deconfound = deconfound
        self.random_state = random_state

    @staticmethod
    def _standardize(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mu = X.mean(axis=0, keepdims=True)
        sd = X.std(axis=0, keepdims=True)
        sd = np.where(sd > 1e-12, sd, 1.0)
        return (X - mu) / sd, mu, sd

    def fit(self, X: pd.DataFrame | np.ndarray, Y: pd.DataFrame | np.ndarray,
            coords: pd.DataFrame | np.ndarray,
            prior: GeneMetabolitePrior | pd.DataFrame | np.ndarray | None = None,
            composition: np.ndarray | None = None) -> LaminaFit:
        """Fit the model to one or more serial sections already in a CCF.

        X: spots x genes; Y: spots x metabolites; coords: spots x 2.
        """
        rng = np.random.default_rng(self.random_state)
        Xdf = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        Ydf = Y if isinstance(Y, pd.DataFrame) else pd.DataFrame(Y)
        if len(Xdf) != len(Ydf):
            raise ValueError("X and Y must describe the same spots; use map_msi_to_st() first")
        X0, Y0 = Xdf.to_numpy(float), Ydf.to_numpy(float)

        basis = spatial_basis(coords, self.n_basis) if self.deconfound else None
        Xr = residualize(X0, basis, composition)
        Yr = residualize(Y0, basis, composition)
        X_, mx, sx = self._standardize(Xr)
        Y_, my, sy = self._standardize(Yr)
        n, G = X_.shape
        M = Y_.shape[1]
        k = min(self.n_factors, n - 1, G, M)
        if k < 1:
            raise ValueError("not enough observations/features for the requested factors")

        L = spatial_graph(coords) if self.lambda_s > 0 else np.zeros((n, n))

        # Prior operators and masks.
        if prior is None:
            Omega = np.ones((G, M)) / max(M, 1)
        else:
            Omega = prior.array if isinstance(prior, GeneMetabolitePrior) else np.asarray(prior, float)
            if Omega.shape != (G, M):
                raise ValueError(f"prior shape {Omega.shape} != ({G}, {M})")
        Sg = normalize_prior(Omega, "row")
        Sm_prior = normalize_prior(Omega, "column").T
        mask_g = (Omega.sum(axis=1) > 0).astype(float)[:, None]
        mask_m = (Omega.sum(axis=0) > 0).astype(float)[:, None]

        # Initialise from the cross-covariance SVD.
        cross = X_.T @ Y_ / n
        Uu, Ss, Vt = np.linalg.svd(cross, full_matrices=False)
        scale = np.sqrt(np.maximum(Ss[:k], 1e-6))
        U = Uu[:, :k] * scale[None, :]
        V = Vt[:k].T * scale[None, :]
        Z = X_ @ U @ np.linalg.pinv(U.T @ U + self.lambda_l2 * np.eye(k))
        denom = np.sqrt(np.mean(Z ** 2) + 1e-12)
        Z, U, V = Z / denom, U * denom, V * denom

        eye_k = np.eye(k)
        eye_n = np.eye(n)
        history: list[float] = []
        converged = False
        for it in range(self.n_iter):
            # Z update: (U^T U + lambda_y V^T V) Z^T = (X U + lambda_y Y V)^T
            A = U.T @ U + self.lambda_y * (V.T @ V) + 1e-8 * eye_k
            B = X_ @ U + self.lambda_y * (Y_ @ V)          # n x k
            Z = solve(A + 1e-10 * eye_k, B.T, assume_a="pos").T
            if self.lambda_s > 0:
                # Proximal graph-smoothing step for tr(Z^T L Z).
                Sm = eye_n + self.lambda_s * L + 1e-8 * eye_n
                Z = solve(Sm, Z, assume_a="pos")
            # U update (G x k) with soft knowledge anchoring
            M = Z.T @ Z + self.lambda_l2 * eye_k
            U_ls = solve(M, Z.T @ X_, assume_a="pos").T
            U_target = Sg @ V
            U = (U_ls + self.lambda_p * mask_g * U_target) / (1 + self.lambda_p * mask_g)
            # V update (M x k)
            V_ls = solve(M, Z.T @ Y_, assume_a="pos").T
            V_target = Sm_prior @ U
            V = (V_ls + self.lambda_p * mask_m * V_target) / (1 + self.lambda_p * mask_m)
            # Rescale to break scale ambiguity
            s = np.sqrt(np.mean(Z ** 2) + 1e-12)
            Z, U, V = Z / s, U * s, V * s

            rx = X_ - Z @ U.T
            ry = Y_ - Z @ V.T
            obj = (np.sum(rx ** 2) + self.lambda_y * np.sum(ry ** 2)
                   + self.lambda_s * np.trace(Z.T @ L @ Z)
                   + self.lambda_p * (np.sum(mask_g * (U - U_target) ** 2)
                                      + np.sum(mask_m * (V - V_target) ** 2))
                   + self.lambda_l2 * (np.sum(U ** 2) + np.sum(V ** 2)))
            history.append(float(obj))
            if it > 5 and abs(history[-2] - history[-1]) / max(abs(history[-2]), 1e-12) < self.tol:
                converged = True
                break

        z_df = pd.DataFrame(Z, index=Xdf.index, columns=[f"LF{i+1}" for i in range(k)])
        u_df = pd.DataFrame(U, index=Xdf.columns, columns=z_df.columns)
        v_df = pd.DataFrame(V, index=Ydf.columns, columns=z_df.columns)
        # Cosine-normalised coupling: bounded in [-1, 1] and comparable across
        # datasets / factor counts (raw U@V^T scales with factor magnitude).
        Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        Vn = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        coupling = pd.DataFrame(Un @ Vn.T, index=Xdf.columns, columns=Ydf.columns)

        # Conditional coupling: Pearson correlation of nuisance-residualised
        # profiles, boosted for pairs supported by the biochemical prior.
        # This is the score used for significance in downstream inference;
        # ``coupling`` remains the latent-factor similarity used for niches.
        Rc = residualize(X0, basis, composition)
        Rc = (Rc - Rc.mean(0)) / np.maximum(Rc.std(0), 1e-12)
        Rd = residualize(Y0, basis, composition)
        Rd = (Rd - Rd.mean(0)) / np.maximum(Rd.std(0), 1e-12)
        Rcorr = np.clip((Rc.T @ Rd) / max(len(Rc), 1), -1, 1)
        boost = 1.0 + self.lambda_p * normalize_prior(Omega, "row")
        conditional = pd.DataFrame(Rcorr * boost,
                                   index=Xdf.columns, columns=Ydf.columns)

        def r2(orig: np.ndarray, pred: np.ndarray) -> float:
            return float(1 - np.sum((orig - pred) ** 2) / max(np.sum(orig ** 2), 1e-12))

        return LaminaFit(
            z=z_df, gene_loadings=u_df, metabolite_loadings=v_df,
            coupling=coupling, conditional_coupling=conditional,
            objective_history=history, n_iter=len(history),
            converged=converged,
            variance_explained={
                "st": r2(X_, Z @ U.T),
                "msi": r2(Y_, Z @ V.T),
            },
            nuisance={"n_rbf_fields": 0 if basis is None else basis.shape[1],
                      "composition_adjusted": composition is not None},
            params={"n_factors": k, "lambda_y": self.lambda_y,
                    "lambda_s": self.lambda_s, "lambda_p": self.lambda_p,
                    "lambda_l2": self.lambda_l2},
        )

    def fit_serial_sections(self, sections: list[dict],
                            prior: GeneMetabolitePrior | None = None) -> LaminaFit:
        """Fit all serial sections jointly in a shared factor space.

        Each section dict contains ``X``, ``Y``, ``coords`` and optional
        ``composition``. Sections are stacked after within-section nuisance
        removal; the spatial graph becomes block-diagonal, so factors are
        shared while smooth fields remain section-specific.
        """
        blocks_X, blocks_Y, blocks_Z = [], [], []
        for s in sections:
            C = s["coords"]
            C = C[["x", "y"]].to_numpy(float) if isinstance(C, pd.DataFrame) else np.asarray(C, float)
            basis = spatial_basis(C, self.n_basis) if self.deconfound else None
            Xr = residualize(np.asarray(s["X"], float), basis, s.get("composition"))
            Yr = residualize(np.asarray(s["Y"], float), basis, s.get("composition"))
            Xz, _, _ = self._standardize(Xr)
            Yz, _, _ = self._standardize(Yr)
            blocks_X.append(Xz)
            blocks_Y.append(Yz)
            blocks_Z.append(C)
        X = np.vstack(blocks_X)
        Y = np.vstack(blocks_Y)
        C = np.vstack(blocks_Z)
        idx = [f"s{si}_{i}" for si, b in enumerate(blocks_X) for i in range(len(b))]
        return self.fit(pd.DataFrame(X, index=idx), pd.DataFrame(Y, index=idx),
                        pd.DataFrame(C, index=idx, columns=["x", "y"]), prior=prior)
