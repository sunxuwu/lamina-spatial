"""Biochemical prior graph connecting genes to metabolites.

The prior is a gene x metabolite matrix Omega. Omega[g, m] > 0 means gene g
encodes an enzyme that is known / predicted to produce or consume metabolite m.
It is built from KEGG/Reactome/BRENDA (animals) or PlantCyc/PMN/KEGG ath
(plants), optionally weighted by reaction confidence and expression evidence.

Crucially the prior is a *soft constraint*, not a hard feature selection: LAMINA
allows data-driven couplings that are unsupported by the prior, but penalises
them, and reports prior-supported and prior-novel couplings separately.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class GeneMetabolitePrior:
    """Container and operators for a gene--metabolite knowledge graph."""

    def __init__(self, matrix: pd.DataFrame, edges: pd.DataFrame | None = None):
        self.matrix = matrix.astype(float)
        self.genes = list(matrix.index)
        self.metabolites = list(matrix.columns)
        self.edges = edges

    @classmethod
    def from_edges(cls, edges: pd.DataFrame, genes, metabolites) -> "GeneMetabolitePrior":
        M = pd.DataFrame(0.0, index=list(genes), columns=list(metabolites))
        e = edges.copy()
        e = e[e["gene"].isin(M.index) & e["metabolite"].isin(M.columns)]
        for g, m, w in e[["gene", "metabolite", "weight"]].itertuples(index=False, name=None):
            M.loc[g, m] += float(w)
        return cls(M, edges=e.reset_index(drop=True))

    @property
    def array(self) -> np.ndarray:
        return self.matrix.to_numpy(dtype=float)

    @property
    def row_normalized(self) -> np.ndarray:
        """Omega_norm[g,m]: metabolite profile expected for gene g."""
        A = self.array
        row = A.sum(axis=1, keepdims=True)
        return np.divide(A, row, out=np.zeros_like(A), where=row > 0)

    @property
    def column_normalized(self) -> np.ndarray:
        A = self.array
        col = A.sum(axis=0, keepdims=True)
        return np.divide(A, col, out=np.zeros_like(A), where=col > 0)

    def laplacian(self, directed: bool = False) -> np.ndarray:
        """Graph Laplacian on the metabolite side induced by gene co-annotation."""
        S = self.column_normalized
        B = S.T @ S
        if directed:
            return np.diag(B.sum(axis=1)) - B
        B = 0.5 * (B + B.T)
        return np.diag(B.sum(axis=1)) - B

    def subset(self, genes, metabolites) -> "GeneMetabolitePrior":
        return GeneMetabolitePrior(self.matrix.loc[genes, metabolites])

    def summary(self) -> dict:
        A = self.array
        return {
            "n_genes": A.shape[0],
            "n_metabolites": A.shape[1],
            "n_edges": int((A > 0).sum()),
            "density": float((A > 0).mean()),
            "genes_with_prior": int((A.sum(axis=1) > 0).sum()),
            "metabolites_with_prior": int((A.sum(axis=0) > 0).sum()),
        }


def normalize_prior(prior: GeneMetabolitePrior | pd.DataFrame | np.ndarray,
                    mode: str = "row") -> np.ndarray:
    """Return a normalised prior operator (G x M)."""
    A = prior.array if isinstance(prior, GeneMetabolitePrior) else np.asarray(prior, dtype=float)
    if mode == "row":
        denom = A.sum(axis=1, keepdims=True)
    elif mode == "column":
        denom = A.sum(axis=0, keepdims=True)
    elif mode == "symmetric":
        d = np.sqrt(A.sum(axis=1) * A.sum(axis=0))
        return np.divide(A, d[:, None], out=np.zeros_like(A), where=d[:, None] > 0)
    elif mode == "none":
        return A
    else:
        raise ValueError("mode must be row/column/symmetric/none")
    return np.divide(A, denom, out=np.zeros_like(A), where=denom > 0)


def toy_pathway_prior(genes, metabolites, n_modules: int = 4, seed: int = 0,
                      edge_prob: float = 0.45, cross_talk: float = 0.02,
                      levels: int = 2) -> GeneMetabolitePrior:
    """Generate a reproducible block-structured prior for simulation/testing.

    This is NOT a biological prior; it mimics the topology of a real
    gene-enzyme-reaction network (modules plus sparse cross-talk) so that
    algorithms can be benchmarked with a known ground truth.
    """
    rng = np.random.default_rng(seed)
    genes, metabolites = list(genes), list(metabolites)
    g_mod = rng.integers(0, n_modules, len(genes))
    m_mod = rng.integers(0, n_modules, len(metabolites))
    A = np.zeros((len(genes), len(metabolites)), dtype=float)
    for i in range(len(genes)):
        for j in range(len(metabolites)):
            p = edge_prob if g_mod[i] == m_mod[j] else cross_talk
            if rng.random() < p:
                A[i, j] = rng.choice([1.0, 0.7, 0.4], p=[0.5, 0.3, 0.2])
            if levels > 1 and g_mod[i] == m_mod[j] and rng.random() < 0.08:
                A[i, j] += rng.uniform(0.1, 0.3)
    M = pd.DataFrame(A, index=genes, columns=metabolites)
    rows = []
    for i, g in enumerate(genes):
        for j, m in enumerate(metabolites):
            if A[i, j] > 0:
                rows.append((g, m, A[i, j]))
    edges = pd.DataFrame(rows, columns=["gene", "metabolite", "weight"])
    return GeneMetabolitePrior(M, edges)
