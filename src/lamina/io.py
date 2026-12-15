"""Input adapters for spatial transcriptomics and mass-spectrometry imaging.

The package deliberately uses a small, uniform internal representation:

    ST:  pandas.DataFrame  (spots x genes), index = spot id
    MSI: pandas.DataFrame  (pixels x peaks), index = pixel id
    coords: pandas.DataFrame with columns ['x', 'y'], index matching the matrix

Adapters for AnnData (.h5ad) and imzML are optional; tabular CSV/TSV input is
always available and is what the bundled simulation and tests use.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def _looks_like_coords(df: pd.DataFrame) -> bool:
    cols = {str(c).lower() for c in df.columns}
    return {"x", "y"}.issubset(cols)


def read_st(path: str | Path, matrix_key: str | None = None,
            coord_keys: tuple[str, str] = ("x", "y")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a spatial transcriptomics table.

    Supported inputs
    ----------------
    * CSV/TSV with ``x`` and ``y`` columns plus gene columns.
    * ``.h5ad`` (requires ``anndata``): expression from ``.X`` and coordinates
      from ``.obsm['spatial']`` or from obs columns ``coord_keys``.

    Returns
    -------
    (expression, coords) with identical index.
    """
    path = Path(path)
    if path.suffix in {".h5", ".h5ad"}:
        try:
            import anndata as ad  # type: ignore
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("Reading .h5ad requires: pip install anndata") from e
        adata = ad.read_h5ad(path)
        expr = pd.DataFrame(np.asarray(adata.X.todense() if hasattr(adata.X, "todense") else adata.X),
                            index=adata.obs_names.astype(str), columns=adata.var_names.astype(str))
        if "spatial" in adata.obsm:
            xy = np.asarray(adata.obsm["spatial"], dtype=float)[:, :2]
        else:
            xy = adata.obs[list(coord_keys)].to_numpy(dtype=float)
        coords = pd.DataFrame(xy, index=expr.index, columns=["x", "y"])
        return expr, coords

    df = pd.read_csv(path, sep=None, engine="python")
    if not _looks_like_coords(df):
        raise ValueError(f"{path} has no 'x'/'y' columns")
    coords = df[["x", "y"]].astype(float).copy()
    expr = df.drop(columns=["x", "y"]).copy()
    if matrix_key is not None:
        expr = expr[[matrix_key]]
    expr.index = df.index.astype(str)
    coords.index = expr.index
    return expr, coords


def read_msi(path: str | Path,
             coord_keys: tuple[str, str] = ("x", "y")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a peak-by-pixel MSI table (CSV/TSV) or an imzML file.

    For imzML, ``pyimzML`` must be installed; the reader extracts the centroid
    spectrum of every pixel into a dense peak-by-pixel matrix, using the union
    of all detected m/z values rounded to ``decimals``.
    """
    path = Path(path)
    if path.suffix.lower() in {".imzml", ".ibd"}:
        try:
            from pyimzML.ImzMLParser import ImzMLParser  # type: ignore
        except ImportError as e:  # pragma: no cover
            raise ImportError("Reading imzML requires: pip install pyimzML") from e
        parser = ImzMLParser(str(path))
        rows, mzs, coords = [], [], []
        for idx, (x, y, _) in enumerate(parser.coordinates):
            masses, intensities = parser.getspectrum(idx)
            mzs.append(np.asarray(masses))
            rows.append(np.asarray(intensities))
            coords.append((x, y))
        all_mz = np.concatenate(mzs)
        # 1 mDa binning keeps the matrix tractable while retaining mass accuracy.
        grid = np.unique(np.round(all_mz, 3))
        mat = np.zeros((len(grid), len(rows)), dtype=float)
        for j, (m, intens) in enumerate(zip(mzs, rows)):
            pos = np.searchsorted(grid, np.round(m, 3))
            mat[pos, j] = intens
        peaks = [f"mz_{m:.3f}" for m in grid]
        expr = pd.DataFrame(mat.T, index=[str(i) for i in range(len(rows))], columns=peaks)
        coords_df = pd.DataFrame(coords, index=expr.index, columns=["x", "y"])
        return expr, coords_df

    df = pd.read_csv(path, sep=None, engine="python")
    if not _looks_like_coords(df):
        raise ValueError(f"{path} has no 'x'/'y' columns")
    coords = df[["x", "y"]].astype(float).copy()
    expr = df.drop(columns=["x", "y"]).copy()
    expr.index = df.index.astype(str)
    coords.index = expr.index
    return expr, coords


def read_prior_edges(path: str | Path) -> pd.DataFrame:
    """Read a gene--metabolite prior edge table.

    Required columns: ``gene``, ``metabolite``; optional ``weight`` and
    ``organism``. Duplicate edges are collapsed by summing weights.
    """
    df = pd.read_csv(path, sep=None, engine="python")
    needed = {"gene", "metabolite"}
    if not needed.issubset(df.columns):
        raise ValueError(f"prior table must contain {sorted(needed)}")
    if "weight" not in df.columns:
        df["weight"] = 1.0
    if "organism" in df.columns:
        df = df.drop(columns=["organism"])
    return (df.groupby(["gene", "metabolite"], as_index=False)["weight"]
              .sum().sort_values(["gene", "metabolite"]).reset_index(drop=True))
