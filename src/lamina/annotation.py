"""Probabilistic m/z annotation: keep ambiguity instead of hiding it.

Most spatial-metabolomics workflows assign a single metabolite to each peak.
That hard decision is irreversible: every downstream gene--metabolite
association inherits an unmeasured annotation error. LAMINA instead computes a
posterior distribution over candidate (metabolite, adduct) pairs for every m/z
and uses the soft membership matrix as an operator that projects peak
intensities into metabolite space.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Adduct:
    name: str
    multiplier: float  # multiples of neutral mass
    offset: float      # mass shift (Da), signed
    polarity: int      # +1 / -1
    prior: float = 1.0


class AdductTable:
    """Common ESI adducts used in MALDI/DESI MSI."""

    POSITIVE = (
        Adduct("[M+H]+", 1, 1.007276, +1, 1.0),
        Adduct("[M+Na]+", 1, 22.989218, +1, 0.7),
        Adduct("[M+K]+", 1, 38.963158, +1, 0.4),
        Adduct("[M+NH4]+", 1, 18.033825, +1, 0.5),
        Adduct("[2M+H]+", 2, 1.007276, +1, 0.2),
        Adduct("[M-H2O+H]+", 1, 1.007276 - 18.010565, +1, 0.3),
    )
    NEGATIVE = (
        Adduct("[M-H]-", 1, -1.007276, -1, 1.0),
        Adduct("[M+Cl]-", 1, 34.969402, -1, 0.5),
        Adduct("[M+FA-H]-", 1, 44.998201, -1, 0.5),
        Adduct("[2M-H]-", 2, -1.007276, -1, 0.2),
    )

    def __init__(self, polarity: int | str = 1):
        if isinstance(polarity, str):
            polarity = 1 if polarity.lower().startswith("pos") else -1
        if polarity not in (+1, -1):
            raise ValueError("polarity must be +1/-1 or 'positive'/'negative'")
        self.polarity = polarity
        self.adducts = list(self.POSITIVE if polarity == 1 else self.NEGATIVE)

    def extend(self, *adducts: Adduct) -> "AdductTable":
        self.adducts.extend(adducts)
        return self


def _level_weight(level: float | str | None) -> float:
    """MSI identification levels: 1 (standard-confirmed) .. 4 (unknown feature)."""
    if level is None or (isinstance(level, float) and np.isnan(level)):
        return 0.6
    try:
        lev = int(level)
    except (TypeError, ValueError):
        return 0.6
    return {1: 1.0, 2: 0.9, 3: 0.6, 4: 0.35}.get(lev, 0.5)


def annotate_peaks(mz: np.ndarray | pd.Series,
                   metabolites: pd.DataFrame,
                   table: AdductTable | None = None,
                   ppm: float = 10.0,
                   unknown_weight: float = 0.15,
                   normalize: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute P(candidate | peak) for every m/z.

    Parameters
    ----------
    mz : array of observed m/z values.
    metabolites : DataFrame with at least columns ``name`` and ``mass``
        (neutral monoisotopic mass). Optional ``level`` (MSI identification
        level) and ``formula``.
    table : adduct table; default positive-mode ESI.
    ppm : mass tolerance in parts per million.
    unknown_weight : prior mass assigned to an unannotated explanation. This
        prevents over-confident assignment when no formula matches.

    Returns
    -------
    Q : DataFrame (peaks x metabolites), rows sum to 1.
    info : DataFrame with best candidate, posterior, entropy and n_candidates.
    """
    if table is None:
        table = AdductTable(+1)
    mz = np.asarray(mz, dtype=float)
    names = metabolites["name"].astype(str).to_numpy()
    masses = metabolites["mass"].to_numpy(dtype=float)
    levels = (metabolites["level"].to_numpy() if "level" in metabolites.columns
              else np.full(len(names), np.nan))
    weights = np.array([_level_weight(v) for v in levels], dtype=float)

    Q = np.zeros((len(mz), len(names)), dtype=float)
    best_name = np.empty(len(mz), dtype=object)
    best_adduct = np.empty(len(mz), dtype=object)
    best_post = np.zeros(len(mz))
    best_err = np.full(len(mz), np.nan)
    unknown_mass = np.full(len(mz), 1.0)

    for i, observed in enumerate(mz):
        tol = ppm * observed * 1e-6
        scores = np.zeros(len(names))
        chosen_adduct = [None] * len(names)
        chosen_err = np.full(len(names), np.nan)
        for adduct in table.adducts:
            implied = (observed - adduct.offset) / adduct.multiplier
            if implied <= 0:
                continue
            err = np.abs(masses - implied)
            hit = err <= tol
            if not np.any(hit):
                continue
            # Gaussian mass error kernel in ppm units; stable for tiny tol.
            score = adduct.prior * np.exp(-0.5 * (err[hit] / max(tol, 1e-9)) ** 2)
            for j, s in zip(np.flatnonzero(hit), score):
                if s > scores[j]:
                    scores[j] = s
                    chosen_adduct[j] = adduct.name
                    chosen_err[j] = err[j]
        scores *= weights
        total = scores.sum() + unknown_weight
        posterior = scores / total
        unknown_mass[i] = unknown_weight / total
        row_sum = posterior.sum()
        if normalize:
            Q[i] = posterior / row_sum if row_sum > 0 else np.full(len(names), 1.0 / len(names))
        else:
            # Keep the unassigned mass explicit.  Downstream projection can then
            # preserve total ion intensity instead of silently redistributing
            # unannotatable peaks over annotated metabolites.
            Q[i] = posterior
        if scores.max(initial=0.0) > 0:
            j = int(np.argmax(scores))
            best_name[i] = names[j]
            best_adduct[i] = chosen_adduct[j]
            best_post[i] = posterior[j]
            best_err[i] = chosen_err[j]
        else:
            best_name[i] = "unannotated"
            best_adduct[i] = ""

    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -np.sum(np.where(Q > 0, Q * np.log(Q), 0.0), axis=1)
    n_cand = (Q > 1e-6).sum(axis=1)

    Q_df = pd.DataFrame(Q, index=[f"mz_{v:.4f}" for v in mz], columns=names)
    info = pd.DataFrame({
        "mz": mz,
        "best_metabolite": best_name,
        "best_adduct": best_adduct,
        "posterior": best_post,
        "ppm_error": best_err,
        "n_candidates": n_cand,
        "entropy": entropy,
        "max_posterior": Q.max(axis=1),
        "unknown_mass": unknown_mass,
    }, index=Q_df.index)
    return Q_df, info


def project_to_metabolites(intensity: pd.DataFrame | np.ndarray,
                           Q: pd.DataFrame | np.ndarray,
                           min_posterior: float = 0.0,
                           include_unknown: bool = False) -> pd.DataFrame:
    """Project peak intensities into metabolite space with soft memberships.

    ``Y_met = Y_peak @ Q``. Setting ``min_posterior`` zeroes weak memberships,
    which trades variance for bias; the default keeps the full posterior.
    """
    Y = np.asarray(intensity, dtype=float)
    Qa = np.asarray(Q, dtype=float).copy()
    if min_posterior > 0:
        Qa[Qa < min_posterior] = 0.0
        row = Qa.sum(axis=1, keepdims=True)
        Qa = np.divide(Qa, row, out=np.zeros_like(Qa), where=row > 0)
    Ym = Y @ Qa
    cols = list(Q.columns) if isinstance(Q, pd.DataFrame) else [f"met_{j}" for j in range(Qa.shape[1])]
    if include_unknown:
        unknown_per_peak = np.maximum(1.0 - Qa.sum(axis=1), 0.0)
        Ym = np.column_stack([Ym, Y @ unknown_per_peak])
        cols = list(cols) + ["UNANNOTATED"]
    idx = intensity.index if isinstance(intensity, pd.DataFrame) else None
    return pd.DataFrame(Ym, index=idx, columns=cols)
