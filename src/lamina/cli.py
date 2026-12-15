"""Command-line interface: lamina simulate | lamina benchmark | lamina run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .io import read_st, read_msi, read_prior_edges
from .prior import GeneMetabolitePrior
from .registration import align_sections
from .model import LaminaModel, map_msi_to_st
from .niche import find_niches, niche_markers
from .evaluate import simulate_pair, benchmark
from .deconfound import spatial_basis, spatial_permutation_test


def main(argv=None) -> int:
    from . import __version__

    p = argparse.ArgumentParser(prog="lamina", description=__doc__)
    p.add_argument("--version", action="version",
                   version=f"lamina {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    ps = sub.add_parser("simulate", help="write a simulated benchmark dataset")
    ps.add_argument("--out", required=True)
    ps.add_argument("--seed", type=int, default=0)

    pb = sub.add_parser("benchmark", help="run method comparison on simulated data")
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--out", default=None)

    pr = sub.add_parser("run", help="run LAMINA on paired ST/MSI tables")
    pr.add_argument("--st", required=True, help="CSV with x,y and gene columns")
    pr.add_argument("--msi", required=True, help="CSV with x,y and peak columns")
    pr.add_argument("--edges", default=None, help="gene,metabolite[,weight] CSV")
    pr.add_argument("--metabolites", default=None,
                    help="optional table with mz/name/mass for m/z annotation")
    pr.add_argument("--ppm", type=float, default=10.0)
    pr.add_argument("--n-factors", type=int, default=6)
    pr.add_argument("--n-niches", type=int, default=5)
    pr.add_argument("--out", required=True)

    args = p.parse_args(argv)

    if args.command == "simulate":
        out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
        sim = simulate_pair(seed=args.seed)
        for key in ["st", "msi", "coords_st", "coords_msi", "true_correspondence"]:
            sim[key].to_csv(out / f"{key}.csv")
        sim["prior"].edges.to_csv(out / "prior_edges.csv", index=False)
        sim["true_domains"].to_csv(out / "true_domains.csv")
        print(f"wrote simulated benchmark to {out}")
        return 0

    if args.command == "benchmark":
        res = benchmark(seed=args.seed, verbose=True)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            res.to_csv(args.out, index=False)
        return 0

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    X, Cs = read_st(args.st)
    Yp, Cm = read_msi(args.msi)
    if args.metabolites:
        from .annotation import AdductTable, annotate_peaks, project_to_metabolites
        mets = pd.read_csv(args.metabolites)
        mz = [float(c.split("_")[-1]) if c.startswith("mz_") else float(c)
              for c in Yp.columns]
        Q, info = annotate_peaks(mz, mets, AdductTable(+1), ppm=args.ppm)
        Q.index = Yp.columns
        Y = project_to_metabolites(Yp, Q)
        info.to_csv(out / "annotation.csv")
    else:
        Y = Yp

    if args.edges:
        edges = read_prior_edges(args.edges)
        prior = GeneMetabolitePrior.from_edges(edges, X.columns, Y.columns)
    else:
        prior = GeneMetabolitePrior(pd.DataFrame(
            np.ones((X.shape[1], Y.shape[1])), index=X.columns, columns=Y.columns))

    al = align_sections(Cs, X.to_numpy(float), Cm, Y.to_numpy(float),
                        bridge=prior.row_normalized)
    Yspots = map_msi_to_st(Y, al.correspondence)
    fit = LaminaModel(n_factors=args.n_factors).fit(X, Yspots, Cs, prior=prior)
    labels = find_niches(fit, Cs, n_niches=args.n_niches)
    markers = niche_markers(X, labels)
    perm = spatial_permutation_test(X.to_numpy(float), Yspots.to_numpy(float), Cs,
                                    n_perm=99)
    summary = fit.summary()
    summary["spatial_permutation"] = perm
    summary["alignment"] = al.diagnostics
    fit.z.to_csv(out / "latent_factors.csv")
    fit.coupling.to_csv(out / "coupling.csv")
    if fit.conditional_coupling is not None:
        fit.conditional_coupling.to_csv(out / "conditional_coupling.csv")
    labels.to_csv(out / "niches.csv")
    markers.to_csv(out / "markers.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
