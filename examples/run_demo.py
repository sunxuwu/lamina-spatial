"""End-to-end demonstration on simulated serial sections.

Run:  python examples/run_demo.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

from lamina import (
    simulate_pair, align_sections, map_msi_to_st, LaminaModel,
    find_niches, niche_markers, spatial_permutation_test,
    plot_alignment, plot_domains, plot_coupling, plot_objective,
    normalize_prior,
)

OUT = Path(__file__).resolve().parent.parent.parent / "results" / "demo"
OUT.mkdir(parents=True, exist_ok=True)

sim = simulate_pair(seed=42)
X, Y = sim["st"], sim["msi"]
Cs, Cm = sim["coords_st"], sim["coords_msi"]
prior = sim["prior"]

print("1) Cross-modal registration ...")
al = align_sections(Cs, X.to_numpy(float), Cm, Y.to_numpy(float),
                    bridge=normalize_prior(prior, "row"), seed=42)
print("   ", al.diagnostics)

print("2) Aggregating MSI pixels to ST spots ...")
Yspots = map_msi_to_st(Y, al.correspondence)
print("   ", Yspots.shape)

print("3) Fitting LAMINA ...")
fit = LaminaModel(n_factors=4, lambda_p=1.5, lambda_s=0.4).fit(
    X, Yspots, Cs, prior=prior)
print("   ", fit.summary())

print("4) Spatial permutation calibration ...")
perm = spatial_permutation_test(X.to_numpy(float), Yspots.to_numpy(float), Cs,
                                n_perm=99, seed=42)
print("   ", perm)

print("5) Niche detection and markers ...")
labels = find_niches(fit, Cs, n_niches=4, seed=42)
markers = niche_markers(X, labels, top_n=3)
print(markers.head(12).to_string(index=False))

import matplotlib.pyplot as plt
fig, axs = plt.subplots(2, 2, figsize=(12, 9))
plot_alignment(al, Cs, Cm, ax=axs[0, 0])
plot_domains(fit, Cs, labels, ax=axs[0, 1])
plot_coupling(fit, top=10, ax=axs[1, 0])
plot_objective(fit, ax=axs[1, 1])
fig.tight_layout()
fig.savefig(OUT / "lamina_demo.png", dpi=150)

fit.z.to_csv(OUT / "latent_factors.csv")
fit.coupling.to_csv(OUT / "coupling.csv")
labels.to_csv(OUT / "niches.csv")
markers.to_csv(OUT / "markers.csv", index=False)
print(f"Outputs written to {OUT}")
