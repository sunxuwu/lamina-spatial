# LAMINA

**La**yered **A**nnotation-aware **M**ulti-omics **iN**tegration with **A**lignment

Knowledge-anchored, deformation-aware, deconfounded integration of serial-section
spatial transcriptomics (ST) and spatial metabolomics (MSI/SM).

> **Public release identifiers:** source repository `https://github.com/sunxuwu/lamina-spatial`; archived
> software DOI `10.5281/zenodo.25222606`; PyPI project `https://pypi.org/project/lamina-spatial`.
> The remaining DOI/PyPI placeholders are replaced by `analysis/finalize_release.py`
> after the Zenodo record is created. See `PUBLISHING.md`.

## Why LAMINA

Existing ST–SM tools (SpatialMETA, MAGPIE, SpaMTP, haCCA, LYNX, soFusion) mainly
perform **registration → resolution harmonisation → unsupervised joint
embedding**. They do not:

1. model consecutive sections **jointly** as repeated observations of one tissue;
2. propagate **m/z annotation ambiguity** (isomers/adducts) into downstream statistics;
3. constrain cross-modal coupling with a **biochemical prior graph**;
4. remove **anatomical/composition confounding** before calling gene–metabolite links;
5. calibrate significance with a **spatially structured null**.

LAMINA adds all five. On a five-seed ground-truthed simulation the mean coupling
AUPRC was **0.429**, versus **0.138** for the strongest algorithmic surrogate
(3.1×); the planted confounded-pair score fell from 2.406 to 0.045 (98.1%).
These are proof-of-principle simulation results, not claims about real tissue.
On four public human ccRCC sections LAMINA's top-100 couplings were enriched
4.2–8.4× for curated prior edges, while surrogates reached at most 2.8×;
split-half reproducibility was 0.405–0.86.

The advantage on already co-registered real sections is **conditional molecular
pattern matching and confounding control**, not geometric registration — the
source study had already re-assigned the MSI pixels to the ST lattice.

## Installation

```bash
pip install lamina-spatial                 # after the PyPI release
pip install "lamina-spatial[h5ad,imzml]"   # optional readers
```

From a source checkout:

```bash
pip install -e .
python -m unittest discover -s tests -v
```

Only `numpy`, `scipy`, `pandas`, `scikit-learn` and `matplotlib` are required.
`torch` is deliberately avoided: the model uses closed-form alternating least
squares and runs on a laptop.

## Quick start

```python
from lamina import (
    simulate_pair, align_sections, map_msi_to_st,
    LaminaModel, find_niches, spatial_permutation_test,
)
from lamina.prior import normalize_prior

sim = simulate_pair(seed=42)
X, Y = sim["st"], sim["msi"]
Cs, Cm = sim["coords_st"], sim["coords_msi"]

al = align_sections(Cs, X.to_numpy(), Cm, Y.to_numpy(),
                    bridge=normalize_prior(sim["prior"], "row"))
Yspots = map_msi_to_st(Y, al.correspondence)

fit = LaminaModel(n_factors=4, lambda_p=1.5).fit(X, Yspots, Cs, prior=sim["prior"])
fit.conditional_coupling          # gene x metabolite, prior-boosted partial correlation
fit.coupling                      # latent-factor cosine similarity
niches = find_niches(fit, Cs, n_niches=4)
perm = spatial_permutation_test(X.to_numpy(), Yspots.to_numpy(), Cs, n_perm=199)
```

Command line:

```bash
lamina simulate --out demo_data --seed 0
lamina benchmark --seed 0 --out benchmark.csv
lamina run --st st.csv --msi msi.csv --edges prior_edges.csv --out results/
lamina --version
```

End-to-end demo with figures:

```bash
python examples/run_demo.py
```

Multi-cohort study and published-workflow comparison:

```python
from lamina import simulate_cortex, simulate_plant, simulate_tumour, run_baseline
cohort = simulate_plant(seed=2, n_sections=3)   # cortex / plant / tumour
sec = cohort["sections"][0]
for method in ["nearest", "magpie_like", "hacca_like",
               "spatialmeta_like", "lamina_full"]:
    result = run_baseline(method, sec["st"], sec["msi"], sec["coords_st"],
                          sec["coords_msi"], prior=cohort["prior"],
                          truth_coupling=cohort["true_coupling"],
                          truth_domains=sec["true_domains"], seed=2)
    print(method, result["AUPRC"], result["ARI"])
```

Real paired ST–MSI data (requires `anndata` and `h5py`):

```python
from lamina import (read_h5ad_matrix, annotate_real_peaks,
                    build_real_prior, align_sections, map_msi_to_st,
                    LaminaModel, normalize_prior)
X, Cs, _ = read_h5ad_matrix("adata_ST_Y7_T_raw.h5ad", modality="st")
Yp, Cm, _ = read_h5ad_matrix("adata_SM_Y7_T_raw.aligned.h5ad",
                             modality="msi", feature_type="SM_pos")
Y, ann, Q = annotate_real_peaks(Yp)
prior, edges = build_real_prior(X, Y)
al = align_sections(Cs, X.to_numpy(), Cm, Y.to_numpy(),
                    bridge=normalize_prior(prior, "row"))
fit = LaminaModel(n_factors=6).fit(X, map_msi_to_st(Y, al.correspondence),
                                   Cs, prior=prior)
```

Source data: Tian et al., *Nat Commun* 2025, doi:10.1038/s41467-025-63915-z;
Zenodo record 14986870, doi:10.5281/zenodo.14986870. Y7_T is human clear-cell
renal cell carcinoma (immune subtype IM2; Hu et al., *Nat Genet* 2024,
doi:10.1038/s41588-024-01662-5). All m/z identities are level-3 putative
annotations.

## Modules

| Module | Role |
|---|---|
| `io` | ST/MSI/prior readers (CSV, optional `.h5ad` and imzML) |
| `annotation` | adduct-aware posterior over m/z candidates, soft projection to metabolites, explicit unannotated channel |
| `prior` | gene–metabolite knowledge graph, normalisation, graph Laplacian |
| `registration` | centroid/affine + TPS + entropic OT with partial (unmatched) alignment |
| `deconfound` | RBF spatial nuisance basis, residualisation, torus-shift permutation test |
| `model` | coupled factor model with spatial proximity and soft knowledge anchoring |
| `niche` | metabolic–transcriptional niche detection and markers |
| `evaluate` | simulator with known deformation and three coupling classes; benchmarks |
| `visualize` | alignment, niche, coupling and convergence plots |
| `simulate` | three serial-section cohorts with ground truth (cortex / plant / tumour) |
| `baselines` | algorithmic surrogates of nearest, MAGPIE, haCCA and SpatialMETA workflows |
| `realdata` | `.h5ad` reader and curated human-ccRCC metabolite / prior panel |
| `cli` | `--version`, `simulate`, `benchmark`, `run` |

## Input format

Minimal ST table:

```csv
,x,y,G1,G2,G3
S0,10.2,8.1,3,0,12
S1,11.0,8.4,1,2,9
```

Minimal MSI table: same shape with peak columns (`mz_123.045`, ...). The CLI can
optionally convert peaks to metabolites given a `--metabolites` table with
`name,mass[,level]` columns.

## Caveats

* MSI metabolite annotation at m/z level is **not** chemical identification.
  Report MSI identification levels and confirm key metabolites with MS/MS,
  standards or ion mobility.
* `deconfound=True` removes broad spatial fields; use `deconfound=False` when the
  scientific target is anatomical domain detection rather than conditional
  gene–metabolite coupling.
* Serial sections are biological replicates of a tissue, not technical
  replicates; claims require cross-section and cross-sample replication.

## Reproduction of the published analysis

The analysis scripts and figure generators used in the manuscript live in the
project's `analysis/` directory; the archived release contains the package only.
A full reproduction uses the public SpatialMETA deposition (Zenodo 14986870):

```bash
python examples/run_demo.py
python -m unittest discover -s tests -v
```

The manuscript's Code availability section lists every analysis script and the
42-sheet supplementary workbook.

## Citation

If you use LAMINA, cite the archived software release
(`10.5281/zenodo.25222606`, version 0.1.0) and the accompanying manuscript. A machine-readable
citation is provided in `CITATION.cff`.

## Licence

MIT — see `LICENSE`.
