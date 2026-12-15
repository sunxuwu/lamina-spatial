# Changelog

All notable changes to LAMINA are documented here. Versioning follows
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-15

Initial public release accompanying the LAMINA manuscript.

### Added

- m/z annotation with posterior propagation over adducts and an explicit
  `UNANNOTATED` channel.
- Biochemical-prior-bridged partial optimal-transport section alignment
  (centroid/affine + TPS + entropic OT with unmatched mass).
- Nyström RBF spatial deconfounding and torus-shift permutation calibration.
- Knowledge-anchored coupled factor model with conditional gene-metabolite
  coupling scores.
- Serial-section joint fitting, niche detection and marker extraction.
- Ground-truthed simulators (cortex-like, leaf-like, tumour-boundary) and
  algorithmic surrogates of nearest, MAGPIE, haCCA and SpatialMETA workflows.
- Readers for CSV, `.h5ad` (optional) and imzML (optional).
- Python API, `lamina` command-line interface, unit tests and an end-to-end demo.
- Zenodo deposition metadata (`.zenodo.json`) and `CITATION.cff`.

### Notes

- Metabolite identities derived from accurate mass are level-3 putative
  annotations, not chemical identifications.
- Results on real tissue are reported in the accompanying manuscript; the
  simulated benchmark is proof-of-principle only.
