"""LAMINA: serial-section aware spatial transcriptomics / metabolomics integration.

LAMINA = Layered Annotation-aware Multi-omics iNtegration with Alignment.

Design goals
------------
1. Treat consecutive sections as *joint observations of one tissue*, not as
   independent pairwise registration problems.
2. Propagate mass-spectrometry annotation ambiguity instead of silently
   assigning one metabolite to each m/z peak.
3. Anchor cross-modal coupling in a biochemical prior graph (gene -> enzyme ->
   reaction -> metabolite) so that correlated-but-unrelated features are not
   mistaken for regulation.
4. Explicitly remove smooth anatomical and composition-driven confounding and
   calibrate significance with spatial null models.
5. Remain lightweight: only numpy / scipy / pandas / scikit-learn / matplotlib.

Quick start
-----------
    from lamina import LaminaModel, simulate_pair, benchmark
    result = simulate_pair(seed=0)
    fit = LaminaModel(n_factors=6).fit(result["st"], result["msi"],
                                       prior=result["prior"],
                                       coords=result["coords_st"])
"""

from .annotation import AdductTable, annotate_peaks, project_to_metabolites
from .registration import (
    procrustes_2d,
    fit_tps,
    tps_warp,
    sinkhorn,
    align_sections,
    SectionAlignment,
)
from .prior import GeneMetabolitePrior, toy_pathway_prior, normalize_prior
from .deconfound import (
    spatial_basis,
    residualize,
    partial_coupling,
    spatial_permutation_test,
)
from .model import LaminaModel, LaminaFit, map_msi_to_st, spatial_graph
from .niche import find_niches, niche_markers
from .evaluate import simulate_pair, benchmark, alignment_metrics
from .simulate import (simulate_cohort, simulate_cortex, simulate_plant,
                       simulate_tumour)
from .baselines import run_baseline
from .realdata import (read_h5ad_matrix, annotate_real_peaks,
                       build_real_prior, METABOLITE_PANEL, GENE_MODULES)
from .io import read_st, read_msi, read_prior_edges
from .visualize import plot_domains, plot_coupling, plot_alignment, plot_objective

__version__ = "0.1.0"
__all__ = [
    "AdductTable", "annotate_peaks", "project_to_metabolites",
    "procrustes_2d", "fit_tps", "tps_warp", "sinkhorn", "align_sections", "SectionAlignment",
    "GeneMetabolitePrior", "toy_pathway_prior", "normalize_prior",
    "spatial_basis", "residualize", "partial_coupling", "spatial_permutation_test",
    "LaminaModel", "LaminaFit", "map_msi_to_st", "spatial_graph",
    "find_niches", "niche_markers",
    "simulate_pair", "benchmark", "alignment_metrics",
    "simulate_cohort", "simulate_cortex", "simulate_plant", "simulate_tumour",
    "run_baseline",
    "read_h5ad_matrix", "annotate_real_peaks", "build_real_prior",
    "METABOLITE_PANEL", "GENE_MODULES",
    "read_st", "read_msi", "read_prior_edges",
    "plot_domains", "plot_coupling", "plot_alignment", "plot_objective",
]
