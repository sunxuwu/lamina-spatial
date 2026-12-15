"""Loaders and priors for the public SpatialMETA mouse-brain cohort.

Source (exact accessions are recorded in Supplementary Table 1):
    Tian et al., Nature Communications 16, 8855 (2025),
    doi:10.1038/s41467-025-63915-z
    Zenodo record 14986870, doi:10.5281/zenodo.14986870
      adata_ST_Y7_T_raw.h5ad
      adata_SM_Y7_T_raw.aligned.h5ad

The metabolite panel below is a *putative, level-3* accurate-mass panel.  It is
used only to demonstrate probabilistic m/z annotation; no claim of confirmed
metabolite identity is made.  The gene set -> metabolite module prior is a
curation of canonical KEGG/Recon reactions and is supplied as an explicit,
auditable edge list.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import anndata as ad
from .annotation import AdductTable, annotate_peaks, project_to_metabolites
from .prior import GeneMetabolitePrior

# Putative brain metabolites, neutral monoisotopic mass (Da), MSI level 3.
METABOLITE_PANEL = pd.DataFrame([
    ("Glucose",        180.06339), ("Myo-inositol",    180.06339),
    ("Lactate",         90.03169), ("Pyruvate",        88.01604),
    ("Citrate",        192.02700), ("Malate",         134.02152),
    ("Succinate",      118.02661), ("Fumarate",       116.01101),
    ("Oxaloacetate",   132.01605), ("Glutamate",      147.05316),
    ("Glutamine",      146.06914), ("GABA",           103.06333),
    ("Glycine",         75.03203), ("Alanine",         89.04768),
    ("Serine",         105.04259), ("Lysine",         146.10553),
    ("Arginine",       174.11168), ("Taurine",        125.01466),
    ("Creatine",       131.06948), ("NAA",            129.04259),
    ("Ascorbate",      176.03209), ("Carnitine",      161.10519),
    ("Acetylcarnitine",203.11576), ("Cholesterol",    386.35490),
    ("Palmitate",      256.24023), ("Oleate",         282.25588),
    ("Linoleate",      280.24023), ("Arachidonate",   304.24023),
    ("DHA",            328.24023), ("Sphingosine",    299.28243),
    ("Ceramide_d18_1_16_0", 537.51214), ("SM_d18_1_16_0", 702.56760),
    ("PC_34_1",        759.57810), ("PE_34_1",        717.53090),
    ("ATP",            507.18102), ("ADP",           427.02941),
    ("AMP",            347.06308), ("NAD+",          663.10913),
    ("NADH",           665.12478), ("CoA",           767.11520),
    ("Serotonin",      176.09496), ("Dopamine",      153.07898),
    ("Histamine",      111.07965), ("Retinoate",     300.20893),
    ("alpha-Tocopherol",430.38108),
], columns=["name", "mass"])
METABOLITE_PANEL["level"] = 3

# Curated gene-set -> metabolite modules (KEGG/Recon semantics).
GENE_MODULES = {
    "glycolysis": (["GAPDH", "PGK1", "ENO1", "PKM", "LDHA", "SLC2A1", "HK1", "PFKP"],
                   ["Glucose", "Lactate", "Pyruvate"]),
    "TCA": (["CS", "IDH1", "OGDH", "SDHA", "FH", "MDH1", "ACO2"],
            ["Citrate", "Malate", "Succinate", "Fumarate", "Oxaloacetate"]),
    "glutamate_GABA": (["GLS", "GAD1", "GAD2", "GLUL", "SLC17A7", "SLC1A2", "ABAT"],
                       ["Glutamate", "Glutamine", "GABA"]),
    "lipid": (["FASN", "ACACA", "SCD1", "PLIN2", "APOE", "ACAT2", "LDLR"],
              ["Palmitate", "Oleate", "Cholesterol", "PC_34_1", "PE_34_1"]),
    "energy": (["ATP5F1A", "NDUFA4", "COX4I1", "AK1", "ATP1A1", "SLC25A4"],
               ["ATP", "ADP", "AMP", "NAD+", "NADH"]),
    "carnitine": (["CPT1A", "SLC25A20", "CRAT", "ACADM"],
                  ["Carnitine", "Acetylcarnitine"]),
    "aminoacid": (["SLC7A5", "SLC38A1", "GOT1", "GPT", "SHMT1"],
                  ["Glycine", "Alanine", "Serine", "Lysine", "Arginine", "Taurine"]),
}


def read_h5ad_matrix(path, modality="auto", max_obs=1200, max_features=250,
                     seed=0, coord_key="auto", feature_type=None,
                     force_genes=None):
    """Load a SpatialMETA h5ad and return (matrix, coords, metadata)."""
    a = ad.read_h5ad(path, backed="r")
    var_names = np.asarray(a.var_names.astype(str))
    if modality == "auto":
        typ = a.var["type"].astype(str).iloc[0] if "type" in a.var.columns else ""
        modality = "msi" if typ.startswith("SM") else "st"
    if feature_type is not None and "type" in a.var.columns:
        keep = (a.var["type"].astype(str) == feature_type).to_numpy()
        if keep.sum() >= 10:
            var_names = var_names[keep]
        else:
            keep = np.ones(a.n_vars, dtype=bool)
    if coord_key == "auto":
        keys = [k for k in a.obsm.keys() if "spatial" in k]
        coord_key = "spatial_transformed" if "spatial_transformed" in keys else (
            "spatial_normalized" if "spatial_normalized" in keys else "spatial")
    coords = np.asarray(a.obsm[coord_key], float)[:, :2]
    n_obs, n_feat = a.X.shape
    rng = np.random.default_rng(seed)
    if n_obs > max_obs:
        obs_sel = np.sort(rng.choice(n_obs, max_obs, replace=False))
    else:
        obs_sel = np.arange(n_obs)
    # Backed AnnData returns a SparseDataset that only supports row slicing;
    # materialise the selected rows, then select features by variance.
    block = a.X[obs_sel]
    if feature_type is not None and "type" in a.var.columns and keep.sum() < a.n_vars:
        block = block[:, keep]
    dense = block.toarray() if hasattr(block, "toarray") else np.asarray(block)
    n_feat = dense.shape[1]
    var = np.nanvar(dense, axis=0)
    var[np.isnan(var)] = 0
    feat_sel = list(np.argsort(var)[::-1][:min(max_features, n_feat)])
    if force_genes:
        name_to_i = {str(n): i for i, n in enumerate(var_names)}
        for g in force_genes:
            if g in name_to_i and name_to_i[g] not in feat_sel:
                feat_sel.append(name_to_i[g])
    feat_sel = np.sort(np.array(feat_sel, dtype=int))
    M = dense[:, feat_sel]
    idx = np.asarray(a.obs_names.astype(str))[obs_sel]
    out = pd.DataFrame(M, index=idx, columns=var_names[feat_sel])
    C = pd.DataFrame(coords[obs_sel], index=idx, columns=["x", "y"])
    meta = {"path": str(path), "modality": modality, "n_obs_total": int(n_obs),
            "n_features_total": int(n_feat), "coord_key": coord_key,
            "selected_features": int(len(feat_sel))}
    a.file.close()
    return out, C, meta


def annotate_real_peaks(msi: pd.DataFrame, ppm=10.0, unknown_weight=.15):
    """Probabilistic m/z annotation; returns soft Q and annotation table."""
    mz = np.array([float(c) for c in msi.columns])
    Q, info = annotate_peaks(mz, METABOLITE_PANEL, AdductTable(+1),
                             ppm=ppm, unknown_weight=unknown_weight,
                             normalize=False)
    Q.columns = [f"met_{c}" for c in Q.columns]
    Ymet = project_to_metabolites(msi, Q, include_unknown=True)
    return Ymet, info, Q


def build_real_prior(st: pd.DataFrame, Ymet: pd.DataFrame) -> GeneMetabolitePrior:
    genes = list(st.columns)
    mets = [c for c in Ymet.columns if c != "UNANNOTATED"]
    edges = []
    for module, (gs, ms) in GENE_MODULES.items():
        for g in gs:
            if g not in genes:
                continue
            for m in ms:
                if f"met_{m}" in mets:
                    edges.append((g, f"met_{m}", module, 1.0))
    ed = pd.DataFrame(edges, columns=["gene", "metabolite", "module", "weight"])
    return GeneMetabolitePrior.from_edges(ed, genes, mets), ed
