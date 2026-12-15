"""Unit tests for LAMINA (stdlib unittest, no pytest required)."""
import unittest
import numpy as np
import pandas as pd

from lamina import (
    AdductTable, annotate_peaks, project_to_metabolites,
    procrustes_2d, tps_warp, fit_tps, sinkhorn, align_sections,
    GeneMetabolitePrior, toy_pathway_prior, normalize_prior,
    spatial_basis, residualize, spatial_permutation_test,
    LaminaModel, find_niches, simulate_pair, benchmark, map_msi_to_st,
)


class TestAnnotation(unittest.TestCase):
    def test_adduct_assignment(self):
        mets = pd.DataFrame({"name": ["glucose", "lactate"],
                             "mass": [180.063388, 90.031634], "level": [1, 2]})
        Q, info = annotate_peaks([181.0707, 91.0389], mets, AdductTable(+1), ppm=10)
        self.assertEqual(Q.shape, (2, 2))
        self.assertTrue(np.allclose(Q.sum(axis=1), 1.0))
        self.assertEqual(info.loc["mz_181.0707", "best_metabolite"], "glucose")
        self.assertEqual(info.loc["mz_181.0707", "best_adduct"], "[M+H]+")

    def test_projection(self):
        Y = np.array([[1.0, 2.0], [3.0, 4.0]])
        Q = np.array([[0.8, 0.2], [0.5, 0.5]])
        out = project_to_metabolites(Y, Q)
        np.testing.assert_allclose(out.to_numpy(), Y @ Q)


class TestRegistration(unittest.TestCase):
    def test_procrustes_recovers_transform(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(40, 2)) * 5 + 3
        A = np.array([[0.8, -0.6], [0.6, 0.8]])
        Y = X @ A.T * 1.4 + np.array([7, -2])
        fit = procrustes_2d(X, Y)
        np.testing.assert_allclose(fit["transform"](X), Y, atol=1e-6)

    def test_sinkhorn_marginals(self):
        rng = np.random.default_rng(2)
        C = rng.random((12, 9))
        T = sinkhorn(C, reg=0.1, n_iter=1000)
        np.testing.assert_allclose(T.sum(axis=1), 1 / 12, atol=2e-3)
        np.testing.assert_allclose(T.sum(axis=0), 1 / 9, atol=2e-3)

    def test_tps_exact_at_landmarks(self):
        src = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
        tgt = src + np.array([[0.1, 0.], [0., 0.2], [-0.1, 0.], [0., -0.2]])
        fit = fit_tps(src, tgt, lam=1e-8)
        np.testing.assert_allclose(tps_warp(src, fit), tgt, atol=1e-4)

    def test_align_sections_partial(self):
        sim = simulate_pair(seed=3, n_x=8, n_y=6, n_genes=12, n_mets=10)
        al = align_sections(sim["coords_st"], sim["st"].to_numpy(),
                            sim["coords_msi"], sim["msi"].to_numpy(),
                            bridge=sim["prior"].row_normalized, seed=3)
        self.assertEqual(al.correspondence.shape,
                         (len(sim["st"]), len(sim["msi"])))
        self.assertIn("mean_correspondence_distance", al.diagnostics)


class TestPrior(unittest.TestCase):
    def test_prior_operators(self):
        prior = toy_pathway_prior([f"g{i}" for i in range(8)],
                                  [f"m{i}" for i in range(6)], seed=0)
        self.assertEqual(prior.array.shape, (8, 6))
        np.testing.assert_allclose(prior.row_normalized.sum(axis=1),
                                   np.where(prior.array.sum(1) > 0, 1, 0))
        self.assertEqual(prior.laplacian().shape, (6, 6))


class TestDeconfound(unittest.TestCase):
    def test_residualize_removes_linear_field(self):
        rng = np.random.default_rng(4)
        S = rng.normal(size=(50, 2))
        X = S @ np.array([[2., 0.], [0., 3.]]) + rng.normal(0, .01, (50, 2))
        R = residualize(X, S)
        self.assertLess(np.abs(R).max(), 0.05)

    def test_spatial_basis_shape(self):
        C = pd.DataFrame(np.random.default_rng(5).normal(size=(30, 2)),
                         columns=["x", "y"])
        self.assertEqual(spatial_basis(C, 4).shape, (30, 4))


class TestModel(unittest.TestCase):
    def test_fit_converges_and_reconstructs(self):
        sim = simulate_pair(seed=6, n_x=10, n_y=8, n_genes=20, n_mets=14)
        X, Y, C = sim["st"], sim["msi"], sim["coords_st"]
        al = align_sections(C, X.to_numpy(), sim["coords_msi"], Y.to_numpy(),
                            bridge=sim["prior"].row_normalized, seed=6)
        Ys = map_msi_to_st(Y, al.correspondence)
        fit = LaminaModel(n_factors=3, n_iter=120).fit(X, Ys, C, prior=sim["prior"])
        self.assertEqual(fit.z.shape, (len(X), 3))
        self.assertGreater(fit.variance_explained["st"], 0.15)
        self.assertGreater(fit.variance_explained["msi"], 0.1)
        self.assertEqual(fit.coupling.shape, (X.shape[1], Y.shape[1]))
        labels = find_niches(fit, C, n_niches=3, seed=0)
        self.assertEqual(len(labels), len(X))

    def test_serial_sections_joint_fit(self):
        sim = simulate_pair(seed=7, n_x=8, n_y=6, n_genes=12, n_mets=10)
        X = sim["st"].to_numpy()
        Y = sim["msi"].to_numpy()[:len(X)]
        C = sim["coords_st"]
        sections = [{"X": X, "Y": Y, "coords": C},
                    {"X": X + np.random.default_rng(1).normal(0, .1, X.shape),
                     "Y": Y + np.random.default_rng(2).normal(0, .1, Y.shape),
                     "coords": C}]
        fit = LaminaModel(n_factors=2, n_iter=60).fit_serial_sections(
            sections, prior=sim["prior"])
        self.assertEqual(len(fit.z), 2 * len(X))


class TestBenchmark(unittest.TestCase):
    def test_benchmark_runs(self):
        res = benchmark(seed=8)
        self.assertEqual(len(res), 4)
        self.assertIn("coupling_AUPRC", res.columns)
        self.assertTrue(np.isfinite(res["coupling_AUPRC"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
