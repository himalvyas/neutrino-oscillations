"""Independent Poisson calculations and recovery checks."""

from unittest import TestCase

import numpy as np

from oscillations.inference import Fit, baseline_check, fit, fitted_means, repeated_fits
from oscillations.model import AMPLITUDE, SPLITTING, Experiment


def poisson_deviance(observed, means):
    # Direct Poisson reference including the zero-count limit.
    result = 0.0
    for count, expectation in zip(observed, means, strict=True):
        result += expectation - count
        if count:
            result += count * np.log(count / expectation)
    return 2 * result


class Inference(TestCase):
    def setUp(self):
        self.exp = Experiment()

    def test_expected_counts_recover_off_centre_parameters(self):
        near, far = self.exp.expected(amplitude=0.72, splitting=0.00312)
        result = fit(self.exp, near, far, stride=4)
        self.assertEqual(result.best, (0.72, 0.00312))
        self.assertAlmostEqual(result.deviance.min(), 0.0, places=8)

    def test_profile_matches_two_direct_poisson_likelihoods_with_empty_bins(self):
        n, f = self.exp.sample(5)
        n[:2], f[:2] = 0, 0
        n[3] = 0
        self.assertGreater(f[3], 0)
        result = fit(self.exp, n, f, stride=4)
        self.assertTrue(np.isfinite(result.deviance).all())
        nhat, fhat = fitted_means(self.exp, n, f, result)
        np.testing.assert_allclose(nhat + fhat, n + f)
        direct = poisson_deviance(n, nhat) + poisson_deviance(f, fhat)
        self.assertAlmostEqual(direct, result.deviance.min(), places=8)
        shifted = poisson_deviance(n, 1.05 * nhat) + poisson_deviance(f, 1.05 * fhat)
        self.assertGreater(shifted, direct)

    def test_without_mixing_splitting_is_unidentifiable(self):
        result = fit(self.exp, *self.exp.expected(amplitude=0), stride=4)
        np.testing.assert_allclose(result.deviance[0], 0.0, atol=1e-8)
        self.assertEqual(
            result.summary()["splitting_eV2_profile_delta_le_1"], [[0.0005, 0.0045]]
        )

    def test_disjoint_profile_and_boundary_are_retained(self):
        result = Fit(
            np.array([0.0, 0.5, 1.0]),
            np.array([0.001, 0.002]),
            np.array([[0.0, 3.0], [3.0, 4.0], [2.0, 1.0]]),
        )
        self.assertEqual(
            result.summary()["amplitude_profile_delta_le_1"], [[0.0, 0.0], [1.0, 1.0]]
        )

    def test_reject_inconsistent_or_empty_counts(self):
        n, f = self.exp.sample()
        for invalid in (n[:-1], -n, np.full(36, np.nan), np.full(36, np.inf)):
            with self.assertRaises(ValueError):
                fit(self.exp, invalid, f)
        with self.assertRaises(ValueError):
            fit(self.exp, np.zeros(36), np.zeros(36))

    def test_seeded_sample_and_grid_refinement(self):
        n, f = self.exp.sample()
        result = fit(self.exp, n, f)
        coarse = fit(self.exp, n, f, stride=4)
        self.assertEqual((n.sum(), f.sum()), (24118, 763))
        self.assertEqual(result.best, (0.9, 0.00246))
        self.assertAlmostEqual(result.deviance.min(), 32.05262896035, places=7)
        np.testing.assert_allclose(
            result.deviance[::4, ::4], coarse.deviance, atol=1e-8
        )
        self.assertLessEqual(result.deviance.min(), coarse.deviance.min() + 1e-8)

    def test_distance_check_recovers_true_and_artificial_splittings(self):
        for row in baseline_check():
            self.assertEqual(row["matched_amplitude"], AMPLITUDE)
            self.assertEqual(row["matched_splitting_eV2"], SPLITTING)
            self.assertAlmostEqual(
                row["fixed_1000km_splitting_eV2"],
                SPLITTING * row["generated_km"] / 1000,
                places=12,
            )

    def test_recovery_across_independent_draws(self):
        rows = repeated_fits(self.exp, range(8))
        self.assertGreater(len({r["far_events"] for r in rows}), 1)
        self.assertLess(abs(np.mean([r["amplitude"] for r in rows]) - AMPLITUDE), 0.02)
        self.assertLess(
            abs(np.mean([r["splitting_eV2"] for r in rows]) - SPLITTING), 0.00006
        )
