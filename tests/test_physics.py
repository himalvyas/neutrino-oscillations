"""Unit, integration and identifiability checks for the synthetic beam."""

from unittest import TestCase

import numpy as np

from oscillations.model import AMPLITUDE, SPLITTING, Experiment, survival


class Physics(TestCase):
    def test_absence_of_oscillations(self):
        energy = np.array([1.2, 2.0, 3.6])
        for args in ((0.0, 1.0, SPLITTING), (735.0, 0.0, SPLITTING), (735.0, 1.0, 0.0)):
            np.testing.assert_array_equal(survival(energy, *args), 1.0)

    def test_first_dip_and_dimensions(self):
        # Independent phase check using 1.27 for km, GeV, eV².
        first_dip = 2 * 1.27 * SPLITTING * 1000 / np.pi
        self.assertAlmostEqual(survival(first_dip, 1000, AMPLITUDE, SPLITTING), 0.1)
        self.assertAlmostEqual(survival(first_dip / 2, 1000, AMPLITUDE, SPLITTING), 1.0)

    def test_scaling_distance_and_mass_inversely_is_invisible(self):
        energies = np.linspace(0.8, 4.4, 700)
        original = survival(energies, 1500.0, 0.91, 0.0020)
        rescaled = survival(energies, 1000.0, 0.91, 0.0030)
        np.testing.assert_allclose(original, rescaled, atol=1e-14)
        self.assertTrue(np.all((original >= 0) & (original <= 1)))

    def test_physical_domain(self):
        for invalid in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                survival(invalid, 1000, 1, 0.002)
            with self.assertRaises(ValueError):
                Experiment(exposure_ratio=invalid)
        for args in (
            (-3, 0.4, 0.001),
            (10, -0.3, 0.001),
            (10, 1.1, 0.001),
            (10, 0.4, -0.001),
        ):
            with self.assertRaises(ValueError):
                survival(1.0, *args)

    def test_integrated_survival_against_independent_midpoint_sum(self):
        exp = Experiment(baseline=1500)
        for i in (0, 13, 35):
            edges = np.linspace(*exp.edges[i : i + 2], num=10001)
            grid = (edges[1:] + edges[:-1]) / 2
            check = survival(grid, 1500, 1.0, 0.0045).mean()
            self.assertAlmostEqual(1 - exp.kernel(0.0045)[0, i], check, places=8)

    def test_quadrature_convergence_across_grid(self):
        exp = Experiment()
        masses = np.linspace(0.5e-3, 4.5e-3, 801)
        np.testing.assert_allclose(
            exp.kernel(masses), exp.kernel(masses, order=24), atol=1e-13, rtol=0
        )

    def test_exposure_and_repeatability(self):
        exp = Experiment(near_yield=1000, exposure_ratio=0.25)
        near, far = exp.expected(amplitude=0)
        self.assertAlmostEqual(near.sum(), 1000)
        self.assertAlmostEqual(far.sum(), 250)
        np.testing.assert_array_equal(exp.sample(3), exp.sample(3))
        self.assertFalse(np.array_equal(exp.sample(3), exp.sample(4)))
