"""All distances are in km, energies in GeV and mass-squared splittings in eV²."""

from dataclasses import dataclass

import numpy as np

PHASE = 1.27
AMPLITUDE = 0.90
SPLITTING = 2.48e-3
DEFAULT_SEED = 2023


def survival(energy, baseline, amplitude, splitting):
    """Muon neutrino survival in a two-flavour vacuum approximation."""
    energy = np.asarray(energy, dtype=float)
    if np.any(energy <= 0) or not np.isfinite(energy).all():
        raise ValueError("All energies must be finite and positive.")
    if not np.isfinite([baseline, amplitude, splitting]).all():
        raise ValueError("All parameters must be finite.")
    if baseline < 0 or splitting < 0 or not 0 <= amplitude <= 1:
        raise ValueError("Require L >= 0, |Δm²| >= 0 and 0 <= amplitude <= 1.")
    return 1 - amplitude * np.sin(PHASE * splitting * baseline / energy) ** 2


@dataclass(frozen=True)
class Experiment:
    baseline: float = 1000.0
    exposure_ratio: float = 0.125
    near_yield: float = 24000.0

    def __post_init__(self):
        for value in (self.baseline, self.exposure_ratio, self.near_yield):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(
                    "Baseline, relative exposure and beam yield must be positive."
                )

    @property
    def edges(self):
        return np.linspace(0.8, 4.4, 37)

    @property
    def centres(self):
        edges = self.edges
        return (edges[:-1] + edges[1:]) / 2

    def kernel(self, splittings, order=12):
        """Bin mean of sin²(phase) under a uniform density within each bin."""
        masses = np.atleast_1d(np.asarray(splittings, dtype=float))
        if masses.ndim != 1 or np.any(masses < 0) or not np.isfinite(masses).all():
            raise ValueError("Expected a finite vector of non-negative splittings.")
        roots, weights = np.polynomial.legendre.leggauss(order)
        energies = self.centres[:, None] + np.diff(self.edges)[:, None] * roots / 2
        phase = PHASE * self.baseline * masses[:, None, None] / energies
        return (np.sin(phase) ** 2 * weights).sum(axis=-1) / 2

    def expected(self, amplitude=AMPLITUDE, splitting=SPLITTING):
        """Generate a Gaussian-shaped histogram with known integrated yield."""
        if not 0 <= amplitude <= 1:
            raise ValueError("The mixing amplitude must be between zero and one.")
        shape = np.exp(-0.5 * ((self.centres - 2.1) / 0.60) ** 2)
        near = self.near_yield * shape / shape.sum()
        probability = 1 - amplitude * self.kernel(splitting)[0]
        far = self.exposure_ratio * near * probability
        return near, far

    def sample(self, seed=DEFAULT_SEED):
        """Independent Poisson draws. No external data is required."""
        rng = np.random.default_rng(seed)
        near, far = self.expected()
        return rng.poisson(near), rng.poisson(far)
