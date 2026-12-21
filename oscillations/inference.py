"""Analytically profile an independent unknown beam yield in each energy bin."""

from dataclasses import dataclass

import numpy as np

from .model import Experiment


def _check_counts(experiment, near, far):
    arrays = tuple(np.asarray(c, dtype=float) for c in (near, far))
    for counts in arrays:
        if counts.shape != experiment.centres.shape:
            raise ValueError("Expected one count per energy bin for each detector.")
        if np.any(counts < 0) or not np.isfinite(counts).all():
            raise ValueError("Counts must be finite and non-negative.")
    if not any(c.any() for c in arrays):
        raise ValueError("An entirely empty experiment cannot constrain the fit.")
    return arrays


def _ranges(grid, profile, level=1.0):
    """Connected grid ranges with ΔD below the specified threshold, including edges."""
    indices = np.flatnonzero(profile <= level)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [[float(grid[g[0]]), float(grid[g[-1]])] for g in groups if len(g)]


@dataclass(frozen=True)
class Fit:
    amplitudes: np.ndarray
    splittings: np.ndarray
    deviance: np.ndarray

    @property
    def delta(self):
        return self.deviance - self.deviance.min()

    @property
    def best(self):
        a, m = np.unravel_index(self.deviance.argmin(), self.deviance.shape)
        return float(self.amplitudes[a]), float(self.splittings[m])

    def summary(self):
        amplitude, splitting = self.best
        return {
            "amplitude": amplitude,
            "splitting_eV2": splitting,
            "min_deviance": float(self.deviance.min()),
            "amplitude_profile_delta_le_1": _ranges(
                self.amplitudes, self.delta.min(axis=1)
            ),
            "splitting_eV2_profile_delta_le_1": _ranges(
                self.splittings, self.delta.min(axis=0)
            ),
        }


def fit(experiment: Experiment, near, far, *, stride=1) -> Fit:
    """Scan the physical domain in chunks, using the exact profiled Poisson deviance."""
    if stride not in (1, 2, 4):
        raise ValueError("Grid stride must be 1, 2 or 4.")
    n, f = _check_counts(experiment, near, far)
    total = n + f
    # The constant makes the saturated model the reference. Empty cells add zero.
    constant = 0.0
    for counts in (n, f):
        pos = counts > 0
        constant += np.dot(counts[pos], np.log(counts[pos] / total[pos]))

    amplitudes = np.linspace(0, 1, 401).round(8)[::stride]
    masses = np.linspace(0.5e-3, 4.5e-3, 801).round(10)[::stride]
    kernel = experiment.kernel(masses)
    deviance = np.empty((len(amplitudes), len(masses)))
    # For t = exposure × survival, fitted means are total/(1+t) and total*t/(1+t).
    # Substitute these into the two Poisson log likelihoods before scanning.
    for start in range(0, len(amplitudes), 8):
        row = slice(start, start + 8)
        t = experiment.exposure_ratio * (1 - amplitudes[row, None, None] * kernel)
        terms = total * np.log1p(t) - f * np.log(t)
        deviance[row] = 2 * (constant + terms.sum(axis=2))
    return Fit(amplitudes, masses, deviance)


def fitted_means(experiment, near, far, result):
    n, f = _check_counts(experiment, near, far)
    amplitude, splitting = result.best
    ratio = experiment.exposure_ratio * (
        1 - amplitude * experiment.kernel(splitting)[0]
    )
    beam = (n + f) / (1 + ratio)
    return beam, beam * ratio


def baseline_check():
    """Use exact means to isolate the impact of a misspecified detector distance."""
    rows = []
    for distance in (500.0, 1000.0, 1500.0):
        experiment = Experiment(baseline=distance)
        near, far = experiment.expected()
        matched = fit(experiment, near, far, stride=4)
        fixed = fit(Experiment(baseline=1000.0), near, far, stride=4)
        rows.append(
            {
                "generated_km": distance,
                "matched_amplitude": matched.best[0],
                "matched_splitting_eV2": matched.best[1],
                "fixed_1000km_splitting_eV2": fixed.best[1],
            }
        )
    return rows


def repeated_fits(experiment, seeds=range(32)):
    """Check estimator behaviour on a fixed ensemble, with half the grid density."""
    rows = []
    for seed in seeds:
        near, far = experiment.sample(seed)
        result = fit(experiment, near, far, stride=2)
        amplitude, splitting = result.best
        rows.append(
            {
                "seed": seed,
                "near_events": int(near.sum()),
                "far_events": int(far.sum()),
                "amplitude": amplitude,
                "splitting_eV2": splitting,
            }
        )
    return rows
