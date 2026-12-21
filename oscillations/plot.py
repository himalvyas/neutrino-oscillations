"""Plot the synthetic counts and a magnified likelihood surface."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .model import AMPLITUDE, SPLITTING


def draw(experiment, near, far, fitted_far, fit, path):
    ink, secondary, grid = "#132D42", "#405A6A", "#D3DFE7"
    copper, teal = "#B5491F", "#007C77"
    bg = "#F8FAFC"
    fig = Figure(figsize=(11.8, 6.4), facecolor=bg)
    left = fig.add_axes([0.079, 0.19, 0.411, 0.54], facecolor=bg)
    right = fig.add_axes([0.606, 0.19, 0.35, 0.54], facecolor=bg)
    fig.text(
        0.033,
        0.903,
        "Muon neutrino disappearance in a simulated beam",
        fontsize=19.5,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.034,
        0.84,
        f"{experiment.baseline:,.0f} km baseline    /    {near.sum():,} near events"
        f"    /    {far.sum():,} far events    /    {len(near)} energy bins",
        fontsize=11.5,
        color=secondary,
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=secondary)
        ax.set_axisbelow(True)
    left.set_title(
        "Far detector events per 0.1 GeV",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=13,
    )
    left.grid(axis="y", color=grid, linewidth=0.8)
    left.stairs(
        near * experiment.exposure_ratio,
        experiment.edges,
        color=teal,
        lw=1.85,
        linestyle="--",
        label="Scaled near counts",
        baseline=None,
    )
    left.stairs(
        fitted_far,
        experiment.edges,
        color=copper,
        lw=2.0,
        label="Fitted far counts",
        baseline=None,
    )
    left.scatter(
        experiment.centres,
        far,
        c=ink,
        edgecolors=bg,
        linewidths=0.65,
        s=24,
        label="Simulated far counts",
        zorder=4,
    )
    left.set_xlim(experiment.edges[[0, -1]])
    left.set_ylim(-5, 1.1 * max(far.max(), near.max() * experiment.exposure_ratio))
    left.set_xlabel("Neutrino energy (GeV)", labelpad=9, color=ink)
    left.legend(
        loc="upper right",
        frameon=True,
        edgecolor="none",
        facecolor=bg,
        fontsize=9,
        labelcolor=ink,
    )
    right.set_title(
        "Profiled deviance near the minimum",
        loc="left",
        fontsize=12,
        weight="bold",
        color=ink,
        pad=13,
    )
    a, m = fit.best
    # Include both markers and at least the ΔD ≤ 9 neighbourhood.
    delta = fit.delta
    rows, cols = np.where(delta <= 9)
    dx = max(0.13, 1200 * max(abs(fit.splittings[cols] - m)), 1600 * abs(m - SPLITTING))
    dy = max(0.043, 1.5 * max(abs(fit.amplitudes[rows] - a)), 2 * abs(a - AMPLITUDE))
    right.set_xlim(m * 1000 - dx, m * 1000 + dx)
    right.set_ylim(max(0, a - dy), min(1, a + dy))
    right.xaxis.set_major_locator(MaxNLocator(nbins=5))
    right.yaxis.set_major_locator(MaxNLocator(nbins=5))
    right.grid(color=grid, linewidth=0.7)
    x = 1000 * fit.splittings
    right.contourf(
        x,
        fit.amplitudes,
        delta,
        levels=[0, 1, 4, 9],
        colors=["#73C6BF", "#A6DAD7", "#D9EDEC"],
    )
    right.contour(
        x, fit.amplitudes, delta, levels=[1, 4, 9], colors=teal, linewidths=1.0
    )
    right.scatter(
        m * 1000, a, marker="x", s=85, c=ink, lw=2.2, label="Best fit", zorder=5
    )
    right.scatter(
        SPLITTING * 1000,
        AMPLITUDE,
        s=56,
        c=copper,
        edgecolors="white",
        label="Injected values",
        zorder=4,
        linewidths=0.85,
    )
    right.set_ylabel("Mixing amplitude  sin²(2θ)", color=ink, labelpad=8)
    right.set_xlabel("Mass-squared splitting  (10⁻³ eV²)", color=ink, labelpad=9)
    right.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        edgecolor="none",
        facecolor=bg,
        fontsize=9,
        labelcolor=ink,
        handletextpad=0.4,
    )
    fig.text(
        0.034,
        0.042,
        "The near counts are scaled by relative exposure. Contours show increases of 1, 4 and 9 in the profiled Poisson deviance.",
        color=secondary,
        fontsize=9.3,
    )
    fig.savefig(path, dpi=150, metadata={"Software": "oscillations"})
