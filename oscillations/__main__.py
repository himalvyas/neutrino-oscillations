"""Generate one synthetic experiment, its profile scans and a baseline check."""

import argparse
import csv
import json
import sys
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

from .inference import baseline_check, fit, fitted_means, repeated_fits
from .model import AMPLITUDE, DEFAULT_SEED, SPLITTING, Experiment
from .plot import draw


def output_directory(requested: Path | None) -> Path:
    """Preserve reference outputs and previous runs unless a directory is named."""
    if requested is not None:
        requested.mkdir(parents=True, exist_ok=True)
        return requested
    cache = Path(".cache")
    cache.mkdir(exist_ok=True)
    return Path(mkdtemp(prefix="reproduction-", dir=cache))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--output",
        type=Path,
        help="Write here, replacing matching files. Defaults to a fresh folder under .cache/.",
    )
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("Choose a non-negative random seed.")
    out = output_directory(args.output)
    experiment = Experiment()
    near, far = experiment.sample(args.seed)
    result = fit(experiment, near, far)
    fitted_near, fitted_far = fitted_means(experiment, near, far, result)

    report = {
        "seed": args.seed,
        "baseline_km": experiment.baseline,
        "far_to_near_exposure": experiment.exposure_ratio,
        "near_observed": int(near.sum()),
        "far_observed": int(far.sum()),
        "injected_amplitude": AMPLITUDE,
        "injected_splitting_eV2": SPLITTING,
        "fit": result.summary(),
    }
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    edges = experiment.edges
    np.savetxt(
        out / "spectra.csv",
        np.column_stack([edges[:-1], edges[1:], near, far, fitted_near, fitted_far]),
        header="low_GeV,high_GeV,near,far,fitted_near,fitted_far",
        fmt=["%.1f", "%.1f", "%d", "%d", "%.9f", "%.9f"],
        delimiter=",",
        comments="",
    )
    for name, axis, profile in [
        ("amplitude", result.amplitudes, result.delta.min(axis=1)),
        ("splitting_eV2", result.splittings, result.delta.min(axis=0)),
    ]:
        np.savetxt(
            out / f"profile_{name}.csv",
            np.column_stack([axis, profile]),
            header=f"{name},delta_deviance",
            fmt="%.12g",
            delimiter=",",
            comments="",
        )
    for name, rows in [
        ("baselines", baseline_check()),
        ("recovery", repeated_fits(experiment)),
    ]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)
    draw(experiment, near, far, fitted_far, result, out / "disappearance.png")
    print(f"Wrote the experiment to {out}.", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
