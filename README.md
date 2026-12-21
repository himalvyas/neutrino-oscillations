# Neutrino oscillations with two detectors

**Can a change in detector distance masquerade as a change in neutrino mass splitting?** Yes. The oscillation phase depends on the product of distance and mass-squared splitting. Fit a 500 km experiment as though the beam travelled 1,000 km and the inferred splitting can halve.

This synthetic study follows a muon neutrino beam from a near detector to a far detector. It fits both count spectra together and tests whether the analysis can recover known inputs. All spectra are generated locally.

![A synthetic 1,000 km beam shows its largest deficit near 2 GeV. The likelihood surface places the best fit close to the injected parameters.](results/disappearance.png)

## What the fit recovers

The default draw has 24,118 near events and 763 far events. The deficit is largest around 2 GeV, where the chance of a muon neutrino remaining in the same flavour falls to about 10%.

| Parameter | Injected | Best fit | Profile range at ΔD ≤ 1 |
| --- | ---: | ---: | ---: |
| Mixing amplitude sin²(2θ) | 0.900 | 0.900 | 0.8925–0.9075 |
| Mass-squared splitting in 10⁻³ eV² | 2.480 | 2.460 | 2.435–2.485 |

The ranges show how the fit changes when the other parameter is free to move. Their statistical coverage has not been calibrated. Across [32 more synthetic experiments](results/recovery.csv), the mean recovered amplitude was 0.8988 and the mean splitting was 2.4794 × 10⁻³ eV². Both are specific to this simulation.

[Default fit](results/summary.json) · [Detector spectra](results/spectra.csv) · [Amplitude profile](results/profile_amplitude.csv) · [Splitting profile](results/profile_splitting_eV2.csv)

## A controlled check on distance

Use the expected counts before Poisson fluctuations and change only the baseline in the survival law. All three runs start with the same mass-squared splitting. The last two columns report fitted values in 10⁻³ eV².

| Simulated baseline | Fit with matching distance | Fit assuming 1,000 km |
| ---: | ---: | ---: |
| 500 km | 2.480 | 1.240 |
| 1,000 km | 2.480 | 2.480 |
| 1,500 km | 2.480 | 3.720 |

The [distance check](results/baselines.csv) reproduces a problem found in an earlier draft. The simulation varied the baseline while the fitter kept it fixed. Passing the same distance to generation and inference recovers the injected splitting in each case. This experiment holds relative exposure fixed to isolate the phase effect.

## Run locally

Use Python 3.12. On macOS or Linux, run these commands from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m oscillations
```

Each run writes the figure, fit summary and five CSV files to a fresh directory under `.cache/`. The command prints the directory to standard error and the JSON summary to standard output. Run `python -m oscillations --seed 17` to change the main Poisson draw. The recovery exercise always uses seeds 0–31. Analysis and tests run offline after installation.

An explicit `--output DIRECTORY` replaces matching files in that directory. Use `--output results` only to refresh the bundled results.

## Method and origin

The [statistical model](METHOD.md) integrates the oscillation probability within each energy bin and fits both detectors with a joint Poisson likelihood. Each bin gets its own unknown beam yield. This makes the uncertainty in the near sample part of the fit.

The starting point was a 2023 university report draft on simulated two-flavour disappearance. It explored a Gaussian beam, Poisson fluctuations, curve fitting and detector distance. This version uses synthetic counts and a profiled likelihood. Automated checks verify that the fit recovers the injected parameters when the simulation and fit use the same detector distance.
