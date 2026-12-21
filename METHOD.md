# From two histograms to a likelihood

## 1. Survival probability

The two-flavour vacuum approximation gives the probability of detecting the original muon flavour after propagation.

```math
P_{\mu\mu}(E) = 1 - A\sin^2\!\left(1.27\,\frac{|\Delta m^2|L}{E}\right),\qquad A=\sin^2(2\theta).
```

Use kilometres for the baseline *L*, GeV for energy *E* and eV² for the splitting. The amplitude is dimensionless. Squaring the sine removes the sign of the mass splitting. This model cannot distinguish θ from π/2 − θ. The first survival minimum occurs at *E* = 2 × 1.27 × |Δm²| × *L* / π, approximately 2.005 GeV for the default inputs.

[Particle Data Group, *Understanding two-flavour oscillation parameters and limits*, Eq. 1](https://pdg.lbl.gov/2008/reviews/pdf-files/twonu_explain_s805-web.pdf) gives the conversion probability. With two flavours, survival is its complement.

## 2. Beam and counts

[The generator](oscillations/model.py) uses 36 equal bins from 0.8 to 4.4 GeV. Near-detector bin yields follow a Gaussian shape evaluated at the bin centres, with centre 2.1 GeV and width 0.60 GeV. They sum to 24,000 expected events. The density is uniform inside each bin. A 12-point Gauss–Legendre rule averages the survival probability across the bin. Tests compare this integration with a dense midpoint sum and double the quadrature order.

Let φᵢ denote the unoscillated near yield in bin *i*. Let *r* = 0.125 be the known far-to-near exposure factor and *tᵢ* the product of *r* and the bin-averaged survival probability. The generator draws independent counts.

```math
N_i\sim\mathrm{Poisson}(\phi_i),\qquad F_i\sim\mathrm{Poisson}(t_i\phi_i).
```

## 3. Profiling the beam

The [fit](oscillations/inference.py) estimates one unknown beam yield per bin. The generator's Gaussian shape and total yield are never supplied as fit constraints. At each candidate amplitude and splitting, the profile solution follows by differentiating the joint log likelihood with respect to the beam yield.

```math
\widehat{\phi}_i=\frac{N_i+F_i}{1+t_i}.
```

Substitution leaves a two-dimensional scan. Define *Tᵢ* = *Nᵢ* + *Fᵢ*. Twice the log-likelihood loss relative to a saturated model gives the deviance.

```math
D=2\sum_i\left[N_i\log\frac{N_i}{T_i}+F_i\log\frac{F_i}{T_i}+T_i\log(1+t_i)-F_i\log t_i\right].
```

An observed count of zero gives zero for its count-weighted log term. An empty bin contributes zero. The tests independently evaluate the original two Poisson deviances at the fitted means, including bins with one or both counts equal to zero.

See [Baker and Cousins on Poisson histogram fits](https://doi.org/10.1016/0167-5087%2884%2990016-4) and the [Particle Data Group statistics review](https://pdg.lbl.gov/2024/reviews/rpp2024-rev-statistics.pdf) for likelihood ratios and nuisance parameters.

## 4. Numerical resolution and limits

The reference scan uses 401 amplitudes in [0, 1] and 801 splittings in [0.5, 4.5] × 10⁻³ eV². Grid steps are 0.0025 and 5 × 10⁻⁶ eV². Profiles minimise over the other parameter at each grid point. Reported ranges retain every connected set of grid points within one deviance unit of the minimum, without interpolation. The plot zooms into the minimum. Its two-parameter contours at ΔD = 1, 4 and 9 show the surface shape. They carry no assigned confidence levels.

The [32 recovery fits](results/recovery.csv) use double the grid step in both directions. The root-mean-square errors against the injected values are 0.0081 in amplitude and 2.81 × 10⁻⁵ eV² in splitting. The [distance diagnostic](results/baselines.csv) uses four times the default step, with the exact solutions on grid points. In the absence of mixing, every splitting gives the same probability. A test checks that the full scanned range survives in that case.

This exercise assumes negligible near-detector oscillations, known relative exposure, perfect energy reconstruction and zero background. It omits detector calibration uncertainty, matter effects and three-flavour interference. A real experiment would need a detector response model, additional nuisance parameters and a separate coverage study.
