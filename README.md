# Thermal Inverse Benchmark

**Do physics-guided estimators extrapolate better than data-only machine learning?**

![Comparative error and held-out predictions](results/inverse_benchmark.svg)

## Research question

Estimate an unknown material diffusivity from only 24 noisy temperature
measurements, while the initial temperature field is also unknown. Compare
supervised learning, a PDE-constrained inverse, and a hybrid residual model
on both interpolation and distribution shift.

### Physical model

Dimensionless one-dimensional heat equation:

$$\partial_t u=\alpha\partial_{xx} u,\qquad
u(0,t)=u(1,t)=0.$$

The forward simulator uses a known three-mode initial-condition basis, but
the amplitudes differ between experiments and are hidden from estimators:

$$u(x,t)=\sum_{n=1}^3 a_n\sin(n\pi x)
\exp(-\alpha n^2\pi^2t).$$

There are four spatial sensors and six sampling times, with positions and
times specified in `model.py`. For a trial diffusivity, the basis at the
sensor coordinates forms a design matrix. Solve for the nuisance amplitudes
by linear least squares, then minimize its residual sum of squares over
positive diffusivities using a bounded one-dimensional optimizer.
This is a variable-projection inverse, not a neural PINN.

### Estimators and protocol

1. **Data only:** Extra Trees regression on the 24 measurements.
2. **Physics only:** inverse of the analytic heat equation using unknown mode
   amplitudes and diffusivity search interval [0.005, 0.35].
3. **Hybrid:** a second Extra Trees model learns the residual between the
   physics estimate and known training diffusivity, using sensor readings
   and the physics estimate as features. Add its predicted residual to
   the physics estimate and clip to the physically specified search interval.

Training uses 3,500 independent synthetic experiments with diffusivity
uniform on [0.035, 0.16]; Gaussian noise standard deviation 0.02. Each test
scenario uses 400 new independently seeded experiments. No test data is
used for training or model selection. Higher modes have randomly sampled
amplitudes; initial-condition shift amplifies them by 1.75. High-noise test
uses standard deviation 0.06. OOD diffusivity is uniform on [0.17, 0.27].
Metrics are MAE, RMSE, bias and percentile bootstrap 95% MAE intervals;
1,500 bootstrap resamples per scenario.

## Results (executed benchmark)

All quantities are dimensionless.

| Test condition | Extra Trees MAE | PDE inverse MAE | Hybrid MAE |
|---|---:|---:|---:|
| In distribution | 0.00527 | 0.00293 | **0.00289** |
| High noise | 0.01188 | 0.00861 | **0.00837** |
| Initial condition shift | 0.00792 | 0.00233 | **0.00232** |
| Diffusivity OOD | 0.06510 | **0.00478** | 0.00631 |

A physics-constrained inverse has roughly 13.6× smaller OOD MAE than the
data-only estimator in this configuration. However, residual learning
actually worsens OOD MAE compared with the pure physics inverse. Small
differences in other scenarios are not proof of statistical significance.
Tree ensembles do not extrapolate target values beyond the labels seen
during training; the result is a meaningful but model-specific benchmark,
not a universal claim about all ML architectures.

## Reproduce

Python 3.12; from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiment.py
```

See `results/metrics.csv` for precise metrics and percentile intervals,
`results/predictions.csv` for row-level estimated values, and the SVG for
the analysis figure. Seeds and sample counts are in the experiment source.
No external data or GPU is required.

## Verification and limitations

Tests cover boundaries, independence of initial condition from diffusivity,
noiseless recovery, deterministic simulation and noisy recovery. The inverse
has a favorable information advantage: the simulator and forward model use
the same three-mode basis, known sensor coordinates and noise structure.
Realistic errors could include missing modes, uncertain boundary conditions,
correlated noise, sensor calibration and nonuniform diffusivity. A tree-only
baseline is deliberately limited and is not representative of all data-driven
methods. These are synthetic, not laboratory observations or publication
claims.

## Extend the study

Introduce unknown higher modes and boundary flux; estimate diffusivity
confidence intervals by profile likelihood; compare with a neural PDE
residual model, and test on an independently collected cooling experiment.
This makes model mismatch and uncertainty explicit rather than just showing a
successful inverse calculation.

## Reference

R. R. Rosales, MIT, *Short notes on separation of variables*.
[Lecture notes](https://math.mit.edu/classes/18.300/Notes/Separation%20of%20variables.pdf).

## Provenance

Initial implementation and documentation were prepared with AI assistance.
The experiment and tests were executed during preparation. Independently
reproduce, review and extend the analysis before claiming personal research
contributions or using it as evidence of independent work.
