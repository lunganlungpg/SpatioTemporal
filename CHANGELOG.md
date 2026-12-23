# Changelog

## 0.2.0 (2026-12-23)

### Added
- Examples 1B, 1C, 2B, 2C, 3B and 3C; all twelve examples are now covered.
- Installable package with a command line, stored results, figures, methods, tests and an interactive page.
- Convergence flag for every REML fit.

### Changed
- 2A averages the variance with the prior precision included. The earlier version selected a schedule that changed with the random sample.
- 1D generates fields as in the pilot study (AR1 x AR1 seasons, fertility from the covariates and a patch). The former fields are kept as a sensitivity run.
- 1A searches until no swap improves the criterion and randomizes within 1 % of the optimum.
- 3D draws the error structure at random instead of in rotation.
- Growth curves are fitted by grid search and Gauss-Newton instead of several starting values.

### Removed
- The former example scripts, replaced by `src/spatiotemporal/examples/`.
