# Supersaturation-dependent CCN-kappa closure at ARM ENA

Analysis code for "A supersaturation-dependent kappa discrepancy in marine CCN
retrievals and its consequences for cloud droplet number and albedo
susceptibility at the ARM Eastern North Atlantic site" (Boyce et al.,
submitted to ACP).

This repository contains only the scripts that directly reproduce a number,
table, or figure appearing in the manuscript. Intermediate/exploratory
analyses, earlier framings of the problem, and ruled-out mechanism checks
that were part of the working process but are not part of the paper's
reported results are not included here.

## Data

This repository does not include the raw ARM data files (large `.nc`
archives). All data are freely available from the ARM Data Discovery portal:

- SMPS-CCN kappa product: `enaaosccnsmpskappaC1.c1`, DOI 10.5439/1729907
- UHSAS-CCN kappa product: `enaaosccnuhsaskappaC1.c1`, DOI 10.5439/1984049
- ACSM composition: `enaaosacsm`, via https://adc.arm.gov

Scripts assume a local directory layout of
`ccn_data/enaaosccnsmpskappaC1.c1/*.nc`,
`ccn_data/enaaosccnuhsaskappaC1.c1/*.nc`, and a merged ACSM+CCN file at
`ccn_data/ccn_acsm_merged.nc` (produced by `closure/ccn_merge.py`). Paths are
currently hardcoded to the original analysis machine and will need updating
for a fresh checkout.

## Structure

- `closure/ccn_merge.py` -- merges the per-instrument ARM NetCDF files
  (SMPS-CCN, ACSM) into the single `ccn_acsm_merged.nc` file used by the
  scripts below.
- `sensitivity/` -- one script per reported result:
  - `lowss_accum_kappa.py` -- the S=0.07%/0.16% kappa deficit and day-block
    bootstrap significance (Sect. 3.6, Table 2)
  - `sizing_uncertainty_budget.py` -- the systematic sizing/calibration
    uncertainty budget and full-budget z-scores (Sect. 3.7, Table 2)
  - `korg_sensitivity_and_volfrac.py` -- kappa_org sensitivity sweep and the
    organic-volume-fraction consistency check (Sect. 3.3, Sect. 4.1)
  - `smps_uhsas_sizedist_resolved.py` -- the UHSAS/SMPS size-distribution
    intercomparison (Fig. 5)
  - `smps_uhsas_paired.py` -- the time-and-setpoint-matched SMPS/UHSAS
    kappa_obs comparison (Fig. 8)
  - `nd_bias_arg_closure.py` -- two-mode Abdul-Razzak-Ghan Nd-bias estimate,
    self-consistent Smax closure (Sect. 3.7, Table 1, Fig. 3)
  - `hourly_nd_bias_distribution.py` -- hourly-resolution repeat of the Nd
    bias using per-hour aerosol loading rather than the campaign-median
    case-study values (Sect. 3.7)
  - `tsweep_robustness.py` -- temperature sensitivity of the Nd bias (Fig. 7)
  - `albedo_consequence.py` -- Twomey albedo-susceptibility propagation
    (Sect. 3.8, Fig. 4)

## Environment

See `requirements.txt`. Developed against Python 3.11, numpy/scipy/pandas
compatible with NumPy 2.x. Reading the raw ARM per-instrument `.nc` files
requires `scipy.io.netcdf_file` (they are big-endian NETCDF3); the merged
`ccn_acsm_merged.nc` produced by `closure/ccn_merge.py` is netCDF4 and opens
directly with `xarray`.

## Reproducibility

All bootstrap resampling uses `numpy.random.default_rng(42)`; day-block
(not record-level) resampling to account for within-day autocorrelation.
