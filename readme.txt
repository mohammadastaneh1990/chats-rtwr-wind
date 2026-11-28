CHATS lidar wind retrievals and bias correction
=============================================

This repository reproduces Figures 2, 3, and 5–9 and the raw lidar, QC lidar,
and S1–S5 rows of Table 3. The measurements are from the 2007 Canopy Horizontal
Array Turbulence Study (CHATS). Velocities are in m/s and times are UTC.

Run from the repository directory with Python 3.12:

    python -m pip install -r requirements.txt
    python figures.py

Figures (PDF and PNG) and scenario_performance.csv are written to output/.
To refit all 15 model members, run “python scenarios.py --refit”. To rebuild
the 57 lidar predictors from the native vectors, run “python lidar_history.py”.
To recalculate the spectral confidence intervals, run:

    python spectra.py --bootstrap

The default plot recomputes the spectral means and uses the saved pointwise
95% bounds.

Data
----
data/chats_rtwr.parquet is one table. Its record_type column distinguishes
measurements with different time scales. To load one part as a data frame:

    from chats_data import read_records
    observations = read_records("comparison")
    train = read_records("model").query("split == 'train'")

tower_vector (259,151 rows): one RTWR retrieval at the tower, identified by id.
rtwr_east/north are the geographic components. time is the recorded retrieval
time; pair_support_start and available_at bracket acquisition of the two images.
qc_descriptive and qc_model identify the vectors retained in each analysis.
basic_valid identifies the raw model baseline inputs.

comparison (123,294 rows): one matched 30-s interval, labeled by its start.
rtwr_streamwise and U_ROT are the separately rotated lidar and 12.5-m sonic
velocities. ratio is their signed quotient. Half-hour quantities repeat within
window_time: zeta=(12.5-20/3)/L, ustar (m/s), H_proxy (W/m²), II and III
(dimensionless), and Rrot00, Rrot01, Rrot02, Rrot12 (uu, uv, uw, vw in m²/s²).
Figures 3 and 5 use individual intervals; Figures 6 and 7 use one row per
half-hour. The median of the half-hour ratios separates the two Figure 6 groups.

model (136,806 rows): one 30-s interval with a 12.5-m sonic target. time is
the start; cutoff is the end. Only lidar pairs whose second scan finished in
[time, cutoff) enter the current lidar average. split and cv_fold preserve
the original day assignments. raw_streamwise and qc_streamwise are the lidar
baselines. S1 through S5 are archived test predictions. models/settings.json
lists the exact predictors in order and the fitting parameters for each model.
Only those named predictors enter a fit.

The seven lidar channels are the eastward and northward winds, the two rotated
components, horizontal speed, and the two image SNRs. Rotation uses the trailing
30-min mean lidar direction. Each 10-min history spans 20 consecutive 30-s
slots including the current one; mean, population SD, minimum and maximum use
available values. Lags 1, 3 and 9 denote 30, 90 and 270 s. history_steps counts
complete lidar slots. Windows reset at UTC day boundaries. Missing values are
preserved. Donor w is the current 30-s vertical wind at 29 m. Donor H, T (K),
stability and anisotropy use trailing 30-min measurements at that sonic.
Donor zeta uses the donor-derived inverse Obukhov length and the reference
height factor (12.5-20/3) m. S1 uses lidar alone. S2–S5 add donor information.

spectrum (183,488 rows): 64 dimensionless frequencies per sonic half-hour.
frequency_n = f z / mean streamwise sonic wind, with z=12.5 m. variance_spectrum
is the premultiplied streamwise spectrum normalized by its half-hour variance.
Missing ordinates mark unsupported frequencies. spectral_summary (256 rows)
stores the two group means, support counts, bootstrap bounds and block lengths
for each normalization and frequency. Figure 8 requires at least 50 half-hours
in each group at a frequency. wind_direction (48 rows) supplies the 12.5-m
sonic yaw angles in radians for the arrows on 27 April in Figure 9.

Evaluation
----------
111,279 intervals on 67 days were used for fitting. Of 25,527 targets on the
14 test days, 24,417 have both lidar baselines. Every reported model is scored
on those same rows. Bias is prediction minus target. Each scenario averages
three saved XGBoost models. CC retrievals, scan images, ALE and SHAP are
outside the scope of this release.

Sources
-------
Tower observations: NSF NCAR Earth Observing Laboratory, CHATS field catalog
https://www.eol.ucar.edu/field_projects/chats
REAL lidar: https://lidar.csuchico.edu/
Typhoon software and research licensing: https://www.pierrederian.net/typhoon.html
The package starts from the tower retrievals and processed sonic data.
