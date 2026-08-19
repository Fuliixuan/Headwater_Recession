# CAMELS observed--LSTM recession analysis in common units.
#
# Required inputs are supplied through environment variables so the workflow
# does not contain site-specific paths or personal infrastructure details.

# %% [cell 1]
# 1. Imports and input locations
from pathlib import Path
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from scipy.stats import linregress, spearmanr

warnings.filterwarnings("ignore")

def required_path(variable):
    """Return a required input path, with a clear setup error when unset."""
    value = os.getenv(variable)
    if not value:
        raise EnvironmentError(
            f"{variable} is required. See README.md for the expected input."
        )
    return Path(value).expanduser()


OBS_ROOT = required_path("CAMELS_OBS_ROOT")
TOPO_FILE = required_path("CAMELS_TOPO_FILE")
LSTM_RESULTS_FILE = required_path("LSTM_RESULTS_FILE")
US_STATES_FILE = required_path("US_STATES_FILE")
OUTPUT_DIR = Path(os.getenv("KIRCHNER_OUTPUT_DIR", "outputs")).expanduser()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2012-01-01"
END_DATE = "2014-12-31"
LSTM_VARIABLE = "QObs(mm/d)_sim"

# Common recession-analysis settings copied from the original LSTM workflow.
DT_DAY = 1.0
DQ_PRECISION = 0.01       # mm/day minimum detectable decline
MAX_DT_DAYS = 8
LOOKAHEAD_DAYS = 3
USE_SEASONAL_FILTER = True
PTS_PER_BIN = 15
MIN_PAIRS = 60
MIN_BINS = 6
DS_PCTILE_LO = 10
DS_PCTILE_HI = 90
STORAGE_TOL = 1e-6

# 1 cfs sustained for one day over one km2, expressed as mm/day.
CFS_TO_MM_DAY_PER_KM2 = 2.4465755455488

print("Observed root:", OBS_ROOT)
print("LSTM results :", LSTM_RESULTS_FILE)
print("Output       :", OUTPUT_DIR)

# %% [cell 2]
# 2. Input readers and unit conversion
def standardize_gauge_id(value):
    text = "".join(ch for ch in str(value) if ch.isdigit())
    return text.zfill(8) if text else None


def load_camels_area(path=TOPO_FILE):
    topo = pd.read_csv(path, sep=";", dtype={"gauge_id": str})
    required = {"gauge_id", "area_gages2"}
    missing = required - set(topo.columns)
    if missing:
        raise KeyError(f"Topo file missing columns: {sorted(missing)}")
    topo["gauge_id"] = topo["gauge_id"].map(standardize_gauge_id)
    topo["area_km2"] = pd.to_numeric(topo["area_gages2"], errors="coerce")
    keep = ["gauge_id", "area_km2"]
    for col in ["gauge_lat", "gauge_lon"]:
        if col in topo.columns:
            topo[col] = pd.to_numeric(topo[col], errors="coerce")
            keep.append(col)
    return topo[keep].drop_duplicates("gauge_id")


def find_observed_file(gauge_id, root=OBS_ROOT):
    patterns = [
        f"**/{gauge_id}_streamflow_qc.txt",
        f"**/{gauge_id}*_streamflow*.txt",
        f"**/{gauge_id}*.txt",
    ]
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if matches:
            return matches[0]
    return None


def read_camels_observed(path, gauge_id, area_km2, max_attempts=3):
    path = Path(path)
    try:
        file_size = path.stat().st_size
    except Exception as exc:
        file_size = "unavailable"
        print(f"[DEBUG] stat failed: gauge={gauge_id}, path={path}, error={exc!r}")
    print(f"[DEBUG] reading observed: gauge={gauge_id}, area_km2={area_km2:.3f}, "
          f"path={path}, size={file_size}")

    last_error = None
    for attempt in range(1, max_attempts + 1):
        engine = "c" if attempt < max_attempts else "python"
        try:
            print(f"[DEBUG] read attempt {attempt}/{max_attempts}, engine={engine}")
            raw = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine=engine)
            print(f"[DEBUG] read success: gauge={gauge_id}, rows={len(raw)}, cols={raw.shape[1]}")
            break
        except Exception as exc:
            last_error = exc
            print(f"[DEBUG] read failure: gauge={gauge_id}, attempt={attempt}, "
                  f"type={type(exc).__name__}, error={exc!r}")
            if attempt < max_attempts:
                wait_seconds = 2 ** (attempt - 1)
                print(f"[DEBUG] waiting {wait_seconds}s before retry")
                time.sleep(wait_seconds)
    else:
        raise OSError(
            f"Failed to read gauge {gauge_id} after {max_attempts} attempts; "
            f"path={path}; last_error={last_error!r}"
        ) from last_error

    raw = raw.dropna(how="all")
    first = pd.to_numeric(raw.iloc[:, 0], errors="coerce")
    if first.between(1800, 2200).mean() > 0.8:
        year_col, month_col, day_col, q_col = 0, 1, 2, 3
    else:
        year_col, month_col, day_col, q_col = 1, 2, 3, 4
    date = pd.to_datetime({
        "year": pd.to_numeric(raw.iloc[:, year_col], errors="coerce"),
        "month": pd.to_numeric(raw.iloc[:, month_col], errors="coerce"),
        "day": pd.to_numeric(raw.iloc[:, day_col], errors="coerce"),
    }, errors="coerce")
    q_cfs = pd.to_numeric(raw.iloc[:, q_col], errors="coerce").mask(lambda x: x < 0)
    frame = pd.DataFrame({
        "gauge_id": gauge_id,
        "date": date,
        "Q_raw": q_cfs,
        "Q_cfs": q_cfs,
    }).dropna(subset=["date"])
    # Critical change: convert to mm/day before any recession analysis.
    frame["Q_mm_day"] = frame["Q_cfs"] * CFS_TO_MM_DAY_PER_KM2 / area_km2
    frame["area_km2"] = area_km2
    frame["source"] = "Observed"
    return frame.drop_duplicates(["gauge_id", "date"], keep="first")


def load_lstm_daily(results_path=LSTM_RESULTS_FILE, variable=LSTM_VARIABLE):
    print(f"[DEBUG] opening LSTM pickle: {results_path}")
    with open(results_path, "rb") as fp:
        results = pickle.load(fp)
    print(f"[DEBUG] LSTM result basins in pickle: {len(results)}")
    frames = []
    failures = []
    for basin_id in sorted(results):
        gauge_id = standardize_gauge_id(basin_id)
        try:
            ds = results[basin_id]["1D"]["xr"].sel(date=slice(START_DATE, END_DATE))
            if variable not in ds.data_vars:
                raise KeyError(f"{variable!r} absent; available={list(ds.data_vars)}")
            da = ds[variable].squeeze(drop=True)
            if not frames:
                print(f"[DEBUG] first LSTM basin={gauge_id}")
                print(f"[DEBUG] dataset variables={list(ds.data_vars)}")
                print(f"[DEBUG] selected variable={variable}, dims={da.dims}, shape={da.shape}")
            extra_dims = [dim for dim in da.dims if dim != "date"]
            for dim in extra_dims:
                if da.sizes[dim] != 1:
                    raise ValueError(f"non-singleton extra dimension {dim}={da.sizes[dim]}")
                da = da.isel({dim: 0}, drop=True)
            frame = da.to_series().rename("Q_mm_day").reset_index()
            frame["gauge_id"] = gauge_id
            frame["Q_raw"] = pd.to_numeric(frame["Q_mm_day"], errors="coerce")
            frame["Q_mm_day"] = frame["Q_raw"].clip(lower=0)
            frame.loc[frame["Q_mm_day"] <= 0, "Q_mm_day"] = np.nan
            frame["source"] = "LSTM"
            frames.append(frame[["gauge_id", "date", "Q_raw", "Q_mm_day", "source"]])
        except Exception as exc:
            failures.append((gauge_id, str(exc)))
    if not frames:
        raise RuntimeError(f"No LSTM data extracted. First failures: {failures[:5]}")
    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily.attrs["failures"] = failures
    print(f"LSTM basins: {daily['gauge_id'].nunique()}, failures: {len(failures)}")
    return daily.drop_duplicates(["gauge_id", "date"], keep="first")

# %% [cell 3]
# 3. Load LSTM first, then load matching observed basins and exact matching dates
topo = load_camels_area()
lstm_daily = load_lstm_daily()

areas = topo.set_index("gauge_id")["area_km2"]
observed_frames = []
missing_observed = []
read_failures = []
requested_gauges = sorted(lstm_daily["gauge_id"].unique())
for gauge_number, gauge_id in enumerate(requested_gauges, 1):
    print(f"\n[DEBUG OBS {gauge_number}/{len(requested_gauges)}] gauge={gauge_id}")
    if gauge_id not in areas.index or not np.isfinite(areas[gauge_id]) or areas[gauge_id] <= 0:
        print(f"[DEBUG] skip {gauge_id}: missing/invalid area")
        missing_observed.append((gauge_id, "missing area"))
        continue
    path = find_observed_file(gauge_id)
    if path is None:
        print(f"[DEBUG] skip {gauge_id}: streamflow file not found under {OBS_ROOT}")
        missing_observed.append((gauge_id, "missing streamflow file"))
        continue
    try:
        observed_frames.append(read_camels_observed(path, gauge_id, areas[gauge_id]))
    except Exception as exc:
        print(f"[DEBUG] FINAL READ ERROR: gauge={gauge_id}, path={path}, "
              f"type={type(exc).__name__}, error={exc!r}")
        read_failures.append({
            "gauge_id": gauge_id,
            "path": str(path),
            "error_type": type(exc).__name__,
            "error": repr(exc),
        })
        continue

if not observed_frames:
    raise RuntimeError(
        "No observed streamflow files were successfully read. Review the [DEBUG] output."
    )
observed_daily = pd.concat(observed_frames, ignore_index=True)
observed_daily = observed_daily[
    observed_daily["date"].between(pd.Timestamp(START_DATE), pd.Timestamp(END_DATE))
]

# Require exact gauge-date overlap so both fits see the same calendar support.
common_keys = observed_daily[["gauge_id", "date"]].merge(
    lstm_daily[["gauge_id", "date"]], on=["gauge_id", "date"], how="inner"
).drop_duplicates()
observed_daily = observed_daily.merge(common_keys, on=["gauge_id", "date"], how="inner")
lstm_daily = lstm_daily.merge(common_keys, on=["gauge_id", "date"], how="inner")
lstm_daily = lstm_daily.merge(topo[["gauge_id", "area_km2"]], on="gauge_id", how="left")

daily = pd.concat([observed_daily, lstm_daily], ignore_index=True, sort=False)
daily = daily.sort_values(["source", "gauge_id", "date"])

print("Missing observed basins:", len(missing_observed))
print("Observed read failures:", len(read_failures))
if missing_observed:
    print("First missing observed entries:", missing_observed[:10])
if read_failures:
    print("First observed read failures:")
    for failure in read_failures[:10]:
        print(failure)
    pd.DataFrame(read_failures).to_csv(
        OUTPUT_DIR / "observed_streamflow_read_failures.csv", index=False
    )
print("Common basins:", common_keys["gauge_id"].nunique())
print("Common date range:", common_keys["date"].min(), "to", common_keys["date"].max())
print(daily.groupby("source").agg(basins=("gauge_id", "nunique"), rows=("date", "size")))

daily.to_csv(OUTPUT_DIR / "daily_runoff_common_units.csv", index=False)

# %% [cell 4]
# 4. Raw-runoff distributions before recession selection
def raw_runoff_summary(group):
    q = pd.to_numeric(group["Q_mm_day"], errors="coerce").dropna()
    return pd.Series({
        "n_days": len(q),
        "mean_Q": q.mean(),
        "std_Q": q.std(),
        "Q01": q.quantile(0.01),
        "Q10_raw": q.quantile(0.10),
        "Q25": q.quantile(0.25),
        "Q50_raw": q.quantile(0.50),
        "Q75": q.quantile(0.75),
        "Q90_raw": q.quantile(0.90),
        "Q99": q.quantile(0.99),
        "zero_fraction": (q == 0).mean() if len(q) else np.nan,
    })


raw_summary = (
    daily.groupby(["source", "gauge_id"], observed=True)
    .apply(raw_runoff_summary)
    .reset_index()
)
raw_summary.to_csv(OUTPUT_DIR / "raw_runoff_distribution_by_basin.csv", index=False)

metrics = [
    ("Q10_raw", "Raw Q10"), ("Q50_raw", "Raw median Q"),
    ("Q90_raw", "Raw Q90"), ("mean_Q", "Raw mean Q"),
    ("std_Q", "Raw Q standard deviation"), ("zero_fraction", "Zero-flow fraction"),
]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (column, label) in zip(axes.flat, metrics):
    for source, color in [("Observed", "tab:blue"), ("LSTM", "tab:orange")]:
        values = raw_summary.loc[raw_summary["source"].eq(source), column].dropna()
        if column != "zero_fraction":
            values = np.log10(values[values > 0])
            xlabel = f"log10({label}, mm/day)"
        else:
            xlabel = label
        ax.hist(values, bins=32, alpha=0.55, label=source, color=color)
    ax.set_title(label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of basins")
    ax.legend()
fig.suptitle("Raw Daily Runoff Distributions in Common Units", fontsize=17)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUTPUT_DIR / "01_raw_runoff_distributions.png", dpi=180, bbox_inches="tight")
plt.show()

print(raw_summary.groupby("source")[["Q10_raw", "Q50_raw", "Q90_raw", "mean_Q"]].describe())

# %% [cell 5]
# 5. One identical recession selector and Kirchner regression for both sources
def compute_dynamic_storage(a, b, q_low, q_high, tol=STORAGE_TOL):
    values = np.asarray([a, b, q_low, q_high], dtype=float)
    if not np.all(np.isfinite(values)) or a <= 0 or q_low <= 0 or q_high <= q_low:
        return np.nan, "invalid"
    if abs(b - 2.0) <= tol:
        return np.log(q_high / q_low) / a, "exponential (b=2)"
    if b < 2.0:
        p = 2.0 - b
        return (q_high**p - q_low**p) / (a * p), "power-law (b<2)"
    p = b - 2.0
    return (q_low**(-p) - q_high**(-p)) / (a * p), "inverse-power (b>2)"


def seasonal_mask(index):
    if not USE_SEASONAL_FILTER:
        return np.ones(len(index), dtype=bool)
    month = index.month
    day = index.day
    post_winter = (month >= 5) & (month <= 7)
    post_monsoon = (month == 10) | ((month == 9) & (day >= 15)) | ((month == 11) & (day <= 15))
    return np.asarray(post_winter | post_monsoon)


def fit_one_basin(group):
    source = group["source"].iloc[0]
    gauge_id = group["gauge_id"].iloc[0]
    series = (
        group[["date", "Q_mm_day"]]
        .drop_duplicates("date")
        .sort_values("date")
        .set_index("date")["Q_mm_day"]
    )
    series = pd.to_numeric(series, errors="coerce").clip(lower=0)
    series[series <= 0] = np.nan
    base = {
        "source": source, "gauge_id": gauge_id,
        "a": np.nan, "b": np.nan, "ln_a": np.nan, "R2": np.nan,
        "n_pairs": 0, "n_bins": 0, "Q10_recession": np.nan,
        "Q90_recession": np.nan, "Q_fit_min": np.nan, "Q_fit_max": np.nan,
        "dS_mm": np.nan, "dS_regime": "invalid", "tau_day": np.nan,
        "flag": "not_processed",
    }
    if series.notna().sum() < MIN_PAIRS:
        base["flag"] = "not_enough_raw_data"
        return pd.Series(base)

    frame = pd.DataFrame({"Q": series})
    frame["Q_max_future"] = (
        frame["Q"].iloc[::-1].rolling(LOOKAHEAD_DAYS, min_periods=1).max().iloc[::-1]
    )
    macro_rising = (frame["Q_max_future"] > frame["Q"] + DQ_PRECISION).to_numpy()
    valid_season = seasonal_mask(frame.index)
    q_array = frame["Q"].to_numpy()
    dates = frame.index.to_numpy()
    q_values, declines = [], []

    for i in range(len(q_array) - 1):
        if not valid_season[i] or macro_rising[i]:
            continue
        qi = q_array[i]
        if not np.isfinite(qi) or qi <= 0:
            continue
        for k in range(1, MAX_DT_DAYS + 1):
            j = i + k
            if j >= len(q_array):
                break
            qj = q_array[j]
            if not np.isfinite(qj) or qj <= 0:
                continue
            actual_dt = (pd.Timestamp(dates[j]) - pd.Timestamp(dates[i])).total_seconds() / 86400
            if actual_dt <= 0 or actual_dt > MAX_DT_DAYS:
                break
            if qj > qi + DQ_PRECISION:
                break
            delta_q = qi - qj
            if delta_q >= DQ_PRECISION or k == MAX_DT_DAYS:
                if delta_q > 0:
                    q_values.append((qi + qj) / 2.0)
                    declines.append(delta_q / actual_dt)
                break

    q_values = np.asarray(q_values)
    declines = np.asarray(declines)
    finite = np.isfinite(q_values) & np.isfinite(declines) & (q_values > 0) & (declines > 0)
    q_values, declines = q_values[finite], declines[finite]
    base["n_pairs"] = len(q_values)
    if len(q_values) < MIN_PAIRS:
        base["flag"] = "insufficient_recession_pairs"
        return pd.Series(base)

    order = np.argsort(q_values)
    q_values, declines = q_values[order], declines[order]
    number_bins = len(q_values) // PTS_PER_BIN
    if number_bins < MIN_BINS:
        base["flag"] = "too_few_bins"
        return pd.Series(base)
    q_fit = np.array([
        q_values[j * PTS_PER_BIN:(j + 1) * PTS_PER_BIN].mean()
        for j in range(number_bins)
    ])
    decline_fit = np.array([
        declines[j * PTS_PER_BIN:(j + 1) * PTS_PER_BIN].mean()
        for j in range(number_bins)
    ])
    log_q = np.log10(q_fit)
    log_decline = np.log10(decline_fit)
    valid = np.isfinite(log_q) & np.isfinite(log_decline)
    base["n_bins"] = int(valid.sum())
    if valid.sum() < MIN_BINS:
        base["flag"] = "invalid_log_bins"
        return pd.Series(base)

    regression = linregress(log_q[valid], log_decline[valid])
    b = regression.slope
    a = 10 ** regression.intercept
    r2 = regression.rvalue**2
    if b <= 0 or b > 10 or r2 < 0.01:
        base["flag"] = f"unphysical_regression(b={b:.2f},R2={r2:.2f})"
        return pd.Series(base)

    # Storage bounds come from the same recession bins used by the regression.
    q10 = np.percentile(q_fit[valid], DS_PCTILE_LO)
    q90 = np.percentile(q_fit[valid], DS_PCTILE_HI)
    d_s, regime = compute_dynamic_storage(a, b, q10, q90)
    q_reference = np.nanmedian(q_values)
    tau = 1.0 / (a * q_reference ** (b - 1.0))
    base.update({
        "a": a, "b": b, "ln_a": np.log(a), "R2": r2,
        "Q10_recession": q10, "Q90_recession": q90,
        "Q_fit_min": q_fit[valid].min(), "Q_fit_max": q_fit[valid].max(),
        "dS_mm": d_s, "dS_regime": regime, "tau_day": tau, "flag": "ok",
    })
    return pd.Series(base)


fit_records = []
groups = list(daily.groupby(["source", "gauge_id"], observed=True))
for number, ((source, gauge_id), group) in enumerate(groups, 1):
    fit_records.append(fit_one_basin(group))
    if number % 100 == 0 or number == len(groups):
        print(f"Processed {number}/{len(groups)} source-basin groups")

fits = pd.DataFrame(fit_records)
fits.to_csv(OUTPUT_DIR / "common_unit_recession_fits.csv", index=False)
print(fits.groupby(["source", "flag"]).size())
fits.head()

# %% [cell 6]
# 6. Distribution of ln(a), b, recession Q, timescale, and storage
ok_fits = fits[fits["flag"].eq("ok")].copy()
distribution_columns = ["ln_a", "b", "Q10_recession", "Q90_recession", "dS_mm", "tau_day"]
distribution_summary = ok_fits.groupby("source")[distribution_columns].describe(
    percentiles=[0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]
)
distribution_summary.to_csv(OUTPUT_DIR / "parameter_distribution_summary.csv")
print(distribution_summary)

metrics = [
    ("ln_a", "ln(a)", False),
    ("b", "b", False),
    ("Q10_recession", "Recession Q10 (mm/day)", True),
    ("Q90_recession", "Recession Q90 (mm/day)", True),
    ("dS_mm", "Dynamic storage (mm)", True),
    ("tau_day", "Recession timescale (day)", True),
]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (column, label, use_log) in zip(axes.flat, metrics):
    combined = pd.to_numeric(ok_fits[column], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if use_log:
        combined = np.log10(combined[combined > 0])
    bins = np.linspace(combined.quantile(0.005), combined.quantile(0.995), 34)
    for source, color in [("Observed", "tab:blue"), ("LSTM", "tab:orange")]:
        values = pd.to_numeric(ok_fits.loc[ok_fits["source"].eq(source), column], errors="coerce")
        if use_log:
            values = np.log10(values[values > 0])
            xlabel = f"log10({label})"
        else:
            xlabel = label
        ax.hist(values.dropna(), bins=bins, alpha=0.55, label=source, color=color)
    ax.set_title(label)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of basins")
    ax.legend()
fig.suptitle("Common-Unit Kirchner Parameter Distributions", fontsize=17)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUTPUT_DIR / "02_parameter_distributions.png", dpi=180, bbox_inches="tight")
plt.show()

# %% [cell 7]
# 7. Basin-paired differences and correlations
variables = [
    "a", "b", "ln_a", "R2", "n_pairs", "n_bins", "Q10_recession",
    "Q90_recession", "Q_fit_min", "Q_fit_max", "dS_mm", "tau_day", "flag",
]
obs_fit = ok_fits[ok_fits["source"].eq("Observed")][["gauge_id"] + variables].rename(
    columns={column: f"{column}_obs" for column in variables}
)
lstm_fit = ok_fits[ok_fits["source"].eq("LSTM")][["gauge_id"] + variables].rename(
    columns={column: f"{column}_lstm" for column in variables}
)
paired = obs_fit.merge(lstm_fit, on="gauge_id", how="inner")

for variable in ["ln_a", "b", "Q10_recession", "Q90_recession", "dS_mm", "tau_day"]:
    paired[f"diff_{variable}_lstm_minus_obs"] = paired[f"{variable}_lstm"] - paired[f"{variable}_obs"]

paired.to_csv(OUTPUT_DIR / "common_unit_paired_comparison.csv", index=False)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for ax, (base, label, use_log) in zip(axes.flat, metrics):
    x = pd.to_numeric(paired[f"{base}_obs"], errors="coerce")
    y = pd.to_numeric(paired[f"{base}_lstm"], errors="coerce")
    valid = np.isfinite(x) & np.isfinite(y)
    if use_log:
        valid &= (x > 0) & (y > 0)
    x, y = x[valid], y[valid]
    ax.scatter(x, y, s=24, alpha=0.6)
    if len(x):
        lower = min(x.min(), y.min())
        upper = max(x.max(), y.max())
        ax.plot([lower, upper], [lower, upper], "k--", linewidth=1.2)
        rho = spearmanr(x, y, nan_policy="omit").statistic
        ax.text(0.04, 0.95, f"n={len(x)}, Spearman={rho:.2f}", transform=ax.transAxes, va="top")
    if use_log:
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel(f"Observed {label}")
    ax.set_ylabel(f"LSTM {label}")
    ax.set_title(label)
    ax.grid(True, which="both", alpha=0.2)
fig.suptitle("Paired Observed–LSTM Comparison After Common-Unit Refit", fontsize=17)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUTPUT_DIR / "03_paired_parameter_comparisons.png", dpi=180, bbox_inches="tight")
plt.show()

paired[[
    "gauge_id", "ln_a_obs", "ln_a_lstm", "b_obs", "b_lstm",
    "Q10_recession_obs", "Q10_recession_lstm",
    "Q90_recession_obs", "Q90_recession_lstm",
    "dS_mm_obs", "dS_mm_lstm",
]].head(20)

# %% [cell 8]
# 8. Storage discrepancy categories and final diagnostics
storage = paired[["gauge_id", "dS_mm_obs", "dS_mm_lstm"]].dropna().copy()
storage = storage[(storage["dS_mm_obs"] > 0) & (storage["dS_mm_lstm"] > 0)]
storage["difference_mm"] = storage["dS_mm_lstm"] - storage["dS_mm_obs"]
storage["absolute_difference_mm"] = storage["difference_mm"].abs()
storage["ratio_lstm_over_obs"] = storage["dS_mm_lstm"] / storage["dS_mm_obs"]
storage["log10_ratio"] = np.log10(storage["ratio_lstm_over_obs"])

summary = pd.Series({
    "paired_basins": len(storage),
    "observed_median_mm": storage["dS_mm_obs"].median(),
    "lstm_median_mm": storage["dS_mm_lstm"].median(),
    "median_difference_mm": storage["difference_mm"].median(),
    "mean_difference_mm": storage["difference_mm"].mean(),
    "median_ratio_lstm_over_obs": storage["ratio_lstm_over_obs"].median(),
    "percent_lstm_lower": 100 * (storage["difference_mm"] < 0).mean(),
    "percent_within_10_mm": 100 * (storage["absolute_difference_mm"] <= 10).mean(),
    "percent_within_factor_2": 100 * storage["ratio_lstm_over_obs"].between(0.5, 2).mean(),
    "spearman_storage": spearmanr(storage["dS_mm_obs"], storage["dS_mm_lstm"]).statistic,
})
print(summary)
summary.rename("value").to_csv(OUTPUT_DIR / "final_storage_summary.csv")
storage.sort_values("absolute_difference_mm", ascending=False).to_csv(
    OUTPUT_DIR / "storage_paired_diagnostics.csv", index=False
)

fig, axes = plt.subplots(2, 2, figsize=(13, 10))
axes[0, 0].hist(np.log10(storage["dS_mm_obs"]), bins=32, alpha=0.55, label="Observed")
axes[0, 0].hist(np.log10(storage["dS_mm_lstm"]), bins=32, alpha=0.55, label="LSTM")
axes[0, 0].set_xlabel("log10(dynamic storage, mm)")
axes[0, 0].set_ylabel("Basins")
axes[0, 0].legend()

axes[0, 1].scatter(storage["dS_mm_obs"], storage["dS_mm_lstm"], s=24, alpha=0.6)
lo = min(storage["dS_mm_obs"].min(), storage["dS_mm_lstm"].min())
hi = max(storage["dS_mm_obs"].max(), storage["dS_mm_lstm"].max())
axes[0, 1].plot([lo, hi], [lo, hi], "k--")
axes[0, 1].set_xscale("log"); axes[0, 1].set_yscale("log")
axes[0, 1].set_xlabel("Observed storage (mm)")
axes[0, 1].set_ylabel("LSTM storage (mm)")

axes[1, 0].hist(storage["log10_ratio"], bins=36, color="slateblue", alpha=0.8)
axes[1, 0].axvline(0, color="black", linestyle="--")
axes[1, 0].set_xlabel("log10(LSTM / observed storage)")
axes[1, 0].set_ylabel("Basins")

categories = pd.cut(
    storage["absolute_difference_mm"],
    bins=[-np.inf, 10, 50, 100, 500, 1000, np.inf],
    labels=["<=10", "10-50", "50-100", "100-500", "500-1000", ">1000"],
)
counts = categories.value_counts().sort_index()
axes[1, 1].bar(counts.index.astype(str), counts.values, color="darkcyan")
axes[1, 1].set_xlabel("Absolute difference class (mm)")
axes[1, 1].set_ylabel("Basins")
axes[1, 1].tick_params(axis="x", rotation=25)

fig.suptitle("Dynamic Storage After Identical Common-Unit Recession Analysis", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(OUTPUT_DIR / "04_storage_distribution_diagnostics.png", dpi=180, bbox_inches="tight")
plt.show()

# %% [cell 9]
# 9. Nationwide maps with common observed/LSTM color scales
if not US_STATES_FILE.exists():
    raise FileNotFoundError(f"US state GeoJSON not found: {US_STATES_FILE}")

states = gpd.read_file(US_STATES_FILE)
contiguous_states = states[~states["name"].isin(["Alaska", "Hawaii", "Puerto Rico"])]
map_table = paired.merge(
    topo[["gauge_id", "gauge_lat", "gauge_lon"]], on="gauge_id", how="left"
).dropna(subset=["gauge_lat", "gauge_lon"])


def robust_limits(values, low=0.02, high=0.98):
    values = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if values.empty:
        return np.nan, np.nan
    lower, upper = values.quantile([low, high])
    if not np.isfinite(lower) or not np.isfinite(upper) or lower == upper:
        lower, upper = values.min(), values.max()
    return float(lower), float(upper)


def draw_background(ax):
    contiguous_states.plot(
        ax=ax, facecolor="whitesmoke", edgecolor="silver", linewidth=0.7, zorder=1
    )
    ax.set_xlim(-127, -66)
    ax.set_ylim(24, 50)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(True, linestyle="--", alpha=0.25)


def plot_observed_lstm_difference_maps(
    table, observed_col, lstm_col, label, output_name,
    cmap="viridis", use_log=False,
):
    data = table[["gauge_lon", "gauge_lat", observed_col, lstm_col]].copy()
    for column in [observed_col, lstm_col]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.replace([np.inf, -np.inf], np.nan)
    pooled = pd.concat([data[observed_col], data[lstm_col]], ignore_index=True).dropna()

    if use_log:
        positive = pooled[pooled > 0]
        vmin, vmax = robust_limits(positive)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin <= 0 or vmax <= vmin:
            raise ValueError(f"Cannot construct logarithmic limits for {label}")
        common_norm = LogNorm(vmin=vmin, vmax=vmax, clip=True)
    else:
        vmin, vmax = robust_limits(pooled)
        common_norm = Normalize(vmin=vmin, vmax=vmax, clip=True)

    difference_col = f"difference_{lstm_col}_minus_{observed_col}"
    data[difference_col] = data[lstm_col] - data[observed_col]
    valid_difference = data[difference_col].dropna()
    difference_limit = valid_difference.abs().quantile(0.98)
    if not np.isfinite(difference_limit) or difference_limit <= 0:
        difference_limit = valid_difference.abs().max()
    difference_norm = TwoSlopeNorm(
        vmin=-difference_limit, vcenter=0.0, vmax=difference_limit
    )

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5))
    configurations = [
        (observed_col, f"Observed {label}", cmap, common_norm),
        (lstm_col, f"LSTM {label}", cmap, common_norm),
        (difference_col, f"LSTM - Observed {label}", "coolwarm", difference_norm),
    ]
    for ax, (column, title, color_map, norm) in zip(axes, configurations):
        draw_background(ax)
        plot_data = data.dropna(subset=[column])
        if use_log and column != difference_col:
            plot_data = plot_data[plot_data[column] > 0]
        scatter = ax.scatter(
            plot_data["gauge_lon"], plot_data["gauge_lat"],
            c=plot_data[column], cmap=color_map, norm=norm,
            s=32, alpha=0.88, edgecolors="black", linewidths=0.25, zorder=2,
        )
        ax.set_title(title, fontsize=14, fontweight="bold")
        colorbar = fig.colorbar(scatter, ax=ax, fraction=0.035, pad=0.025)
        colorbar.set_label(label if column != difference_col else f"Difference in {label}")
    fig.suptitle(
        f"CAMELS {label}: common observed/LSTM scales; colors clipped at pooled 2-98%",
        fontsize=16,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    figure_path = OUTPUT_DIR / output_name
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.show()
    print("Saved:", figure_path)
    print(f"Common observed/LSTM limits for {label}: {vmin:.6g} to {vmax:.6g}")
    print(f"Difference limit for {label}: +/-{difference_limit:.6g}")


# Storage uses a logarithmic common scale because its distribution is strongly skewed.
plot_observed_lstm_difference_maps(
    map_table,
    observed_col="dS_mm_obs",
    lstm_col="dS_mm_lstm",
    label="dynamic storage range (mm)",
    output_name="05_map_dynamic_storage_observed_lstm_difference.png",
    cmap="viridis",
    use_log=True,
)

# ln(a) is directly comparable because both fits now use Q in mm/day.
plot_observed_lstm_difference_maps(
    map_table,
    observed_col="ln_a_obs",
    lstm_col="ln_a_lstm",
    label="ln(a), common mm/day basis",
    output_name="06_map_ln_a_observed_lstm_difference.png",
    cmap="magma_r",
    use_log=False,
)

plot_observed_lstm_difference_maps(
    map_table,
    observed_col="b_obs",
    lstm_col="b_lstm",
    label="recession exponent b",
    output_name="07_map_b_observed_lstm_difference.png",
    cmap="viridis",
    use_log=False,
)
