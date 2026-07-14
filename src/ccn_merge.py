"""
Merge ARM ENA ACSM chemistry and CCN/SMPS datasets into a single co-located dataset.

Overlap window: 2023-04-04 to 2023-09-28
Strategy: resample CCN (15-min) to 30-min means to match ACSM cadence, then inner join.
Output: ccn_data/ccn_acsm_merged.nc
"""

import glob
import numpy as np
import pandas as pd
import scipy.io as sio
import xarray as xr
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "ccn_data"
ACSM_DIR = DATA_DIR / "enaacsmcdceC1.c1"
CCN_DIR  = DATA_DIR / "enaaosccnsmpskappaC1.c1"
OUT_FILE = DATA_DIR / "ccn_acsm_merged.nc"

OVERLAP_START = "2023-04-04"
OVERLAP_END   = "2023-09-28"

ACSM_VARS = [
    "total_organics_CDCE",
    "sulfate_CDCE",
    "nitrate_CDCE",
    "ammonium_CDCE",
    "chloride_CDCE",
    "acsm_vol_conc_CDCE",
]
ACSM_QC_VARS = [v.replace("_CDCE", "") if v.endswith("_CDCE") else v for v in ACSM_VARS]

CCN_VARS = [
    "kappa",
    "N_CCN",
    "critical_diameter",
    "supersaturation_calculated",
    "aerosol_number_concentration",
]


def _decode_time(f):
    """Return pandas DatetimeIndex from ARM base_time + time_offset encoding."""
    base = int(f.variables["base_time"].data)
    offsets = np.array(f.variables["time_offset"].data, dtype=float)
    return pd.to_datetime(base + offsets, unit="s", utc=True).tz_localize(None)


def _qc_mask(f, var_name):
    """Return boolean mask: True where data passes QC.

    ARM flags are bit-packed. Bit 2 (decimal 2) = Bad. Indeterminate-only
    records (bit 1 only, decimal 1) are retained as usable data.
    Also mask ARM fill value -9999.
    """
    qc_key = f"qc_{var_name}"
    data = np.array(f.variables[var_name].data, dtype=float)
    fill_mask = data != -9999.0
    if qc_key in f.variables:
        qc = np.array(f.variables[qc_key].data, dtype=int)
        bad_bit = (qc & 2) == 0  # mask only the Bad bit
        return fill_mask & bad_bit
    return fill_mask


def load_acsm(files):
    """Load and concatenate ACSM files; apply QC flags; return xr.Dataset."""
    times, arrays = [], {v: [] for v in ACSM_VARS}

    for fpath in sorted(files):
        with sio.netcdf_file(fpath, "r", mmap=False) as f:
            t = _decode_time(f)
            times.append(t)
            for v in ACSM_VARS:
                data = np.array(f.variables[v].data, dtype=float)
                # derive the base variable name for QC lookup
                base = v.replace("_CDCE", "")
                mask = _qc_mask(f, base + "_CDCE") if f"qc_{base}_CDCE" in f.variables else _qc_mask(f, base)
                data[~mask] = np.nan
                arrays[v].append(data)

    all_times = pd.DatetimeIndex(np.concatenate([t.values for t in times]))
    ds = xr.Dataset(
        {v: xr.DataArray(np.concatenate(arrays[v]), dims=["time"]) for v in ACSM_VARS},
        coords={"time": all_times},
    )
    # attach units
    units_map = {
        "total_organics_CDCE": "ug/m^3",
        "sulfate_CDCE": "ug/m^3",
        "nitrate_CDCE": "ug/m^3",
        "ammonium_CDCE": "ug/m^3",
        "chloride_CDCE": "ug/m^3",
        "acsm_vol_conc_CDCE": "cm^3/m^3",
    }
    for v, u in units_map.items():
        ds[v].attrs["units"] = u
    return ds.sortby("time")


def load_ccn(files):
    """Load and concatenate CCN files; apply QC flags; return xr.Dataset."""
    times, arrays = [], {v: [] for v in CCN_VARS}

    for fpath in sorted(files):
        with sio.netcdf_file(fpath, "r", mmap=False) as f:
            t = _decode_time(f)
            times.append(t)
            for v in CCN_VARS:
                data = np.array(f.variables[v].data, dtype=float)
                mask = _qc_mask(f, v)
                data[~mask] = np.nan
                arrays[v].append(data)

    all_times = pd.DatetimeIndex(np.concatenate([t.values for t in times]))
    ds = xr.Dataset(
        {v: xr.DataArray(np.concatenate(arrays[v]), dims=["time"]) for v in CCN_VARS},
        coords={"time": all_times},
    )
    units_map = {
        "kappa": "1",
        "N_CCN": "1/cm^3",
        "critical_diameter": "nm",
        "supersaturation_calculated": "%",
        "aerosol_number_concentration": "1/cm^3",
    }
    for v, u in units_map.items():
        ds[v].attrs["units"] = u
    return ds.sortby("time")


def main():
    acsm_files = sorted(ACSM_DIR.glob("*.nc"))
    ccn_files  = sorted(CCN_DIR.glob("*.nc"))

    print(f"ACSM files: {len(acsm_files)}")
    print(f"CCN  files: {len(ccn_files)}")

    print("Loading ACSM ...")
    ds_acsm = load_acsm(acsm_files)
    ds_acsm = ds_acsm.sel(time=slice(OVERLAP_START, OVERLAP_END))
    print(f"  ACSM loaded: {ds_acsm.time.size} records")

    print("Loading CCN ...")
    ds_ccn = load_ccn(ccn_files)
    ds_ccn = ds_ccn.sel(time=slice(OVERLAP_START, OVERLAP_END))
    print(f"  CCN loaded: {ds_ccn.time.size} records")

    # resample BOTH to a common 30-min grid
    # (both datasets have irregular sub-minute timestamps that never land on the same tick)
    print("Resampling both datasets to 30-min grid ...")
    ds_acsm_30 = ds_acsm.resample(time="30min").mean()
    ds_ccn_30  = ds_ccn.resample(time="30min").mean()
    print(f"  ACSM resampled: {ds_acsm_30.time.size} records")
    print(f"  CCN  resampled: {ds_ccn_30.time.size} records")

    # inner merge on common 30-min grid
    print("Merging on time (inner join) ...")
    ds_merged = xr.merge([ds_acsm_30, ds_ccn_30], join="inner")
    print(f"  Merged records: {ds_merged.time.size}")

    # global attributes
    ds_merged.attrs.update({
        "title": "ARM ENA ACSM + CCN merged dataset",
        "site": "Eastern North Atlantic (ENA), Graciosa Island, Azores",
        "lat": 39.09,
        "lon": -28.03,
        "alt_m": 30.5,
        "overlap_start": OVERLAP_START,
        "overlap_end": OVERLAP_END,
        "acsm_datastream": "enaacsmcdceC1.c1",
        "ccn_datastream": "enaaosccnsmpskappaC1.c1",
        "time_resolution": "30 min",
        "qc_applied": "ARM bit-packed QC: Bad bit (bit 2) masked; Indeterminate-only records retained. Fill value -9999 masked.",
        "cdce_correction": "ACSM variables use composition-dependent collection efficiency (CDCE)",
    })

    print(f"Saving to {OUT_FILE} ...")
    ds_merged.to_netcdf(OUT_FILE)
    print("Done.")

    # quick sanity checks
    assert ds_merged.time.size > 0, "Merged dataset is empty"
    assert pd.Index(ds_merged.time.values).is_monotonic_increasing, "Time not monotonic"
    print(f"\nSanity checks passed. Final dataset: {ds_merged.time.size} x {len(ds_merged.data_vars)} variables")
    print(ds_merged)


if __name__ == "__main__":
    main()
