import xarray as xr
import glob
import os

def load_arm_ccn_kappa(data_dir, pattern="*.nc", vars_to_keep=None):
    """
    Load ARM ENA CCN-kappa NetCDF files into a single xarray Dataset.

    Parameters
    ----------
    data_dir : str
        Path to directory containing downloaded ARM .nc files
    pattern : str
        File matching pattern (default: *.nc)
    vars_to_keep : list or None
        Subset variables to load (None = load all)

    Returns
    -------
    xr.Dataset
        Concatenated dataset along time dimension
    """

    files = sorted(glob.glob(os.path.join(data_dir, pattern)))

    if len(files) == 0:
        raise FileNotFoundError("No NetCDF files found in directory.")

    datasets = []

    for f in files:
        ds = xr.open_dataset(f, decode_times=True)

        if vars_to_keep is not None:
            ds = ds[vars_to_keep]

        datasets.append(ds)

    # concatenate along time (ARM files are time-sliced daily/hourly)
    ds_all = xr.concat(datasets, dim="time")

    # sort just in case timestamps are slightly unordered
    ds_all = ds_all.sortby("time")

    return ds_all


# ---------------------------
# Example usage
# ---------------------------

data_dir = r"C:\Users\ib541\enaaosccnsmpskappaC1.c1"

vars_of_interest = [
    "kappa",
    "N_CCN",
    "aerosol_number_concentration",
    "critical_diameter"
]

ds = load_arm_ccn_kappa(data_dir, vars_to_keep=vars_of_interest)

print(ds)

ds["N_CCN"].plot.hist(bins=100)
ds["kappa"].plot.hist(bins=100)

print(ds["kappa"].min().item(), ds["kappa"].max().item())
print(ds["N_CCN"].min().item(), ds["N_CCN"].max().item())