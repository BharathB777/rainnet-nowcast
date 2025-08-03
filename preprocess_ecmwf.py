"""
Preprocess ECMWF ERA5 NetCDF data for Tamil Nadu and Puducherry for RainNet model.
Extracts variables, crops, resizes, converts units, and saves as input array for CNN-LSTM.
"""

import xarray as xr
import numpy as np
from skimage.transform import resize
import os

# === CONFIGURATION ===
input_file = "D:/RainNet/data/ecmwf/real_era5.nc"
fallback_file = "data/real/test_output.nc"
output_dir = "D:/RainNet/data/processed/"
os.makedirs(output_dir, exist_ok=True)

REGION_BOUNDS = {
    'lat_min': 8.0,
    'lat_max': 13.5,
    'lon_min': 76.0,
    'lon_max': 80.5
}
TARGET_SHAPE = (64, 64)

# === UTILITIES ===
def rescale(data, shape=TARGET_SHAPE):
    return resize(data, shape, anti_aliasing=True, preserve_range=True)

def safe_extract(ds, var_name, time_idx=0, temp_to_celsius=False, scale_factor=None):
    if var_name not in ds:
        print(f" Missing {var_name}, using zeros")
        return np.zeros(TARGET_SHAPE)
    try:
        time_dim = 'time' if 'time' in ds[var_name].dims else 'valid_time'
        data = ds[var_name].isel({time_dim: time_idx}).values
        if temp_to_celsius:
            data -= 273.15
        if scale_factor:
            data *= scale_factor
        return data
    except Exception as e:
        print(f" Failed to extract {var_name}: {e}")
        return np.zeros(TARGET_SHAPE)

# === LOAD DATASET ===
if not os.path.exists(input_file):
    print(f" File not found: {input_file}. Trying fallback...")
    if os.path.exists(fallback_file):
        input_file = fallback_file
    else:
        raise FileNotFoundError(" No input files found!")

print(f" Loading: {os.path.basename(input_file)}")
try:
    ds = xr.open_dataset(input_file, engine='netcdf4')
    print(" Dataset loaded.")
except Exception as e:
    raise RuntimeError(f" Failed to load NetCDF: {e}")

# === CROP TO TAMIL NADU + PUDUCHERRY ===
try:
    ds_crop = ds.sel(
        latitude=slice(REGION_BOUNDS['lat_max'], REGION_BOUNDS['lat_min']),
        longitude=slice(REGION_BOUNDS['lon_min'], REGION_BOUNDS['lon_max'])
    )
    print(" Cropped to Tamil Nadu + Puducherry")
except Exception as e:
    print(f" Could not crop region: {e}")
    ds_crop = ds  # fallback

# === SAVE CROPPED AND CLEANED NETCDF ===
cleaned_nc = os.path.join(output_dir, "cleaned_tn.nc")
try:
    if 't2m' in ds_crop:
        ds_crop['t2m'] = ds_crop['t2m'] - 273.15
    ds_crop.to_netcdf(cleaned_nc)
    print(f" Cleaned NetCDF saved to: {cleaned_nc}")
except Exception as e:
    print(f" Could not save cleaned NetCDF: {e}")

# === EXTRACT & PREPROCESS VARIABLES ===
print(" Extracting and resizing variables...")

t2m = safe_extract(ds_crop, 't2m')  # Already in Celsius
q = safe_extract(ds_crop, 'q')
u10 = safe_extract(ds_crop, 'u10')
v10 = safe_extract(ds_crop, 'v10')
tp = safe_extract(ds_crop, 'tp', scale_factor=1000)  # Convert to mm

# Resize to 64x64
t2m_r = rescale(t2m)
q_r = rescale(q)
u10_r = rescale(u10)
v10_r = rescale(v10)
tp_r = rescale(tp)
dummy = np.zeros(TARGET_SHAPE)

# Stack: (64, 64, 6)
channels = np.stack([t2m_r, q_r, u10_r, v10_r, tp_r, dummy], axis=-1)

# Format: (1, 6, 64, 64, 6)
data_6t = np.tile(channels, (1, 6, 1, 1, 1))

# === SAVE AS .NPY FOR CNN-LSTM ===
output_file = os.path.join(output_dir, 'ecmwf_input.npy')
np.save(output_file, data_6t)

print(" Preprocessing complete.")
print(f" Final shape: {data_6t.shape}")
print(f" Output saved to: {output_file}")
print(" Variables used: t2m (°C), q, u10, v10, tp (mm), dummy")
