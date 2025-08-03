# inspect_nc.py
import xarray as xr

# Path to your NetCDF file
file_path = "data/real/test_output.nc"

# Load the dataset
ds = xr.open_dataset(file_path)

# Print dataset info
print("🔍 Dataset Overview:")
print(ds)

print("\n📊 Variables:")
for var in ds.data_vars:
    print(f"  {var}: {ds[var].dims} → Shape: {ds[var].shape}")

print("\n🧭 Coordinates (Dimensions):")
for coord in ds.coords:
    print(f"  {coord}: {ds[coord].shape}")

print("\n✅ Successfully loaded NetCDF file!")