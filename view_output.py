import xarray as xr

# Open the downloaded ERA5 NetCDF file
ds = xr.open_dataset("D:/RainNet/data/ecmwf/real_era5.nc", engine="netcdf4")

# Print dataset information
print(ds)
