# plot_nc.py
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

file_path = "data/real/test_output.nc"
ds = xr.open_dataset(file_path)

print("Available variables:", list(ds.data_vars))

# === Plot 2m Temperature (t2m) over India ===
if 't2m' in ds:
    # Select the only time step
    data = ds['t2m'].isel(valid_time=0)  # Shape: (721, 1440)
    
    # Convert from Kelvin to Celsius
    data_c = data - 273.15

    # === Crop to India region ===
    # Latitude: 8.5°N to 37.5°N
    # Longitude: 68°E to 97°E
    india_data = data_c.where(
        (data_c.latitude >= 8.5) & 
        (data_c.latitude <= 37.5) & 
        (data_c.longitude >= 68) & 
        (data_c.longitude <= 97),
        drop=True
    )

    # === Plot India-only map ===
    plt.figure(figsize=(10, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([68, 97, 8.5, 37.5], crs=ccrs.PlateCarree())  # India bounds
    ax.coastlines(resolution='10m', linewidth=1)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAKES, alpha=0.5)
    ax.add_feature(cfeature.RIVERS)

    # Use .longitude and .latitude (not .lon/.lat)
    im = ax.pcolormesh(
        india_data.longitude, 
        india_data.latitude, 
        india_data, 
        cmap='RdYlBu_r', 
        transform=ccrs.PlateCarree(),
        shading='auto'
    )
    plt.colorbar(im, label='Temperature (°C)')
    plt.title("2m Temperature (t2m) over India\nFrom ECMWF NetCDF")
    plt.tight_layout()
    plt.show()

else:
    print("❌ 't2m' not found in dataset")