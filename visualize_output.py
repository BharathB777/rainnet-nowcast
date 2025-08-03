# visualize_output.py
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

# Simulate a rainfall prediction (like from your model)
rainfall_map = np.random.rand(64, 64) * 0.16  # Example: max 0.16 mm/hr

# Define latitude and longitude bounds for India
lon_min, lon_max = 68, 97  # Longitude range for India
lat_min, lat_max = 8.5, 37.5  # Latitude range for India

# Create a grid of latitudes and longitudes
lons = np.linspace(lon_min, lon_max, rainfall_map.shape[1])
lats = np.linspace(lat_min, lat_max, rainfall_map.shape[0])

# Plot using Cartopy
plt.figure(figsize=(10, 8))
ax = plt.axes(projection=ccrs.PlateCarree())
ax.coastlines()
ax.add_feature(cfeature.BORDERS, linestyle=':')
ax.add_feature(cfeature.LAKES, alpha=0.5)
ax.add_feature(cfeature.RIVERS)

# Plot rainfall
cmap = plt.cm.Blues
norm = plt.Normalize(vmin=rainfall_map.min(), vmax=rainfall_map.max())
pcm = ax.pcolormesh(lons, lats, rainfall_map, cmap=cmap, norm=norm, transform=ccrs.PlateCarree())

# Add colorbar
cbar = plt.colorbar(pcm, ax=ax, orientation='vertical', shrink=0.8)
cbar.set_label('Rainfall (mm/hr)', fontsize=12)

# Add title and labels
plt.title("Predicted Rainfall Intensity over India", fontsize=14)
plt.xlabel("Longitude", fontsize=12)
plt.ylabel("Latitude", fontsize=12)

plt.show()