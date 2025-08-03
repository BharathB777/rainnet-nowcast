# download_ecmwf_safe.py
import cdsapi
import os
import time

output_dir = 'data/ecmwf/'
os.makedirs(output_dir, exist_ok=True)

# Output file
output_file = os.path.join(output_dir, 'era5_india_latest.nc')

# Connect to CDS
c = cdsapi.Client()

print("🌍 Requesting ERA5 data for India...")

try:
    # Submit job
    result = c.retrieve(
        'reanalysis-era5-single-levels',
        {
            'product_type': 'reanalysis',
            'variable': [
                '2m_temperature', 'specific_humidity',
                '10m_u_component_of_wind', '10m_v_component_of_wind',
                'total_precipitation'
            ],
            'year': '2025',
            'month': '07',
            'day': '28',
            'time': [f"{h:02d}:00" for h in range(24)],
            'area': [37.5, 68, 8.5, 97],  # India
            'grid': [0.25, 0.25],
            'format': 'netcdf',
        }
    )

    # Wait and download
    print("⏳ Waiting for download...")
    result.download(output_file)

    print(f"✅ Downloaded: {output_file}")
    print(f"📁 Size: {os.path.getsize(output_file) / 1024:.2f} KB")

except Exception as e:
    print(f"❌ CDS API Error: {e}")
    print("💡 Try again later — server might be busy")