"""
Download ECMWF ERA5 Reanalysis Data for Rainfall Estimation
Uses Copernicus Climate Data Store (CDS) API
"""
import cdsapi
import os
from datetime import datetime, timedelta

# === Configuration ===
# Output directory
output_dir = 'data/ecmwf/'
os.makedirs(output_dir, exist_ok=True)

# Area: [North, West, South, East] → India
INDIA_BOUNDING_BOX = [37.5, 68, 8.5, 97]

# Variables to download (key meteorological inputs)
VARIABLES = [
    '10m_u_component_of_wind',
    '10m_v_component_of_wind',
    '2m_temperature',
    'specific_humidity',
    'total_precipitation',
]

# Grid resolution (0.25° ≈ 25 km)
GRID_RESOLUTION = [0.25, 0.25]

# Time: All 24 hours (hourly)
HOURS = [f"{h:02d}:00" for h in range(24)]

# Delay: ERA5 has ~3-5 day delay
ERA5_DELAY_DAYS = 5


def download_era5_data(date_str, output_file):
    """
    Download ERA5 reanalysis data for a given date.
    
    Args:
        date_str (str): Date in 'YYYY-MM-DD' format
        output_file (str): Path to save NetCDF file
    """
    c = cdsapi.Client()

    year, month, day = date_str.split('-')

    print(f"Downloading ERA5 data for {date_str} over India...")
    print(f"Area: {INDIA_BOUNDING_BOX} (N, W, S, E)")
    print(f"Variables: {', '.join([v.split('_')[-1] for v in VARIABLES])}")
    print(f"Saving to: {output_file}")

    try:
        c.retrieve(
            'reanalysis-era5-single-levels',
            {
                'product_type': 'reanalysis',
                'variable': VARIABLES,
                'year': year,
                'month': month,
                'day': day,
                'time': HOURS,
                'area': INDIA_BOUNDING_BOX,
                'grid': GRID_RESOLUTION,
                'format': 'netcdf',
            },
            output_file
        )
        print(f"Successfully downloaded: {os.path.basename(output_file)}")
    except Exception as e:
        print(f"Error downloading data: {e}")
        print("Make sure you have ~/.cdsapirc configured with your CDS API key.")


def get_latest_date():
    """Get the latest available date (today - delay)."""
    latest = datetime.now() - timedelta(days=ERA5_DELAY_DAYS)
    return latest.strftime('%Y-%m-%d')


if __name__ == "__main__":
    # Option 1: Use latest available date
    target_date = get_latest_date()

    # Option 2: Use a fixed date (uncomment to use)
    # target_date = "2025-07-30"

    # Generate output filename: era5_india_YYYYMMDD.nc
    filename = f"era5_india_{target_date.replace('-', '')}.nc"
    output_path = os.path.join(output_dir, filename)

    # Download data
    download_era5_data(target_date, output_path)

    # Print next steps
    print("\nNext Steps:")
    print(f"1. Check file: {output_path}")
    print("2. Run: python preprocess_ecmwf.py")
    print("3. Then: Upload to Flask app or auto-predict")
