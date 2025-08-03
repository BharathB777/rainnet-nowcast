# update_era5.py
from datetime import datetime
import cdsapi

today = datetime.utcnow().date()
year = today.year
month = f"{today.month:02d}"
day = f"{today.day:02d}"

file_path = f"data/ecmwf/era5_{year}{month}{day}.nc"

c = cdsapi.Client()
c.retrieve(
    'reanalysis-era5-single-levels',
    {
        'product_type': 'reanalysis',
        'variable': '2m_temperature',
        'year': str(year),
        'month': month,
        'day': day,
        'time': '12:00',
        'format': 'netcdf'
    },
    file_path
)
