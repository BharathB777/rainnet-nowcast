import cdsapi

c = cdsapi.Client()

c.retrieve(
    'reanalysis-era5-single-levels',
    {
        'product_type': 'reanalysis',
        'variable': '2m_temperature',
        'year': '2023',
        'month': '08',
        'day': ['01'],
        'time': [f'{h:02d}:00' for h in range(24)],
        'format': 'netcdf',
        'area': [13.5, 76.0, 8.0, 80.5],  # North, West, South, East (Tamil Nadu + Pondy)
    },
    'D:/RainNet/data/ecmwf/real_era5.nc')
