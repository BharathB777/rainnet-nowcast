# check_file.py
import os

file_path = "D:/RainNet/data/ecmwf/era5_india_20250728.nc"

# Step 1: Print file size
size_kb = os.path.getsize(file_path) / 1024
print(f"📁 File size: {size_kb:.2f} KB")

# Step 2: Read first 100 bytes (to see if it's real NetCDF or HTML error)
with open(file_path, 'rb') as f:
    header = f.read(100)
    print("🔍 First 100 bytes:")
    print(header)

# Step 3: Check if it starts with 'CDF' (NetCDF signature)
if header.startswith(b'CDF'):
    print("✅ Likely a valid NetCDF file")
else:
    print("❌ Not a NetCDF file — possibly HTML or XML error")