# create_test_file.py
import numpy as np
import os

# Simulate 6-channel input (B=1, T=6, H=64, W=64, C=6)
# Channels: [IR_Brightness_Temp, Water_Vapor, GFS_Rain, U_wind, V_wind, RH]
data = np.zeros((1, 6, 64, 64, 6), dtype=np.float32)

# Simulate realistic patterns
# E.g., cold cloud tops (low IR) in some regions
data[0, :, 20:40, 30:50, 0] = np.random.normal(220, 10, (6, 20, 20))  # Cold cloud (IR ~220K)
data[0, :, 10:20, 10:30, 1] = np.random.uniform(0.3, 0.7, (6, 10, 20))  # Water vapor
data[0, :, :, :, 2] = np.random.exponential(0.1, (6, 64, 64))  # GFS rain
data[0, :, :, :, 3] = np.random.normal(0, 5, (6, 64, 64))  # U-wind
data[0, :, :, :, 4] = np.random.normal(0, 5, (6, 64, 64))  # V-wind
data[0, :, :, :, 5] = np.random.uniform(0.4, 0.9, (6, 64, 64))  # RH

os.makedirs('data/raw', exist_ok=True)
np.save('data/raw/simulated_input.npy', data)
print("✅ Created more realistic simulated input with 6 channels")