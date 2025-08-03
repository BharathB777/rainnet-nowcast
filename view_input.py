# view_input.py
import numpy as np
import matplotlib.pyplot as plt

# Load the processed input
data = np.load('data/real/insat_real_input.npy')  # Shape: (1, 6, 64, 64, 6)

# Extract IR channel (index 0) from first timestep
ir_image = data[0, 0, :, :, 0]  # (64, 64)

# Plot
plt.figure(figsize=(8, 8))
plt.imshow(ir_image, cmap='RdBu_r', origin='lower')
plt.colorbar(label='Brightness Temp (K)')
plt.title("INSAT-3D IR Channel (First Timestep)")
plt.xlabel("Pixel")
plt.ylabel("Pixel")
plt.show()