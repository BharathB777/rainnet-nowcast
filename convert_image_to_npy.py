# convert_image_to_npy.py

from PIL import Image
import numpy as np
import os

# ----- Config -----
IMAGE_PATH = "ecm_update.png"
OUTPUT_PATH = "ecmwf_input.npy"
TARGET_SIZE = (64, 64)
NUM_CHANNELS = 6
NUM_FRAMES = 6

# ----- Load and Resize Image -----
if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")

img = Image.open(IMAGE_PATH).convert("L").resize(TARGET_SIZE)  # convert to grayscale
gray_array = np.array(img).astype(np.float32) / 255.0          # shape: (64, 64), values in [0, 1]

# ----- Apply Custom Colormap -----
# Light (0.0–0.3): Green (0, 1, 0)
# Moderate (0.3–0.6): Yellow (1, 1, 0)
# Severe (0.6–1.0): Red (1, 0, 0)

rgb_array = np.zeros((64, 64, 3), dtype=np.float32)

light_mask = gray_array <= 0.3
moderate_mask = (gray_array > 0.3) & (gray_array <= 0.6)
severe_mask = gray_array > 0.6

rgb_array[light_mask] = [0.0, 1.0, 0.0]     # green
rgb_array[moderate_mask] = [1.0, 1.0, 0.0]  # yellow
rgb_array[severe_mask] = [1.0, 0.0, 0.0]    # red

# ----- Create 6-Channel Frame -----
frame = np.zeros((64, 64, NUM_CHANNELS), dtype=np.float32)
frame[:, :, :3] = rgb_array
frame[:, :, 3:] = rgb_array  # duplicate RGB to fill 6 channels

# ----- Stack into Sequence -----
sequence = np.stack([frame] * NUM_FRAMES, axis=0)
final_input = np.expand_dims(sequence, axis=0)

# ----- Save as .npy -----
np.save(OUTPUT_PATH, final_input)
print(f"✅ Saved .npy file: {OUTPUT_PATH}")
print(f"Shape: {final_input.shape}")
print(f"Min: {final_input.min():.4f}, Max: {final_input.max():.4f}, Mean: {final_input.mean():.4f}")
