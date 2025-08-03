import h5py
import numpy as np
import os
import cv2

# === CONFIG ===
H5_PATH = "data/raw/ecm1.h5"
INPUT_KEY = "IMG_TIR1"
INPUT_FOLDER = "data/input"
TARGET_FOLDER = "data/target"
FRAME_SIZE = (64, 64)  # RainNet input size

# === Ensure output folders exist ===
os.makedirs(INPUT_FOLDER, exist_ok=True)
os.makedirs(TARGET_FOLDER, exist_ok=True)

# === Load H5 file ===
print(f"[INFO] Loading H5 file: {H5_PATH}")
with h5py.File(H5_PATH, 'r') as h5f:
    if INPUT_KEY not in h5f:
        raise KeyError(f"Dataset '{INPUT_KEY}' not found in H5 file.")

    # Get the image data
    data = h5f[INPUT_KEY][()]
    print(f"[INFO] Original shape of '{INPUT_KEY}': {data.shape}")

    # Handle shape like (1, H, W)
    if data.ndim == 3:
        data = data[0]
    elif data.ndim != 2:
        raise ValueError("Unsupported data shape for IMG_TIR1.")

# === Resize image to 64x64 ===
resized = cv2.resize(data, FRAME_SIZE, interpolation=cv2.INTER_AREA)
resized = resized.astype(np.float32)

# === Fake temporal sequence ===
T_total = 18
sequence = np.stack([resized for _ in range(T_total)], axis=0)  # shape (18, 64, 64)

# === Split into input (first 12 frames) and target (last 6 frames) ===
input_seq = sequence[:12]
target_seq = sequence[12:]

# === Save as .npy files ===
np.save(os.path.join(INPUT_FOLDER, "fake_input_000.npy"), input_seq)
np.save(os.path.join(TARGET_FOLDER, "fake_target_000.npy"), target_seq)

print("[DONE] Saved fake input/target pairs:")
print(f" - Input shape:  {input_seq.shape}")
print(f" - Target shape: {target_seq.shape}")
