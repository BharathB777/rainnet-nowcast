import h5py
import numpy as np
import os
from skimage.transform import resize

# === Configuration ===
file_paths = [
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0015_L1C_SGP_V01R00.h5",
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0045_L1C_SGP_V01R00.h5",
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0115_L1C_SGP_V01R00.h5",
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0145_L1C_SGP_V01R00.h5",
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0215_L1C_SGP_V01R00.h5",
    r"D:\RainNet\data\raw\3RIMG_01AUG2025_0315_L1C_SGP_V01R00.h5"
]

output_dir = 'data/real/'
os.makedirs(output_dir, exist_ok=True)

# Final data shape: (1, 6 timesteps, 64, 64, 6 channels)
data_6ch = np.zeros((1, 6, 64, 64, 6), dtype=np.float32)

# Dataset candidates
channel_candidates = {
    'ir': ['IMG_TIR1', 'IMG_TIR1_RADIANCE', 'IMG_TIR1_TEMP', 'TIR1'],
    'wv': ['IMG_WV', 'IMG_WV_RADIANCE', 'IMG_WV_TEMP', 'WV'],
    'vis': ['IMG_VIS', 'IMG_VIS_ALBEDO', 'IMG_VIS_RADIANCE', 'VIS']
}

def try_reshape_flat(data):
    """Try reshaping a 1D flat array into a 2D square image."""
    if data.ndim == 1:
        size = data.size
        side = int(np.sqrt(size))
        if side * side == size:
            return data.reshape((side, side))
        else:
            return None
    elif data.ndim == 2:
        return data
    elif data.ndim == 3 and data.shape[2] == 1:
        return data[:, :, 0]
    return None

def find_and_load_dataset(f, names):
    """Search for dataset name in group and load it reshaped if possible."""
    for name in names:
        if name in f:
            raw = f[name][:]
            reshaped = try_reshape_flat(raw)
            if reshaped is not None:
                return reshaped
    return None

# === Process Files ===
for i, file_path in enumerate(file_paths):
    print(f"\n📂 Processing: {os.path.basename(file_path)}")

    try:
        with h5py.File(file_path, 'r') as f:
            ir_data = find_and_load_dataset(f, channel_candidates['ir'])
            wv_data = find_and_load_dataset(f, channel_candidates['wv'])
            vis_data = find_and_load_dataset(f, channel_candidates['vis'])

            if ir_data is None:
                print("❌ Could not find or reshape IR data")
                continue
            if wv_data is None:
                print("❌ Could not find or reshape WV data")
                continue
            if vis_data is None:
                print("❌ Could not find or reshape VIS data")
                continue

            print(f"  ✅ Shapes - IR: {ir_data.shape}, WV: {wv_data.shape}, VIS: {vis_data.shape}")

            # Resize to 64x64
            ir_resized = resize(ir_data, (64, 64), anti_aliasing=True)
            wv_resized = resize(wv_data, (64, 64), anti_aliasing=True)
            vis_resized = resize(vis_data, (64, 64), anti_aliasing=True)

            # Stack 3 channels (IR, WV, VIS)
            data_3ch = np.stack([ir_resized, wv_resized, vis_resized], axis=-1)

            # Fill first 3 channels of 6 (remaining 3 left as zero)
            data_6ch[0, i, :, :, :3] = data_3ch

            print(f"✅ Success: Timestep {i+1}/6 stored")

    except Exception as e:
        print(f"❌ Error reading {file_path}: {e}")

# === Save Output ===
out_path = os.path.join(output_dir, 'insat_real_input.npy')
np.save(out_path, data_6ch)

print(f"\n🎉 Saved: {out_path}")
print(f"   Shape: {data_6ch.shape}")
print(f"   Data range: {data_6ch.min():.3f} to {data_6ch.max():.3f}")
