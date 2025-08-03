import numpy as np
import torch
from model.rainnet_model import RainNet
import matplotlib.pyplot as plt

# ----- Config -----
MODEL_PATH = "model/rain_model.pth"
INPUT_SAMPLE_PATH = "data/input/fake_input_000.npy"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Load Model -----
model = RainNet(input_channels=6).to(DEVICE)  # input_channels=1 for grayscale frames
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ----- Load Input -----
input_array = np.load(INPUT_SAMPLE_PATH)  # shape: (12, 64, 64)
assert input_array.shape == (12, 64, 64), "Expected shape: (12, 64, 64)"

# Take first 6 frames as input
input_frames = input_array[:6]  # shape: (6, 64, 64)

# ----- Prepare Input Tensor -----
# Convert to shape: (1, 6, 1, 64, 64) → [B, T, C, H, W]
# Stack 6 frames as channels
input_tensor = torch.tensor(input_frames, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)  # shape: (1, 1, 6, 64, 64)

# ----- Predict -----
with torch.no_grad():
    output = model(input_tensor)  # shape: (1, 1, 64, 64)
    output = output.squeeze().cpu().numpy()  # shape: (64, 64)

# ----- Visualize Output -----
plt.imshow(output, cmap='Blues')
plt.title("Predicted Rainfall")
plt.colorbar()
plt.show()
