# train.py

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from model.rainnet_model import RainNet
from tqdm import tqdm

# ----- Configuration -----
EPOCHS = 20
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INPUT_PATH = "data/train/input"
TARGET_PATH = "data/train/target"
MODEL_SAVE_PATH = "model/rain_model.pth"
os.makedirs("model", exist_ok=True)

# ----- Dataset Definition -----
class RainDataset(Dataset):
    def __init__(self, input_dir, target_dir):
        self.input_files = sorted(os.listdir(input_dir))
        self.target_files = sorted(os.listdir(target_dir))
        assert len(self.input_files) == len(self.target_files), "Input and target file count mismatch!"
        self.input_dir = input_dir
        self.target_dir = target_dir

    def __len__(self):
        return len(self.input_files)

    def __getitem__(self, idx):
        input_path = os.path.join(self.input_dir, self.input_files[idx])
        target_path = os.path.join(self.target_dir, self.target_files[idx])

        input_array = np.load(input_path)         # [12, 64, 64]
        target_array = np.load(target_path)       # [64, 64]

        input_tensor = torch.tensor(input_array, dtype=torch.float32)  # [12, 64, 64]
        target_tensor = torch.tensor(target_array, dtype=torch.float32).unsqueeze(0)  # [1, 64, 64]

        return input_tensor, target_tensor

# ----- Load Data -----
print("[INFO] Loading dataset...")
dataset = RainDataset(INPUT_PATH, TARGET_PATH)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ----- Load Model -----
model = RainNet(in_channels=12, out_channels=1).to(DEVICE)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ----- Training Loop -----
print("[INFO] Starting training...")
best_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0

    for input, target in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        input, target = input.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(input)  # [B, 1, 64, 64]
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(dataloader)
    print(f"[INFO] Epoch {epoch+1}: Avg Loss = {avg_loss:.6f}")

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"[INFO] Saved best model with loss {best_loss:.6f}")

print("[INFO] Training completed.")
