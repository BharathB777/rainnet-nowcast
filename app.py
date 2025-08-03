# app.py - RainNet: Rainfall Estimation System

from flask import Flask, request, jsonify, render_template_string, send_file
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# Import your deep learning model
from model.rainnet_model import RainNet  # ✅ Corrected import path

# For map plotting
import cartopy.crs as ccrs
import cartopy.feature as cfeature

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ----- Device -----
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ----- Load the trained model -----
try:
    model = RainNet(input_channels=6).to(DEVICE)  # ✅ Match training config
    model.load_state_dict(torch.load('model/rain_model.pth', map_location=DEVICE))  # ✅ Corrected path
    model.eval()
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# ----- HTML Form -----
HTML_FORM = '''
<!DOCTYPE html>
<html>
<head>
  <title>RainNet - Rainfall Prediction</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 40px; }
    h1 { color: #0066cc; }
    .btn { background-color: #0066cc; color: white; padding: 10px 20px; border: none; cursor: pointer; }
    .btn:hover { background-color: #0055aa; }
  </style>
</head>
<body>
  <h1>RainNet: Rainfall Estimation System</h1>
  <h3>Upload a .npy file (satellite + NWP data) to estimate rainfall</h3>
  <form action="/predict" method="post" enctype="multipart/form-data">
    <input type="file" name="file" required><br><br>
    <button type="submit" class="btn">Upload & Predict</button>
  </form>
</body>
</html>
'''

@app.route('/')
def home():
    return render_template_string(HTML_FORM)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    # Save uploaded file
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(filepath)

    # ----- Load and validate .npy file -----
    try:
        data = np.load(filepath)  # Expected shape: (B, T, H, W, C)
        if data.ndim != 5:
            return jsonify({"error": "Input must be a 5D tensor: (B, T, H, W, C)"}), 400

        # Rearrange to (B, T, C, H, W)
        data = np.transpose(data, (0, 1, 4, 2, 3))  # ✅ Fix channel position
        input_tensor = torch.from_numpy(data).float().to(DEVICE)
    except Exception as e:
        return jsonify({"error": f"Could not load .npy file: {str(e)}"}), 400

    # ----- Run prediction -----
    if model is None:
        return jsonify({"error": "Model failed to load. Cannot predict."}), 500

    try:
        with torch.no_grad():
            output = model(input_tensor)  # shape: (B, 1, H, W)
        predicted_rain = output.squeeze().cpu().numpy()  # shape: (H, W)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

    # ----- Generate rainfall map over India -----
    lon_min, lon_max = 68, 97
    lat_min, lat_max = 8.5, 37.5

    lons = np.linspace(lon_min, lon_max, predicted_rain.shape[1])
    lats = np.linspace(lat_min, lat_max, predicted_rain.shape[0])

    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.coastlines(resolution='10m', linewidth=1)
    ax.add_feature(cfeature.BORDERS, linestyle=':')
    ax.add_feature(cfeature.LAKES, alpha=0.5)
    ax.add_feature(cfeature.RIVERS)

    im = ax.pcolormesh(lons, lats, predicted_rain, cmap='Blues', shading='auto', transform=ccrs.PlateCarree())
    cbar = plt.colorbar(im, ax=ax, orientation='vertical', shrink=0.8)
    cbar.set_label('Rainfall (mm/hr)', fontsize=12)
    ax.set_title("Predicted Rainfall Intensity over India", fontsize=14)

    # ----- Return image -----
    from io import BytesIO
    img_bytes = BytesIO()
    plt.savefig(img_bytes, format='png', bbox_inches='tight')
    img_bytes.seek(0)
    plt.close(fig)

    return send_file(img_bytes, mimetype='image/png')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
