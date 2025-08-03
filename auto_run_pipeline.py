import subprocess
import datetime
import os

# Optional: Create logs folder if it doesn't exist
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, "auto_run.log")

def log(message):
    """Log messages to both console and UTF-8 encoded log file."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted = f"[{timestamp}] {message}"
    print(formatted)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(formatted + "\n")


def run_script(script_path):
    """Run a Python script and log output."""
    log(f"Running {script_path} ...")
    try:
        result = subprocess.run(["python", script_path], capture_output=True, text=True, check=True)
        log(result.stdout)
    except subprocess.CalledProcessError as e:
        log(f"Error while running {script_path}")
        log(e.stderr)
        raise

if __name__ == "__main__":
    log(" Auto Pipeline Started")

    try:
        # Step 1: Download ERA5 data (edit if you want to use fixed version)
        run_script("download_ecmwf.py")

        # Step 2: Preprocess data for prediction
        run_script("preprocess_ecmwf.py")

        # Step 3: Run prediction (RainNet or any model)
        run_script("predict.py")

        # Step 4: Visualize prediction results
        run_script("visualize_output.py")

        log("✅ All steps completed successfully!")

    except Exception as e:
        log(f" Pipeline failed: {str(e)}")

    log(" Auto Pipeline Ended\n" + "-"*50 + "\n")
