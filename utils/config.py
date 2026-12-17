import os
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/best_flood_unet.pth")
FLOOD_THRESHOLD = float(os.getenv("FLOOD_THRESHOLD", "0.5"))
