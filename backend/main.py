import os, tempfile
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from models.flood.inference import predict_geotiff
from utils.config import MODEL_PATH, FLOOD_THRESHOLD

app = FastAPI(title="GeoSentinel AI API", version="0.1.0")

@app.get("/health")
def health():
    return {"status": "ok", "model_exists": os.path.exists(MODEL_PATH)}

@app.post("/flood/predict")
async def flood_predict(file: UploadFile = File(...), threshold: float = FLOOD_THRESHOLD):
    if not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(400, "Upload a GeoTIFF (.tif or .tiff).")
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(503, f"Model checkpoint not found at {MODEL_PATH}")
    tmp = tempfile.mkdtemp(prefix="geosentinel_")
    input_path = os.path.join(tmp, "input.tif")
    prob_path = os.path.join(tmp, "probability.tif")
    mask_path = os.path.join(tmp, "mask.tif")
    with open(input_path, "wb") as f:
        f.write(await file.read())
    try:
        predict_geotiff(input_path, MODEL_PATH, prob_path, mask_path, threshold=threshold)
    except Exception as exc:
        raise HTTPException(500, str(exc))
    return {"message": "Prediction complete",
            "probability_file": prob_path, "mask_file": mask_path,
            "note": "Files are stored on the API host; configure persistent storage and authenticated download endpoints before production."}
