# GeoSentinel AI

**Satellite-based flood intelligence** built around the existing Sen1Floods11-trained PyTorch U-Net, FastAPI inference service, and Streamlit geospatial dashboard.

## V1 capabilities

- Flood/water segmentation from two-band Sentinel-1 VV/VH GeoTIFF imagery.
- Reuses the existing `artifacts/best_flood_unet.pth` checkpoint; no retraining is needed.
- Tiled inference with per-chip 2nd–98th percentile normalization matching the Colab training pipeline.
- Georeferenced flood probability and binary-mask GeoTIFFs.
- GeoJSON flood polygons and CRS-aware approximate flood-area estimates.
- Before/after screening by applying the same U-Net to both co-registered scenes and differencing the masks.
- Potential infrastructure exposure screening against a user-provided GeoJSON FeatureCollection.
- Downloadable ZIP analysis outputs and documented FastAPI endpoints.

**Scope:** Sen1Floods11 labels water extent; the model does not prove that all detected water is newly flooded. This project does not yet include a trained building-localization/damage-classification model, a Siamese neural change detector, or verified road accessibility analysis. Outputs require human review and are not official emergency-response products.

## Existing model checkpoint

`artifacts/best_flood_unet.pth` is the already-trained checkpoint, with 2 input channels, base width 16, best validation IoU 0.5236 at epoch 21. The app loads this checkpoint directly. Do not retrain unless you intentionally change the model or training data.

## Run locally (Windows)

Python 3.10 or 3.11 recommended.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the API in Terminal 1:

```powershell
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Start Streamlit in Terminal 2:

```powershell
streamlit run app.py
```

Open dashboard: http://localhost:8501  
API documentation: http://127.0.0.1:8000/docs

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and checkpoint health |
| GET | `/api/v1/model` | Checkpoint metadata |
| POST | `/api/v1/analyze` | Flood segmentation and result ID |
| POST | `/api/v1/compare` | Run model on two co-registered scenes and compare masks |
| POST | `/api/v1/exposure` | Intersect a flood mask with infrastructure GeoJSON |
| GET | `/results/{result_id}/download` | Download result ZIP |

Set `GEOSENTINEL_API_URL` on the Streamlit host to the FastAPI base URL. Configure `MODEL_PATH` on the API host if the checkpoint is stored elsewhere.

## Input requirements

- GeoTIFF with at least two bands: VV in band 1 and VH in band 2, in training order.
- Compatible Sentinel-1 calibration, terrain correction and scaling convention.
- A valid CRS for geospatial exports and area estimation.
- Before/after comparison requires matching CRS, affine transform, dimensions and pixel alignment.
- Infrastructure input must be a GeoJSON FeatureCollection.

## Evaluation provenance

Reported from the Colab training run: validation IoU 52.36%; held-out test IoU 47.26%, Dice/F1 64.18%, precision 78.87%, recall 54.11%. These are results on the Sen1Floods11 split, not a performance guarantee on arbitrary geographic regions.

## Tests

```bash
pytest -q
```
