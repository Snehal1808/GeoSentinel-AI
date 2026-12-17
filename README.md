# GeoSentinel AI

**Satellite-based flood intelligence** built around the existing Sen1Floods11-trained PyTorch U-Net, a FastAPI inference service, and a Streamlit geospatial dashboard.

## V1 capabilities

- Flood/water segmentation from two-band Sentinel-1 VV/VH GeoTIFF imagery.
- Reuses the existing `artifacts/best_flood_unet.pth` checkpoint; no retraining is needed.
- Tiled inference with per-chip 2nd–98th percentile normalization matching the Colab training pipeline.
- Georeferenced flood probability and binary-mask GeoTIFFs.
- WGS84 GeoJSON flood polygons and CRS-aware approximate flood-area estimates.
- Before/after screening by running the same model on both co-registered scenes and differencing masks.
- Potential infrastructure exposure screening against user-provided GeoJSON assets.
- Downloadable ZIP analysis outputs and FastAPI endpoints.

**Scope:** Sen1Floods11 labels water extent; the model does not prove that all detected water is newly flooded. This release does not include a trained building-damage classifier, a Siamese change detector, or verified road accessibility analysis. Outputs require human review and are not official emergency-response products.

## Existing model checkpoint

`artifacts/best_flood_unet.pth` is the already-trained checkpoint, with 2 input channels, base width 16, best validation IoU 0.5236 at epoch 21. The app loads this checkpoint directly. Do not retrain unless you intentionally change the model or training data.

## Run locally (Windows)

Python 3.10 or 3.11 recommended.

1. Extract/clone the repository.
2. Double-click `setup_windows.bat` once.
3. Open two terminals in the repository folder.
4. Run `run_api.bat` in the first terminal.
5. Run `run_dashboard.bat` in the second terminal.
6. Open http://localhost:8501. API docs are at http://127.0.0.1:8000/docs.

Manual setup:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then start the API with `uvicorn backend.main:app --host 127.0.0.1 --port 8000` and the UI with `streamlit run app.py`.

## Docker

```bash
docker build -f Dockerfile.api -t geosentinel-api .
docker run --rm -p 8000:8000 geosentinel-api
```

For the dashboard in a second container:

```bash
docker build -f Dockerfile -t geosentinel-ui .
docker run --rm -p 8501:8501 -e GEOSENTINEL_API_URL=http://host.docker.internal:8000 geosentinel-ui
```

For separate cloud deployments, deploy FastAPI and Streamlit independently. Set `GEOSENTINEL_API_URL` on Streamlit to the public API URL; keep `artifacts/best_flood_unet.pth` on the API host or configure `MODEL_PATH`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API and checkpoint health |
| GET | `/api/v1/model` | Checkpoint metadata |
| POST | `/api/v1/analyze` | Flood segmentation and result ID |
| POST | `/api/v1/compare` | Run model on two co-registered scenes and compare masks |
| POST | `/api/v1/exposure` | Intersect flood mask with infrastructure GeoJSON |
| GET | `/results/{result_id}/download` | Download result ZIP |

Results are temporarily stored and expire after `RESULT_TTL_SECONDS` (default 30 minutes). Upload size is limited by `MAX_UPLOAD_MB` (default 250 MB).

## Input requirements

- GeoTIFF with at least two bands: VV in band 1 and VH in band 2, in training order.
- Compatible Sentinel-1 calibration, terrain correction, and scaling convention.
- A valid CRS for geospatial exports and area estimation.
- Before/after comparison requires matching CRS, affine transform, dimensions, and pixel alignment.
- Infrastructure input must be a GeoJSON FeatureCollection.

## Evaluation provenance

Reported from the Colab training run: validation IoU 52.36%; held-out test IoU 47.26%, Dice/F1 64.18%, precision 78.87%, recall 54.11%. These results apply to the Sen1Floods11 split, not arbitrary regions.

## Tests

```bash
pytest -q
```
