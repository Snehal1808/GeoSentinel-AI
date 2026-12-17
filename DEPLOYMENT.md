# GeoSentinel AI — Streamlit-only deployment

## Streamlit Community Cloud

1. Select Snehal1808/GeoSentinel-AI in Streamlit Community Cloud.
2. Set the main file path to app.py.
3. Deploy from the main branch.
4. Confirm artifacts/best_flood_unet.pth is present.
5. No FastAPI service, Render backend, API URL variable, or API secret is required.

## Local Windows

1. Install Python 3.10 or 3.11.
2. Run setup_windows.bat.
3. Run run_dashboard.bat.
4. Open http://localhost:8501.

## Resource guidance

- Tiled inference uses one tile per batch to limit peak memory.
- Default upload limit: 100 MB (MAX_UPLOAD_MB).
- Default scene limit: 25 million pixels (MAX_PIXELS).
- CPU inference is supported; CUDA is used only when available.
- Test with a small AOI first. Free Streamlit hosting has limited memory and CPU.
- Do not raise limits unless the hosting instance can accommodate raster, model and geospatial processing memory.

## Input

GeoTIFF with VV in band 1 and VH in band 2, in the same calibration/scaling convention used during training. Before/after inputs must be co-registered and have identical CRS, dimensions and affine transform.
