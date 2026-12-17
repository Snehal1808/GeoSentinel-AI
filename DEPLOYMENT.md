# GeoSentinel AI deployment

## Local Windows setup

1. Install Python 3.10 or 3.11.
2. Run `setup_windows.bat` or create a virtual environment and install `requirements.txt`.
3. Start the API in terminal 1: `run_api.bat`.
4. Start the dashboard in terminal 2: `run_dashboard.bat`.
5. Open http://localhost:8501 and confirm that the sidebar shows the API and checkpoint are available.
6. API docs: http://127.0.0.1:8000/docs.

## Separate cloud services

- Deploy `backend.main:app` from `Dockerfile.api`.
- Deploy `app.py` on Streamlit Community Cloud or another Streamlit host.
- Set `GEOSENTINEL_API_URL` on the Streamlit frontend to the public FastAPI URL.
- Ensure the API host contains `artifacts/best_flood_unet.pth`, or set `MODEL_PATH`.
- Optional API settings: `MAX_UPLOAD_MB` (default 250) and `RESULT_TTL_SECONDS` (default 1800).

Streamlit Community Cloud hosts the frontend; the FastAPI service must be hosted separately. Use HTTPS, upload limits, authentication and rate limits before making the API public. Generated result ZIPs use temporary local storage and are prototype-grade; use object storage and automated lifecycle cleanup for production.

## Docker

```bash
docker build -f Dockerfile.api -t geosentinel-api .
docker run --rm -p 8000:8000 geosentinel-api
```

In another terminal:

```bash
docker build -f Dockerfile -t geosentinel-ui .
docker run --rm -p 8501:8501 -e GEOSENTINEL_API_URL=http://host.docker.internal:8000 geosentinel-ui
```
