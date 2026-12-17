"""FastAPI service for GeoSentinel flood analysis."""
import json
import os
import shutil
import tempfile
import threading
from functools import wraps
import zipfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
from models.flood.inference import load_model, predict_geotiff
from geospatial.polygonize import mask_to_geojson
from geospatial.area import calculate_flood_area
from geospatial.change import compare_masks
from geospatial.exposure import summarize_infrastructure_exposure
from utils.config import MODEL_PATH, FLOOD_THRESHOLD

app = FastAPI(title="GeoSentinel AI API", version="1.0.0",
              description="Satellite flood segmentation and geospatial impact screening.")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "250")) * 1024 * 1024
RESULT_TTL_SECONDS = max(60, int(os.getenv("RESULT_TTL_SECONDS", "1800")))
ANALYSIS_LOCK = threading.Lock()


def serialized_analysis(function):
    """Serialize memory-intensive jobs to prevent concurrent RAM spikes."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        with ANALYSIS_LOCK:
            return function(*args, **kwargs)
    return wrapped


def save_upload(upload: UploadFile, folder: Path, allowed):
    suffix = Path(upload.filename or "upload").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(415, f"Unsupported file type '{suffix}'. Allowed: {', '.join(sorted(allowed))}")
    target = folder / f"{len(list(folder.iterdir()))}_{Path(upload.filename or 'upload').name}"
    size = 0
    with target.open("wb") as output:
        while chunk := upload.file.read(1024 * 1024):
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"Upload exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB limit")
            output.write(chunk)
    return target


def make_zip(folder: Path, names):
    archive = folder / "geosentinel_results.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in names:
            path = folder / name
            if path.exists():
                zf.write(path, arcname=name)
    return archive


def response_summary(folder, summary):
    return {**summary, "result_id": folder.name,
            "download_url": f"/results/{folder.name}/download",
            "expires_in_seconds": RESULT_TTL_SECONDS}


@app.get("/health")
def health():
    return {"status": "ok", "model_available": Path(MODEL_PATH).is_file(),
            "model_path": MODEL_PATH, "threshold": FLOOD_THRESHOLD}


@app.get("/api/v1/model")
@serialized_analysis
def model_metadata():
    if not Path(MODEL_PATH).is_file():
        raise HTTPException(503, f"Checkpoint not found: {MODEL_PATH}")
    _, metadata, _ = load_model(str(MODEL_PATH), device="cpu")
    return {"model": "U-Net", "config": metadata.get("config", {}),
            "epoch": metadata.get("epoch"), "best_validation_iou": metadata.get("best_val_iou"),
            "scope": "Water-extent segmentation; not building damage classification."}


@app.post("/api/v1/analyze")
@serialized_analysis
def analyze(file: UploadFile = File(...), threshold: float = Query(FLOOD_THRESHOLD, ge=0.05, le=0.95)):
    if not Path(MODEL_PATH).is_file():
        raise HTTPException(503, f"Checkpoint not found: {MODEL_PATH}")
    folder = Path(tempfile.mkdtemp(prefix="geosentinel_result_"))
    try:
        source = save_upload(file, folder, {".tif", ".tiff"})
        prob, mask, polygons = folder/"flood_probability.tif", folder/"flood_mask.tif", folder/"flood_polygons.geojson"
        prediction = predict_geotiff(source, MODEL_PATH, prob, mask, threshold=threshold,
                                     tile_size=256, overlap=32, batch_size=1)
        polygon_count = mask_to_geojson(mask, polygons)
        summary = {**prediction, **calculate_flood_area(mask), "polygon_features": polygon_count,
                   "source_filename": Path(file.filename or "scene.tif").name}
        (folder/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        make_zip(folder, ["flood_probability.tif", "flood_mask.tif", "flood_polygons.geojson", "summary.json"])
        return response_summary(folder, summary)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True); raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"Flood analysis failed: {exc}") from exc
    finally:
        file.file.close()


@app.post("/api/v1/compare")
@serialized_analysis
def compare(before: UploadFile = File(...), after: UploadFile = File(...)):
    folder = Path(tempfile.mkdtemp(prefix="geosentinel_compare_"))
    try:
        if not Path(MODEL_PATH).is_file():
            raise HTTPException(503, f"Checkpoint not found: {MODEL_PATH}")
        bsrc = save_upload(before, folder, {".tif", ".tiff"})
        asrc = save_upload(after, folder, {".tif", ".tiff"})
        bp, bm = folder/"before_probability.tif", folder/"before_mask.tif"
        ap, am = folder/"after_probability.tif", folder/"after_mask.tif"
        predict_geotiff(bsrc, MODEL_PATH, bp, bm, tile_size=256, overlap=32, batch_size=1)
        predict_geotiff(asrc, MODEL_PATH, ap, am, tile_size=256, overlap=32, batch_size=1)
        change, geo = folder/"change_classes.tif", folder/"change.geojson"
        summary = compare_masks(bm, am, change, geo)
        (folder/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        make_zip(folder, ["before_probability.tif", "before_mask.tif", "after_probability.tif",
                          "after_mask.tif", "change_classes.tif", "change.geojson", "summary.json"])
        return response_summary(folder, summary)
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True); raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"Before/after analysis failed: {exc}") from exc
    finally:
        before.file.close(); after.file.close()


@app.post("/api/v1/exposure")
@serialized_analysis
def exposure(mask: UploadFile = File(...), assets: UploadFile = File(...)):
    folder = Path(tempfile.mkdtemp(prefix="geosentinel_exposure_"))
    try:
        mask_path = save_upload(mask, folder, {".tif", ".tiff"})
        vector_path = save_upload(assets, folder, {".geojson", ".json"})
        summary = summarize_infrastructure_exposure(mask_path, vector_path)
        collection = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {k:v for k,v in item.items() if k != "geometry"},
             "geometry": item["geometry"]} for item in summary["assets"]]}
        (folder/"infrastructure_exposure.geojson").write_text(json.dumps(collection), encoding="utf-8")
        (folder/"summary.json").write_text(json.dumps({k:v for k,v in summary.items() if k != "assets"}, indent=2), encoding="utf-8")
        make_zip(folder, ["infrastructure_exposure.geojson", "summary.json"])
        return response_summary(folder, {k:v for k,v in summary.items() if k != "assets"})
    except HTTPException:
        shutil.rmtree(folder, ignore_errors=True); raise
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(400, f"Exposure analysis failed: {exc}") from exc
    finally:
        mask.file.close(); assets.file.close()


@app.get("/results/{result_id}/download")
def download_result(result_id: str):
    if (not result_id.startswith(("geosentinel_result_", "geosentinel_compare_", "geosentinel_exposure_"))
            or "/" in result_id or "\\" in result_id or ".." in result_id):
        raise HTTPException(404, "Result not found")
    folder = Path(tempfile.gettempdir()) / result_id
    archive = folder / "geosentinel_results.zip"
    if not archive.is_file():
        raise HTTPException(404, "Result expired or not found.")
    import time
    if time.time() - folder.stat().st_mtime > RESULT_TTL_SECONDS:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(410, "Result expired. Run the analysis again.")
    return FileResponse(archive, filename="geosentinel_results.zip", media_type="application/zip")
