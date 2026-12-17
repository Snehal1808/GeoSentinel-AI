"""GeoSentinel AI: Streamlit-only flood analysis; no remote API required."""
import io
import json
import os
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import streamlit as st
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from models.flood.inference import predict_geotiff, load_model
from geospatial.polygonize import mask_to_geojson
from geospatial.area import calculate_flood_area
from geospatial.change import compare_masks

st.set_page_config(page_title="GeoSentinel AI", page_icon="🛰️", layout="wide")
ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "artifacts" / "best_flood_unet.pth"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_PIXELS = int(os.getenv("MAX_PIXELS", "25000000"))

st.markdown("""<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,.08); padding: 12px; border-radius: 10px;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading trained U-Net checkpoint…")
def get_model(checkpoint):
    return load_model(checkpoint)

def save_upload(upload, folder, filename):
    if upload is None:
        raise ValueError("Please upload a GeoTIFF.")
    if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit.")
    if Path(upload.name).suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Only TIFF files are supported.")
    path = Path(folder) / filename
    path.write_bytes(upload.getvalue())
    return path

def inspect_raster(path):
    with rasterio.open(path) as src:
        if src.count < 2:
            raise ValueError(f"Raster has {src.count} bands; this model requires VV band 1 and VH band 2.")
        if src.width * src.height > MAX_PIXELS:
            raise ValueError(f"Raster has {src.width * src.height:,} pixels; limit is {MAX_PIXELS:,}. Use a smaller AOI.")
        if src.width < 32 or src.height < 32:
            raise ValueError("Raster is too small for tiled U-Net inference.")
        return (src.width, src.height, src.count, str(src.crs) if src.crs else "Missing CRS", src.transform)

def scene_geography(path):
    """Return scene dimensions, CRS and approximate geographic bounds."""
    with rasterio.open(path) as src:
        if src.crs is None:
            raise ValueError(f"{Path(path).name} has no CRS; geographic overlap cannot be checked.")
        bounds = transform_bounds(src.crs, "EPSG:4326", *src.bounds, densify_pts=21)
        return {
            "width": src.width, "height": src.height,
            "crs": str(src.crs), "bounds": bounds,
        }

def validate_scene_overlap(before_path, after_path):
    """Reject clearly disjoint scenes before spending time on model inference."""
    b = scene_geography(before_path)
    a = scene_geography(after_path)
    left = max(b["bounds"][0], a["bounds"][0])
    bottom = max(b["bounds"][1], a["bounds"][1])
    right = min(b["bounds"][2], a["bounds"][2])
    top = min(b["bounds"][3], a["bounds"][3])
    if right <= left or top <= bottom:
        raise ValueError(
            "These TIFFs cover different geographic areas and do not overlap. "
            "Choose a before/after pair for the SAME Sentinel-1 tile or AOI. "
            f"Before scene bounds (lon/lat): {tuple(round(v, 5) for v in b['bounds'])}; "
            f"after scene bounds (lon/lat): {tuple(round(v, 5) for v in a['bounds'])}. "
            "Use acquisitions from different dates over the same location, not two adjacent tiles."
        )
    return b, a, (left, bottom, right, top)

def predict_scene(source, folder, threshold, prefix=""):
    prob = Path(folder) / f"{prefix}flood_probability.tif"
    mask = Path(folder) / f"{prefix}flood_mask.tif"
    info = predict_geotiff(source, str(MODEL_PATH), prob, mask, threshold=threshold,
                           tile_size=256, overlap=32, batch_size=1, output_chunk_rows=256)
    polygon = Path(folder) / f"{prefix}flood_polygons.geojson"
    area = calculate_flood_area(mask)
    # A raster without a CRS can still be segmented and downloaded, but its
    # pixels cannot be converted into trustworthy longitude/latitude polygons.
    try:
        count = mask_to_geojson(mask, polygon)
        geojson_available = True
        geojson_note = None
    except ValueError as exc:
        if "has no CRS" not in str(exc):
            raise
        polygon.unlink(missing_ok=True)
        count = 0
        geojson_available = False
        geojson_note = (
            "The uploaded TIFF has no CRS. Segmentation and GeoTIFF downloads "
            "are available, but GeoJSON polygons and map display are disabled. "
            "Use a georeferenced Sentinel-1 GeoTIFF for geographic exports."
        )
    summary = {
        **info, **area,
        "polygon_features": count,
        "geojson_available": geojson_available,
        "geojson_note": geojson_note,
        "source_filename": Path(source).name,
    }
    return summary, prob, mask, polygon

def preview(path, max_side=768):
    with rasterio.open(path) as src:
        scale = min(1.0, max_side / max(src.width, src.height))
        return src.read(1, out_shape=(max(1, int(src.height*scale)), max(1, int(src.width*scale))),
                        resampling=Resampling.nearest)

def show_geojson_map(geojson_text):
    try:
        import folium
        from streamlit_folium import st_folium
        from shapely.geometry import shape
        geo = json.loads(geojson_text)
        if not geo.get("features"):
            return
        bounds = [shape(feature["geometry"]).bounds for feature in geo["features"]]
        west, south = min(b[0] for b in bounds), min(b[1] for b in bounds)
        east, north = max(b[2] for b in bounds), max(b[3] for b in bounds)
        fmap = folium.Map(location=[(south+north)/2, (west+east)/2],
                          zoom_start=10, tiles="CartoDB positron")
        folium.GeoJson(geo, name="Predicted water extent",
                       style_function=lambda _: {"color":"#1479d2","weight":1,
                                                 "fillColor":"#2699ff","fillOpacity":0.35}).add_to(fmap)
        fmap.fit_bounds([[south, west], [north, east]])
        st.subheader("Geographical flood extent")
        st_folium(fmap, use_container_width=True, height=420, returned_objects=[])
    except Exception as exc:
        st.caption(f"Map preview unavailable: {exc}")

def make_zip(files, summary):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            if file and Path(file).is_file():
                archive.write(file, arcname=Path(file).name)
        archive.writestr("summary.json", json.dumps(summary, indent=2, default=str))
    return buffer.getvalue()

def show_metrics(summary):
    cols = st.columns(4)
    cols[0].metric("Flood pixels", f'{summary.get("flood_pixels", 0):,}')
    area = summary.get("area_km2")
    cols[1].metric("Estimated water area", f"{area:.4f} km²" if area is not None else "Unavailable")
    cols[2].metric("Polygon features", f'{summary.get("polygon_features", 0):,}')
    cols[3].metric("Inference device", str(summary.get("device", "CPU")))
    if summary.get("area_method"):
        st.caption("Area calculation: " + summary["area_method"])
    if summary.get("area_note"):
        st.info(summary["area_note"])

def show_prediction_result(result):
    summary = result["summary"]
    show_metrics(summary)
    prob = result["prob_preview"]
    mask = result["mask_preview"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].imshow(np.ma.masked_invalid(prob), cmap="viridis", vmin=0, vmax=1)
    axes[0].set_title("Flood probability")
    axes[1].imshow(np.ma.masked_where(mask == 255, mask), cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Binary water mask")
    axes[2].imshow(np.ma.masked_invalid(prob), cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(np.ma.masked_where(mask != 1, mask), cmap="autumn", alpha=.65, vmin=0, vmax=1)
    axes[2].set_title("Predicted water overlay")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    if result.get("geojson"):
        try:
            geo = json.loads(result["geojson"])
            if geo.get("features"):
                with st.expander("Flood polygon GeoJSON preview"):
                    st.json({"feature_count": len(geo["features"]), "first_feature": geo["features"][0]})
            else:
                st.info("No flood polygons met the minimum mapping area.")
        except Exception:
            st.caption("GeoJSON preview is unavailable.")
        show_geojson_map(result["geojson"])
    elif summary.get("geojson_note"):
        st.warning(summary["geojson_note"])
    st.download_button("Download complete analysis (ZIP)", result["zip"], "geosentinel_analysis.zip",
                       "application/zip", type="primary", use_container_width=True)
    with st.expander("Full analysis metadata"):
        st.json(summary)

with st.sidebar:
    st.title("🛰️ GeoSentinel AI")
    st.caption("Satellite flood intelligence")
    st.divider()
    if MODEL_PATH.is_file():
        try:
            _, metadata, device = get_model(str(MODEL_PATH))
            st.success("Trained U-Net loaded")
            st.caption(f"Device: {device}")
            if metadata.get("epoch") is not None:
                st.caption(f'Checkpoint epoch: {metadata["epoch"]}')
            if metadata.get("best_val_iou") is not None:
                st.caption(f'Best validation IoU: {metadata["best_val_iou"]:.4f}')
            model_ready = True
        except Exception as exc:
            st.error(f"Checkpoint loading failed: {exc}")
            model_ready = False
    else:
        st.error(f"Checkpoint not found: {MODEL_PATH}")
        model_ready = False
    st.caption("Inference runs directly in Streamlit. No FastAPI URL or Render backend is used.")
    st.caption(f"Upload limit: {MAX_UPLOAD_MB} MB · Pixel limit: {MAX_PIXELS:,}")

st.title("GeoSentinel AI")
st.caption("Sentinel-1 SAR flood and water-extent screening · PyTorch U-Net")
page = st.radio("Workspace", ["Flood analysis", "Before / after comparison",
                              "Infrastructure exposure", "About & limitations"],
                horizontal=True)

if page == "Flood analysis":
    st.subheader("Single-scene flood segmentation")
    st.write("Upload a georeferenced Sentinel-1 GeoTIFF with VV in band 1 and VH in band 2. "
             "Radiometric calibration and scaling must match the training pipeline.")
    uploaded = st.file_uploader("Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="single")
    threshold = st.slider("Flood probability threshold", 0.05, 0.95, 0.50, 0.05)
    if uploaded:
        st.caption(f"Selected {uploaded.name} · {uploaded.size / 1048576:.2f} MB")
    if st.button("Run flood analysis", type="primary", disabled=(uploaded is None or not model_ready)):
        try:
            with st.spinner("Validating GeoTIFF and running tiled U-Net inference…"):
                with tempfile.TemporaryDirectory(prefix="geosentinel_") as folder:
                    source = save_upload(uploaded, folder, "input.tif")
                    width, height, bands, crs, transform = inspect_raster(source)
                    summary, prob, mask, polygon = predict_scene(source, folder, threshold)
                    result = {
                        "summary": summary,
                        "prob_preview": preview(prob),
                        "mask_preview": preview(mask),
                        "geojson": polygon.read_text(encoding="utf-8") if polygon.is_file() else "",
                        "zip": make_zip([prob, mask, polygon], summary),
                    }
                    st.session_state["single_result"] = result
            st.success(f"Analysis completed for {width} × {height} pixels ({bands} bands; CRS: {crs}).")
        except Exception as exc:
            st.error(f"Flood analysis failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    if st.session_state.get("single_result"):
        show_prediction_result(st.session_state["single_result"])

elif page == "Before / after comparison":
    st.subheader("Before / after water-extent screening")
    st.info("The same U-Net is run independently on both co-registered scenes. Masks are differenced; "
            "this is not a Siamese change-detection model.")
    before = st.file_uploader("Before-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="before")
    after = st.file_uploader("After-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="after")
    threshold = st.slider("Flood threshold for both scenes", 0.05, 0.95, 0.50, 0.05, key="compare_threshold")
    if st.button("Compare scenes", type="primary", disabled=(before is None or after is None or not model_ready)):
        try:
            with st.spinner("Running inference on both scenes…"):
                with tempfile.TemporaryDirectory(prefix="geosentinel_compare_") as folder:
                    bpath = save_upload(before, folder, "before.tif")
                    apath = save_upload(after, folder, "after.tif")
                    bi = inspect_raster(bpath)
                    ai = inspect_raster(apath)
                    before_geo, after_geo, overlap_bounds = validate_scene_overlap(bpath, apath)
                    st.write("**Scene coverage check**")
                    coverage_cols = st.columns(2)
                    coverage_cols[0].caption(
                        f"Before: {before_geo['width']} × {before_geo['height']} · "
                        f"{before_geo['crs']} · bounds {tuple(round(v, 4) for v in before_geo['bounds'])}"
                    )
                    coverage_cols[1].caption(
                        f"After: {after_geo['width']} × {after_geo['height']} · "
                        f"{after_geo['crs']} · bounds {tuple(round(v, 4) for v in after_geo['bounds'])}"
                    )
                    st.success(
                        "The scenes have overlapping geographic coverage. "
                        f"Approximate overlap (lon/lat): {tuple(round(v, 4) for v in overlap_bounds)}"
                    )
                    if bi[3] == "Missing CRS" or ai[3] == "Missing CRS":
                        raise ValueError(
                            "Both scenes must have a valid CRS. Re-export the Sentinel-1 TIFFs "
                            "with their original georeferencing before comparison."
                        )
                    bs, bp, bm, _ = predict_scene(bpath, folder, threshold, "before_")
                    ass, ap, am, _ = predict_scene(apath, folder, threshold, "after_")
                    change = Path(folder) / "change_classes.tif"
                    geo = Path(folder) / "change.geojson"
                    # GeoJSON requires a real CRS. Keep pixel-level comparison
                    # outputs available when either input is unreferenced.
                    has_crs = bi[3] != "Missing CRS" and ai[3] != "Missing CRS"
                    comparison = compare_masks(bm, am, change, geo if has_crs else None)
                    comparison["threshold"] = threshold
                    comparison["geojson_available"] = has_crs
                    if not has_crs:
                        comparison["geojson_note"] = (
                            "One or both input TIFFs have no CRS. Pixel-level "
                            "comparison is available, but geographic change polygons "
                            "cannot be exported."
                        )
                    zip_data = make_zip([bp, bm, ap, am, change, geo], comparison)
                    st.session_state["compare_result"] = {"summary": comparison, "zip": zip_data}
            st.success("Before/after comparison completed.")
        except Exception as exc:
            st.error(f"Comparison failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    if st.session_state.get("compare_result"):
        summary = st.session_state["compare_result"]["summary"]
        cols = st.columns(4)
        cols[0].metric("Before water pixels", f'{summary.get("before_flood_pixels", 0):,}')
        cols[1].metric("After water pixels", f'{summary.get("after_flood_pixels", 0):,}')
        cols[2].metric("Newly detected water pixels", f'{summary.get("newly_inundated_pixels", 0):,}')
        cols[3].metric("Receded water pixels", f'{summary.get("receded_water_pixels", 0):,}')
        st.caption(summary.get("interpretation", ""))
        if summary.get("geojson_note"):
            st.warning(summary["geojson_note"])
        st.download_button("Download comparison outputs", st.session_state["compare_result"]["zip"],
                           "geosentinel_comparison.zip", "application/zip")

elif page == "Infrastructure exposure":
    st.subheader("Potential infrastructure exposure")
    st.info("Intersect a predicted binary flood mask with a GeoJSON infrastructure layer. "
            "Intersections indicate potential exposure, not verified damage.")
    mask_file = st.file_uploader("Flood mask GeoTIFF", type=["tif", "tiff"], key="exposure_mask")
    assets_file = st.file_uploader("Infrastructure GeoJSON", type=["geojson", "json"], key="exposure_assets")
    if st.button("Assess exposure", type="primary", disabled=(mask_file is None or assets_file is None)):
        try:
            from geospatial.exposure import summarize_infrastructure_exposure
            with st.spinner("Intersecting infrastructure with flood polygons…"):
                with tempfile.TemporaryDirectory(prefix="geosentinel_exposure_") as folder:
                    mask_path = save_upload(mask_file, folder, "mask.tif")
                    assets_path = Path(folder) / "assets.geojson"
                    assets_path.write_bytes(assets_file.getvalue())
                    summary = summarize_infrastructure_exposure(mask_path, assets_path)
                    collection = {"type": "FeatureCollection", "features": [
                        {"type": "Feature", "properties": {k:v for k,v in item.items() if k != "geometry"},
                         "geometry": item["geometry"]} for item in summary["assets"]]}
                    public_summary = {k:v for k,v in summary.items() if k != "assets"}
                    buffer = io.BytesIO()
                    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr("infrastructure_exposure.geojson", json.dumps(collection, default=str))
                        archive.writestr("summary.json", json.dumps(public_summary, indent=2, default=str))
                    st.session_state["exposure_result"] = {"summary": public_summary, "zip": buffer.getvalue()}
            st.success("Exposure screening completed.")
        except Exception as exc:
            st.error(f"Exposure screening failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    if st.session_state.get("exposure_result"):
        summary = st.session_state["exposure_result"]["summary"]
        cols = st.columns(2)
        cols[0].metric("Potentially exposed assets", f'{summary.get("potentially_exposed_assets", 0):,}')
        cols[1].metric("Total assets", f'{summary.get("asset_count", 0):,}')
        st.caption(summary.get("note", ""))
        st.download_button("Download exposure report", st.session_state["exposure_result"]["zip"],
                           "geosentinel_exposure.zip", "application/zip")

else:
    st.subheader("About GeoSentinel AI")
    st.markdown("""
    **Implemented:** Sen1Floods11-trained U-Net water-extent segmentation, tiled inference,
    georeferenced probability and mask GeoTIFFs, GeoJSON polygon exports, CRS-aware area estimates,
    before/after water-mask screening, infrastructure exposure screening and downloadable reports.

    **Limitations:** Sen1Floods11 labels water extent and cannot always distinguish permanent water
    from newly inundated water. Before/after analysis is mask differencing, not a Siamese model.
    There is no trained building-damage classifier or verified road-accessibility model.

    **Responsible use:** Confirm acquisition dates, calibration, preprocessing and CRS alignment.
    This research prototype is not an official emergency-management product.
    """)
    with st.expander("Model information"):
        st.write("Checkpoint: artifacts/best_flood_unet.pth")
        st.write("Input channels: VV and VH; base channel width: 16.")
        st.write("Reported best validation IoU: 0.5236. This does not guarantee performance on arbitrary regions.")
