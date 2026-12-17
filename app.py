"""GeoSentinel AI: Streamlit-only flood analysis; no remote API required."""
import io
import csv
import json
import os
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import rasterio
import streamlit as st
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds

from models.flood.inference import predict_geotiff, load_model
from geospatial.polygonize import mask_to_geojson
from geospatial.area import calculate_flood_area
from geospatial.change import compare_masks, calculate_change_areas
from geospatial.event_intelligence import build_event_intelligence, event_brief_text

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


def show_change_geojson_map(geojson_text):
    """Render change polygons interactively with a class-specific legend."""
    try:
        import folium
        from streamlit_folium import st_folium
        from shapely.geometry import shape
        geo = json.loads(geojson_text)
        if not geo.get("features"):
            st.info("No change polygons were generated for this scene pair.")
            return
        bounds = [shape(feature["geometry"]).bounds for feature in geo["features"]]
        west, south = min(b[0] for b in bounds), min(b[1] for b in bounds)
        east, north = max(b[2] for b in bounds), max(b[3] for b in bounds)
        colors = {
            "persistent_water": "#2463a6",
            "newly_inundated": "#e34a33",
            "receded_water": "#3182bd",
        }
        fmap = folium.Map(
            location=[(south + north) / 2, (west + east) / 2],
            zoom_start=11, tiles="CartoDB positron",
        )
        folium.GeoJson(
            geo, name="Water change classes",
            style_function=lambda feature: {
                "color": colors.get(feature["properties"].get("class_name"), "#777777"),
                "weight": 1,
                "fillColor": colors.get(feature["properties"].get("class_name"), "#777777"),
                "fillOpacity": 0.55,
            },
            tooltip=folium.GeoJsonTooltip(fields=["class_name"], aliases=["Change class"]),
        ).add_to(fmap)
        folium.LayerControl().add_to(fmap)
        fmap.fit_bounds([[south, west], [north, east]])
        st.subheader("Interactive geographical change map")
        st_folium(fmap, use_container_width=True, height=480, returned_objects=[])
    except Exception as exc:
        st.caption(f"Interactive change map unavailable: {exc}")

def show_asset_exposure_map(geojson_text):
    """Display uploaded infrastructure with direct-overlap and proximity styling."""
    try:
        import folium
        from streamlit_folium import st_folium
        from shapely.geometry import shape

        geo = json.loads(geojson_text)
        features = geo.get("features", [])
        if not features:
            st.info("No infrastructure geometries are available to map.")
            return
        bounds = [shape(feature["geometry"]).bounds for feature in features if feature.get("geometry")]
        if not bounds:
            st.info("No valid infrastructure geometries are available to map.")
            return
        west = min(item[0] for item in bounds)
        south = min(item[1] for item in bounds)
        east = max(item[2] for item in bounds)
        north = max(item[3] for item in bounds)
        fmap = folium.Map(
            location=[(south + north) / 2, (west + east) / 2],
            zoom_start=12, tiles="CartoDB positron",
        )

        def style_asset(feature):
            props = feature.get("properties", {})
            direct = props.get("directly_exposed") is True
            nearby = props.get("within_proximity") is True
            color = "#d73027" if direct else ("#fc8d59" if nearby else "#238b45")
            return {
                "color": color, "weight": 3 if direct else 2,
                "fillColor": color, "fillOpacity": 0.45,
            }

        folium.GeoJson(
            geo, name="Infrastructure exposure",
            style_function=style_asset,
            tooltip=folium.GeoJsonTooltip(
                fields=["asset_category", "directly_exposed", "within_proximity"],
                aliases=["Asset category", "Direct overlap", "Within proximity"],
                sticky=True,
            ),
        ).add_to(fmap)
        folium.LayerControl().add_to(fmap)
        fmap.fit_bounds([[south, west], [north, east]])
        st.subheader("Infrastructure exposure map")
        st.caption("Red = direct overlap · Orange = within proximity · Green = neither")
        st_folium(fmap, use_container_width=True, height=480, returned_objects=[])
    except Exception as exc:
        st.caption(f"Infrastructure map unavailable: {exc}")


def change_map_png(change_path):
    """Create a compact, legible categorical change map from the output GeoTIFF."""
    with rasterio.open(change_path) as src:
        scale = min(1.0, 1200 / max(src.width, src.height))
        data = src.read(
            1,
            out_shape=(max(1, int(src.height * scale)), max(1, int(src.width * scale))),
            resampling=Resampling.nearest,
        )
    shown = np.ma.masked_equal(data, 255)
    cmap = ListedColormap(["#d9d9d9", "#2463a6", "#e34a33", "#3182bd"])
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(shown, cmap=cmap, vmin=-0.5, vmax=3.5, interpolation="nearest")
    ax.set_title("Sentinel-1 water-extent change classes")
    ax.axis("off")
    legend = [
        Patch(facecolor="#d9d9d9", label="Unchanged / no detected water"),
        Patch(facecolor="#2463a6", label="Persistent water"),
        Patch(facecolor="#e34a33", label="Newly detected water"),
        Patch(facecolor="#3182bd", label="Receded water"),
    ]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, -0.04),
              ncol=2, frameon=True)
    fig.tight_layout()
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output.getvalue()

def comparison_report_pdf(summary, before_date, after_date, map_png):
    """Build a concise PDF report using the existing Matplotlib dependency."""
    output = io.BytesIO()
    with PdfPages(output) as pdf:
        fig = plt.figure(figsize=(11.7, 8.3))
        fig.suptitle("GeoSentinel AI — Before/After Flood Screening", fontsize=19, y=0.97)
        ax_map = fig.add_axes([0.05, 0.28, 0.55, 0.62])
        ax_map.imshow(plt.imread(io.BytesIO(map_png)))
        ax_map.axis("off")
        ax_text = fig.add_axes([0.64, 0.30, 0.32, 0.58])
        ax_text.axis("off")
        date_text = (
            f"Before acquisition: {before_date or 'Not provided'}\n"
            f"After acquisition: {after_date or 'Not provided'}"
        )
        area_lines = []
        for key, label in [
            ("newly_inundated_km2", "Newly detected water"),
            ("receded_water_km2", "Receded water"),
            ("persistent_water_km2", "Persistent water"),
        ]:
            value = summary.get(key)
            area_lines.append(f"{label}: {value:.4f} km²" if value is not None else f"{label}: unavailable")
        event = summary.get("event_intelligence", {})
        event_lines = [
            f"Screening tier: {event.get('screening_tier', 'Unrated')}",
            f"Newly detected area: {event.get('newly_inundated_area_km2') if event.get('newly_inundated_area_km2') is not None else 'Unavailable'} km²",
            f"Water extent trend: {event.get('water_extent_trend', 'Unavailable')}",
        ]
        metrics = (
            f"{date_text}\n\n"
            + "\n".join(event_lines)
            + "\n\n"
            + f"Before water pixels: {summary.get('before_flood_pixels', 0):,}\n"
            + f"After water pixels: {summary.get('after_flood_pixels', 0):,}\n"
            + f"Newly detected pixels: {summary.get('newly_inundated_pixels', 0):,}\n"
            + f"Receded pixels: {summary.get('receded_water_pixels', 0):,}\n"
            + f"Valid comparison pixels: {summary.get('valid_pixels', 0):,}\n\n"
            + "\n".join(area_lines)
        )
        ax_text.text(0, 1, metrics, va="top", fontsize=11, linespacing=1.55)
        fig.text(0.05, 0.20, "Interpretation", fontsize=12, weight="bold")
        fig.text(0.05, 0.15, summary.get("interpretation", ""), fontsize=9, wrap=True)
        fig.text(
            0.05, 0.06,
            "Caution: model-derived water-mask differences are not independently verified flood extent. "
            "Confirm acquisition dates, orbit, calibration, preprocessing, co-registration and seasonal/permanent water.",
            fontsize=8, wrap=True,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)
    output.seek(0)
    return output.getvalue()

def comparison_csv(summary, before_date, after_date):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["metric", "value", "unit"])
    writer.writerow(["before_acquisition_date", before_date or "not provided", "date"])
    writer.writerow(["after_acquisition_date", after_date or "not provided", "date"])
    for key, value in summary.items():
        if isinstance(value, (str, int, float)) or value is None:
            writer.writerow([key, value, ""])
    return output.getvalue()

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
    st.info(
        "The same U-Net is run independently on both co-registered scenes. "
        "The after mask is aligned to the before-scene grid using nearest-neighbour resampling. "
        "This is mask differencing, not a Siamese change-detection model."
    )
    before = st.file_uploader("Before-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="before")
    after = st.file_uploader("After-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="after")
    date_cols = st.columns(2)
    before_date = date_cols[0].date_input("Before acquisition date (optional)", value=None, key="before_date")
    after_date = date_cols[1].date_input("After acquisition date (optional)", value=None, key="after_date")
    with st.expander("Event screening thresholds (km²)", expanded=False):
        st.caption("These are configurable screening thresholds, not official flood-severity standards.")
        threshold_cols = st.columns(3)
        localized_area_threshold = threshold_cols[0].number_input(
            "Localized threshold", min_value=0.0, value=0.1, step=0.1, key="event_localized_threshold"
        )
        elevated_area_threshold = threshold_cols[1].number_input(
            "Elevated threshold", min_value=0.0, value=1.0, step=0.5, key="event_elevated_threshold"
        )
        extensive_area_threshold = threshold_cols[2].number_input(
            "Extensive threshold", min_value=0.0, value=5.0, step=1.0, key="event_extensive_threshold"
        )
    threshold = st.slider("Flood threshold for both scenes", 0.05, 0.95, 0.50, 0.05, key="compare_threshold")
    if st.button("Compare scenes", type="primary", disabled=(before is None or after is None or not model_ready)):
        try:
            if before_date and after_date and after_date <= before_date:
                raise ValueError("The after acquisition date must be later than the before acquisition date.")
            with st.spinner("Validating, segmenting and aligning both scenes…"):
                with tempfile.TemporaryDirectory(prefix="geosentinel_compare_") as folder:
                    bpath = save_upload(before, folder, "before.tif")
                    apath = save_upload(after, folder, "after.tif")
                    bi = inspect_raster(bpath)
                    ai = inspect_raster(apath)
                    before_geo, after_geo, overlap_bounds = validate_scene_overlap(bpath, apath)
                    if bi[3] == "Missing CRS" or ai[3] == "Missing CRS":
                        raise ValueError("Both scenes must have a valid CRS for geographic comparison.")
                    bs, bp, bm, _ = predict_scene(bpath, folder, threshold, "before_")
                    ass, ap, am, _ = predict_scene(apath, folder, threshold, "after_")
                    change = Path(folder) / "change_classes.tif"
                    geo = Path(folder) / "change.geojson"
                    comparison = compare_masks(bm, am, change, geo)
                    comparison.update(calculate_change_areas(change))
                    comparison["threshold"] = threshold
                    comparison["before_filename"] = before.name
                    comparison["after_filename"] = after.name
                    comparison["before_acquisition_date"] = before_date.isoformat() if before_date else None
                    comparison["after_acquisition_date"] = after_date.isoformat() if after_date else None
                    comparison["before_scene_crs"] = before_geo["crs"]
                    comparison["after_scene_crs"] = after_geo["crs"]
                    comparison["before_scene_bounds_lonlat"] = before_geo["bounds"]
                    comparison["after_scene_bounds_lonlat"] = after_geo["bounds"]
                    comparison["overlap_bounds_lonlat"] = overlap_bounds
                    comparison["before_dimensions"] = [before_geo["width"], before_geo["height"]]
                    comparison["after_dimensions"] = [after_geo["width"], after_geo["height"]]
                    comparison["date_interval_days"] = (
                        (after_date - before_date).days if before_date and after_date else None
                    )
                    comparison["interpretation"] = (
                        "Model-derived pixel-level water-mask change on the before-scene grid. "
                        "Newly detected water is not automatically confirmed flooding; check acquisition "
                        "dates, relative orbit, radiometric calibration, preprocessing, co-registration "
                        "and permanent/seasonal water."
                    )
                    event_intelligence = build_event_intelligence(
                        comparison,
                        localized_area_km2=localized_area_threshold,
                        elevated_area_km2=elevated_area_threshold,
                        extensive_area_km2=extensive_area_threshold,
                    )
                    comparison["event_intelligence"] = event_intelligence
                    event_json_path = Path(folder) / "flood_event_intelligence.json"
                    event_text_path = Path(folder) / "flood_event_brief.txt"
                    event_json_path.write_text(
                        json.dumps(event_intelligence, indent=2, default=str), encoding="utf-8"
                    )
                    event_text_path.write_text(event_brief_text(event_intelligence), encoding="utf-8")
                    map_png = change_map_png(change)
                    pdf_data = comparison_report_pdf(comparison, before_date, after_date, map_png)
                    csv_data = comparison_csv(comparison, before_date, after_date)
                    pdf_path = Path(folder) / "geosentinel_comparison_report.pdf"
                    csv_path = Path(folder) / "comparison_metrics.csv"
                    map_path = Path(folder) / "change_detection_map.png"
                    pdf_path.write_bytes(pdf_data)
                    csv_path.write_text(csv_data, encoding="utf-8")
                    map_path.write_bytes(map_png)
                    zip_data = make_zip([bp, bm, ap, am, change, geo, pdf_path, csv_path, map_path, event_json_path, event_text_path], comparison)
                    st.session_state["compare_result"] = {
                        "summary": comparison, "zip": zip_data,
                        "pdf": pdf_data, "map": map_png, "csv": csv_data, 
                        "geojson": geo.read_text(encoding="utf-8") if geo.is_file() else "",
                        "event_json": event_json_path.read_text(encoding="utf-8"),
                        "event_text": event_text_path.read_text(encoding="utf-8"),
                    }
            st.success("Before/after comparison completed.")
        except Exception as exc:
            st.error(f"Comparison failed: {type(exc).__name__}: {exc}")
            st.exception(exc)
    if st.session_state.get("compare_result"):
        result = st.session_state["compare_result"]
        summary = result["summary"]
        st.subheader("Change-detection map")
        st.image(result["map"], use_container_width=True)
        if result.get("geojson"):
            show_change_geojson_map(result["geojson"])
        st.caption("Red = newly detected water · Blue = receded water · Dark blue = persistent water. "
                   "Grey = unchanged / no detected water; nodata is transparent.")
        st.subheader("Pixel-level results")
        cols = st.columns(4)
        cols[0].metric("Before water pixels", f'{summary.get("before_flood_pixels", 0):,}')
        cols[1].metric("After water pixels", f'{summary.get("after_flood_pixels", 0):,}')
        cols[2].metric("Newly detected water", f'{summary.get("newly_inundated_pixels", 0):,}')
        cols[3].metric("Receded water", f'{summary.get("receded_water_pixels", 0):,}')
        st.subheader("Estimated area by change class")
        if summary.get("area_available"):
            area_cols = st.columns(3)
            area_cols[0].metric("Newly detected water", f'{summary["newly_inundated_km2"]:.4f} km²')
            area_cols[1].metric("Receded water", f'{summary["receded_water_km2"]:.4f} km²')
            area_cols[2].metric("Persistent water", f'{summary["persistent_water_km2"]:.4f} km²')
            st.caption(f"Area calculated after nearest-neighbour reprojection to {summary['area_crs']}.")
        else:
            st.warning(summary.get("area_note", "Area calculation unavailable."))
        if summary.get("date_interval_days") is not None:
            st.caption(
                f"Acquisition interval: {summary['date_interval_days']} days "
                f"({summary['before_acquisition_date']} → {summary['after_acquisition_date']})."
            )
        else:
            st.warning("Acquisition dates were not supplied. Add the actual satellite acquisition dates when interpreting this comparison.")
        st.caption(summary.get("interpretation", ""))
        event = summary.get("event_intelligence", {})
        st.subheader("Flood event intelligence")
        st.info(f"**{event.get('screening_tier', 'Unrated')}** — {event.get('tier_description', '')}")
        event_cols = st.columns(3)
        new_area = event.get("newly_inundated_area_km2")
        area_share = event.get("newly_inundated_share_of_valid_area_percent")
        event_cols[0].metric("Newly detected area", f"{new_area:.4f} km²" if new_area is not None else "Unavailable")
        event_cols[1].metric("Share of valid scene", f"{area_share:.2f}%" if area_share is not None else "Unavailable")
        event_cols[2].metric("Water extent trend", event.get("water_extent_trend", "Unavailable"))
        st.caption(
            f"{event.get('acquisition_interval', 'Acquisition interval unavailable')}. "
            "Screening tier is based only on newly detected area and is not an official severity classification."
        )
        with st.expander("Recommended validation actions"):
            for action in event.get("verification_actions", []):
                st.markdown(f"- {action}")
        event_download_cols = st.columns(2)
        event_download_cols[0].download_button(
            "Download event brief (TXT)", result["event_text"],
            "geosentinel_flood_event_brief.txt", "text/plain", use_container_width=True,
        )
        event_download_cols[1].download_button(
            "Download event intelligence (JSON)", result["event_json"],
            "geosentinel_flood_event_intelligence.json", "application/json", use_container_width=True,
        )
        with st.expander("Scene metadata and quality checks"):
            st.json({
                "before_file": summary.get("before_filename"),
                "after_file": summary.get("after_filename"),
                "before_crs": summary.get("before_scene_crs"),
                "after_crs": summary.get("after_scene_crs"),
                "before_dimensions": summary.get("before_dimensions"),
                "after_dimensions": summary.get("after_dimensions"),
                "before_bounds_lonlat": summary.get("before_scene_bounds_lonlat"),
                "after_bounds_lonlat": summary.get("after_scene_bounds_lonlat"),
                "overlap_bounds_lonlat": summary.get("overlap_bounds_lonlat"),
                "comparison_grid": summary.get("comparison_grid"),
                "valid_pixels": summary.get("valid_pixels"),
                "threshold": summary.get("threshold"),
            })
        download_cols = st.columns(3)
        download_cols[0].download_button(
            "Download PDF report", result["pdf"], "geosentinel_comparison_report.pdf",
            "application/pdf", use_container_width=True,
        )
        download_cols[1].download_button(
            "Download metrics CSV", result["csv"], "geosentinel_comparison_metrics.csv",
            "text/csv", use_container_width=True,
        )
        download_cols[2].download_button(
            "Download all outputs (ZIP)", result["zip"], "geosentinel_comparison_outputs.zip",
            "application/zip", type="primary", use_container_width=True,
        )

elif page == "Infrastructure exposure":
    st.subheader("Infrastructure-aware flood impact screening")
    st.info(
        "Upload a predicted binary flood-mask GeoTIFF and an infrastructure GeoJSON. "
        "The analysis reports direct overlap separately from proximity; it does not confirm damage or road closure."
    )
    st.markdown(
        "Accepted asset layers can include **buildings, roads, railways, hospitals, schools, power assets "
        "and other OSM-style GeoJSON features**. Useful category properties include "
        "`building`, `highway`, `railway`, `amenity`, `power` and `man_made`."
    )
    mask_file = st.file_uploader("Predicted flood-mask GeoTIFF", type=["tif", "tiff"], key="exposure_mask")
    assets_file = st.file_uploader("Infrastructure assets (GeoJSON)", type=["geojson", "json"], key="exposure_assets")
    population_file = st.file_uploader(
        "Optional population raster (GeoTIFF)", type=["tif", "tiff"], key="exposure_population"
    )
    population_mode = st.selectbox(
        "Population raster values",
        options=["people_per_pixel", "people_per_km2"],
        format_func=lambda value: (
            "People per pixel" if value == "people_per_pixel" else "People per km²"
        ),
        disabled=(population_file is None),
        help="Choose the units documented by the population dataset. Do not guess this setting.",
    )
    proximity_m = st.slider(
        "Near-water screening distance (metres)", min_value=0, max_value=1000,
        value=100, step=25, key="exposure_proximity_m",
        help="Assets within this distance are flagged as nearby, not directly flooded."
    )
    if st.button(
        "Assess infrastructure impact", type="primary",
        disabled=(mask_file is None or assets_file is None),
    ):
        try:
            from geospatial.exposure import summarize_infrastructure_exposure
            with st.spinner("Reprojecting assets and measuring flood overlap and proximity…"):
                with tempfile.TemporaryDirectory(prefix="geosentinel_exposure_") as folder:
                    mask_path = save_upload(mask_file, folder, "mask.tif")
                    assets_path = Path(folder) / "assets.geojson"
                    assets_path.write_bytes(assets_file.getvalue())
                    summary = summarize_infrastructure_exposure(
                        mask_path, assets_path, proximity_m=float(proximity_m)
                    )
                    if population_file is not None:
                        population_path = save_upload(
                            population_file, folder, "population.tif"
                        )
                        from geospatial.exposure import summarize_population_exposure
                        summary["population_exposure"] = summarize_population_exposure(
                            mask_path, population_path, value_mode=population_mode
                        )
                    collection = {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {k: v for k, v in item.items() if k != "geometry"},
                                "geometry": item["geometry"],
                            }
                            for item in summary["assets"]
                        ],
                    }
                    public_summary = {k: v for k, v in summary.items() if k != "assets"}
                    csv_buffer = io.StringIO()
                    writer = csv.writer(csv_buffer)
                    writer.writerow(["asset_category", "total", "directly_exposed", "within_proximity"])
                    for category, values in summary["category_summary"].items():
                        writer.writerow([
                            category, values["total"], values["directly_exposed"],
                            values["within_proximity"],
                        ])
                    output = io.BytesIO()
                    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                        archive.writestr(
                            "infrastructure_exposure.geojson",
                            json.dumps(collection, indent=2, default=str),
                        )
                        archive.writestr(
                            "infrastructure_exposure_by_category.csv", csv_buffer.getvalue()
                        )
                        archive.writestr(
                            "summary.json", json.dumps(public_summary, indent=2, default=str)
                        )
                    st.session_state["exposure_result"] = {
                        "summary": public_summary,
                        "zip": output.getvalue(),
                        "geojson": json.dumps(collection, indent=2, default=str),
                        "csv": csv_buffer.getvalue(),
                    }
            st.success("Infrastructure exposure screening completed.")
        except Exception as exc:
            st.error(f"Infrastructure screening failed: {type(exc).__name__}: {exc}")
            st.exception(exc)

    if st.session_state.get("exposure_result"):
        result = st.session_state["exposure_result"]
        summary = result["summary"]
        st.subheader("Impact screening summary")
        cols = st.columns(4)
        cols[0].metric("Directly exposed assets", f'{summary.get("directly_exposed_assets", 0):,}')
        cols[1].metric("Assets within proximity", f'{summary.get("assets_within_proximity", 0):,}')
        cols[2].metric("Total assets", f'{summary.get("asset_count", 0):,}')
        road_pct = summary.get("road_length_intersecting_water_percent")
        cols[3].metric("Road length overlapping water", f"{road_pct:.2f}%" if road_pct is not None else "Unavailable")
        st.caption(
            f"Proximity threshold: {summary.get('proximity_distance_m', 0):.0f} m · "
            f"Metric calculation CRS: {summary.get('metric_crs', 'Unavailable')}"
        )
        show_asset_exposure_map(result["geojson"])
        st.subheader("Potential exposure by asset category")
        category_rows = [
            {"Asset category": category, "Total": values["total"],
             "Direct overlap": values["directly_exposed"],
             "Within proximity": values["within_proximity"]}
            for category, values in summary.get("category_summary", {}).items()
        ]
        if category_rows:
            st.dataframe(category_rows, use_container_width=True, hide_index=True)
        else:
            st.info("No categorized infrastructure features were found.")
        road_cols = st.columns(2)
        road_cols[0].metric(
            "Road network length",
            f'{summary.get("road_network_length_km", 0.0):.3f} km'
        )
        road_cols[1].metric(
            "Road length intersecting predicted water",
            f'{summary.get("road_length_intersecting_water_km", 0.0):.3f} km'
        )
        population = summary.get("population_exposure")
        if population:
            st.subheader("Population exposure estimate")
            st.metric(
                "Population represented in predicted-water cells",
                f"{population['population_exposure_estimate']:,.0f}"
            )
            st.caption(
                f"Raster mode: {population['population_value_mode']} · "
                f"Valid raster cells: {population['valid_population_cells_in_flood_mask']:,} · "
                f"Analysis CRS: {population['analysis_crs']}"
            )
            st.warning(population["note"])
        st.caption(summary.get("input_crs_note", ""))
        st.warning(summary.get("note", ""))
        with st.expander("Detailed asset GeoJSON preview"):
            st.code(result["geojson"][:12000], language="json")
        download_cols = st.columns(3)
        download_cols[0].download_button(
            "Download all exposure outputs", result["zip"],
            "geosentinel_infrastructure_impact.zip", "application/zip",
            type="primary", use_container_width=True,
        )
        download_cols[1].download_button(
            "Download exposed asset GeoJSON", result["geojson"],
            "infrastructure_exposure.geojson", "application/geo+json",
            use_container_width=True,
        )
        download_cols[2].download_button(
            "Download category CSV", result["csv"],
            "infrastructure_exposure_by_category.csv", "text/csv",
            use_container_width=True,
        )

else:
    st.subheader("About GeoSentinel AI")
    st.markdown("""
    **Implemented:** Sen1Floods11-trained U-Net water-extent segmentation, tiled inference,
    georeferenced probability and mask GeoTIFFs, GeoJSON polygon exports, CRS-aware area estimates,
    before/after water-mask screening, rule-based flood-event intelligence, infrastructure category
    and proximity screening, road-overlap metrics, optional raster-based population exposure and
    downloadable GeoJSON/CSV/ZIP reports.

    **Limitations:** Sen1Floods11 labels water extent and cannot always distinguish permanent water
    from newly inundated water. Before/after analysis is mask differencing, not a Siamese model.
    Event tiers are configurable heuristics, not official severity classes. Infrastructure overlap
    does not confirm damage or road closure. Population estimates are approximate and depend on the
    uploaded population raster. There is no trained building-damage or flood-depth model.

    **Responsible use:** Confirm acquisition dates, calibration, preprocessing and CRS alignment.
    This research prototype is not an official emergency-management product.
    """)
    with st.expander("Model information"):
        st.write("Checkpoint: artifacts/best_flood_unet.pth")
        st.write("Input channels: VV and VH; base channel width: 16.")
        st.write("Reported best validation IoU: 0.5236. This does not guarantee performance on arbitrary regions.")
