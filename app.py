"""GeoSentinel AI Streamlit frontend; FastAPI performs inference."""
import io, json, os, zipfile
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from shapely.geometry import shape

st.set_page_config(page_title="GeoSentinel AI", page_icon="🛰️", layout="wide")
API_DEFAULT = os.getenv("GEOSENTINEL_API_URL", "http://127.0.0.1:8000").rstrip("/")
st.title("🛰️ GeoSentinel AI")
st.caption("Satellite flood intelligence · Sentinel-1 VV/VH · trained PyTorch U-Net")

with st.sidebar:
    st.header("API connection")
    api_url = st.text_input("FastAPI base URL", API_DEFAULT).rstrip("/")
    try:
        health = requests.get(f"{api_url}/health", timeout=6).json()
        if health.get("status") == "ok" and health.get("model_available"):
            st.success("API online · checkpoint loaded")
        else:
            st.warning("API online · model checkpoint unavailable")
    except requests.RequestException:
        st.error("Cannot reach FastAPI. Start uvicorn backend.main:app first.")
    st.caption("Cloud deployments: set GEOSENTINEL_API_URL to the public API URL.")

page = st.radio("Workspace", ["Flood analysis", "Before / after comparison",
                              "Infrastructure exposure", "About & limitations"], horizontal=True)


def api_error(response):
    try:
        data = response.json()
        return data.get("detail", data)
    except Exception:
        return response.text[:800]


def get_archive(result_id):
    response = requests.get(f"{api_url}/results/{result_id}/download", timeout=180)
    response.raise_for_status()
    return response.content


def render_archive(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        names = archive.namelist()
        summary = json.loads(archive.read("summary.json")) if "summary.json" in names else {}
        if summary:
            cols = st.columns(4)
            cols[0].metric("Flood pixels", f"{summary.get('flood_pixels', summary.get('after_flood_pixels', 0)):,}")
            area = summary.get("area_km2")
            cols[1].metric("Estimated area", f"{area:.3f} km²" if area is not None else "N/A")
            cols[2].metric("Polygon features", str(summary.get("polygon_features", "—")))
            cols[3].metric("Inference device", str(summary.get("device", "—")))
            if summary.get("area_method"): st.caption(summary["area_method"])
            if summary.get("interpretation"): st.info(summary["interpretation"])
            if summary.get("note"): st.info(summary["note"])

        if "flood_probability.tif" in names and "flood_mask.tif" in names:
            with rasterio.open(io.BytesIO(archive.read("flood_probability.tif"))) as ds:
                prob = ds.read(1)
            with rasterio.open(io.BytesIO(archive.read("flood_mask.tif"))) as ds:
                mask = ds.read(1)
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
            axes[0].imshow(prob, cmap="gray", vmin=0, vmax=1); axes[0].set_title("Flood probability")
            axes[1].imshow(mask == 1, cmap="Blues", vmin=0, vmax=1); axes[1].set_title("Flood mask")
            axes[2].imshow(prob, cmap="gray", vmin=0, vmax=1)
            axes[2].imshow(np.ma.masked_where(mask != 1, mask), cmap="autumn", alpha=.55)
            axes[2].set_title("Flood overlay")
            for ax in axes: ax.axis("off")
            st.pyplot(fig, use_container_width=True); plt.close(fig)

        geo_name = "flood_polygons.geojson" if "flood_polygons.geojson" in names else "change.geojson"
        if geo_name in names:
            geo = json.loads(archive.read(geo_name))
            if geo.get("features"):
                bounds = [shape(f["geometry"]).bounds for f in geo["features"]]
                west, south = min(b[0] for b in bounds), min(b[1] for b in bounds)
                east, north = max(b[2] for b in bounds), max(b[3] for b in bounds)
                fmap = folium.Map(location=[(south+north)/2, (west+east)/2],
                                  zoom_start=10, tiles="CartoDB positron")
                folium.GeoJson(geo, name="Predicted flood/change areas",
                    style_function=lambda _: {"color":"#1479d2","weight":1,
                                              "fillColor":"#2699ff","fillOpacity":0.35}).add_to(fmap)
                fmap.fit_bounds([[south, west], [north, east]])
                st.subheader("Geographical result")
                st_folium(fmap, use_container_width=True, height=440, returned_objects=[])
        if "infrastructure_exposure.geojson" in names:
            st.metric("Infrastructure features exported", len(json.loads(archive.read("infrastructure_exposure.geojson")).get("features", [])))
        st.download_button("Download complete analysis ZIP", content,
                           "geosentinel_analysis.zip", "application/zip", type="primary")
        if "summary.json" in names:
            with st.expander("Full analysis summary"):
                st.json(summary)


if page == "Flood analysis":
    st.subheader("Single-scene flood segmentation")
    st.write("Upload a georeferenced, two-band Sentinel-1 GeoTIFF (VV band 1, VH band 2). Keep sensor calibration and scaling compatible with training.")
    uploaded = st.file_uploader("Sentinel-1 GeoTIFF", type=["tif", "tiff"])
    threshold = st.slider("Flood probability threshold", 0.05, 0.95, 0.50, 0.05)
    if uploaded and st.button("Run flood analysis", type="primary", use_container_width=True):
        try:
            with st.spinner("Running U-Net inference and geospatial processing..."):
                response = requests.post(f"{api_url}/api/v1/analyze",
                    files={"file": (uploaded.name, uploaded.getvalue(), "image/tiff")},
                    params={"threshold": threshold}, timeout=600)
                if not response.ok:
                    st.error(f"API error {response.status_code}: {api_error(response)}")
                else:
                    st.session_state["flood_archive"] = get_archive(response.json()["result_id"])
                    st.success("Flood analysis complete. Review predictions before use.")
        except requests.RequestException as exc:
            st.error(f"Request failed: {exc}")
    if st.session_state.get("flood_archive"):
        render_archive(st.session_state["flood_archive"])

elif page == "Before / after comparison":
    st.subheader("Before / after water-extent screening")
    st.info("The existing U-Net is run independently on each co-registered scene. Resulting masks are compared; this is not a Siamese change-detection model.")
    before = st.file_uploader("Before-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="before")
    after = st.file_uploader("After-disaster Sentinel-1 GeoTIFF", type=["tif", "tiff"], key="after")
    if before and after and st.button("Compare scenes", type="primary"):
        try:
            with st.spinner("Running both scenes through the existing model..."):
                response = requests.post(f"{api_url}/api/v1/compare",
                    files={"before": (before.name, before.getvalue(), "image/tiff"),
                           "after": (after.name, after.getvalue(), "image/tiff")}, timeout=900)
                if not response.ok: st.error(f"API error {response.status_code}: {api_error(response)}")
                else:
                    st.session_state["compare_archive"] = get_archive(response.json()["result_id"])
                    st.success("Comparison completed.")
        except requests.RequestException as exc:
            st.error(f"Comparison failed: {exc}")
    if st.session_state.get("compare_archive"):
        render_archive(st.session_state["compare_archive"])

elif page == "Infrastructure exposure":
    st.subheader("Potential infrastructure exposure")
    st.info("Provide a binary flood mask and GeoJSON assets (roads, facilities, buildings). Intersections indicate potential exposure only.")
    mask = st.file_uploader("Flood mask GeoTIFF", type=["tif", "tiff"], key="mask")
    assets = st.file_uploader("Infrastructure GeoJSON", type=["geojson", "json"], key="assets")
    if mask and assets and st.button("Assess exposure", type="primary"):
        try:
            with st.spinner("Intersecting infrastructure with flood polygons..."):
                response = requests.post(f"{api_url}/api/v1/exposure",
                    files={"mask": (mask.name, mask.getvalue(), "image/tiff"),
                           "assets": (assets.name, assets.getvalue(), "application/geo+json")}, timeout=300)
                if not response.ok: st.error(f"API error {response.status_code}: {api_error(response)}")
                else:
                    payload = response.json()
                    st.metric("Potentially exposed assets", f"{payload.get('potentially_exposed_assets', 0)} / {payload.get('asset_count', 0)}")
                    st.session_state["exposure_archive"] = get_archive(payload["result_id"])
                    st.success("Exposure screening completed.")
        except requests.RequestException as exc:
            st.error(f"Exposure analysis failed: {exc}")
    if st.session_state.get("exposure_archive"):
        render_archive(st.session_state["exposure_archive"])

else:
    st.subheader("About GeoSentinel AI")
    st.markdown("""
    **Implemented:** trained U-Net flood/water segmentation, georeferenced GeoTIFF exports,
    GeoJSON flood polygons, CRS-aware area estimates, model-based before/after water screening,
    infrastructure exposure screening, downloadable results, and FastAPI integration.

    **Not yet a trained capability:** building localization/damage severity classification,
    Siamese neural change detection, and verified road accessibility.

    **Responsible use:** Sen1Floods11 labels water extent and cannot always distinguish permanent
    water from newly flooded land. Check dates, sensor processing, CRS alignment and predictions.
    This research prototype is not an official emergency-management product.
    """)
