import os, tempfile
import streamlit as st
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from models.flood.inference import predict_geotiff
from geospatial.polygonize import mask_to_geojson
from utils.config import MODEL_PATH, FLOOD_THRESHOLD

st.set_page_config(page_title="GeoSentinel AI", page_icon="🛰️", layout="wide")
st.title("🛰️ GeoSentinel AI")
st.caption("V1 · Satellite-based flood segmentation research prototype")

with st.sidebar:
    st.header("Analysis settings")
    threshold = st.slider("Flood probability threshold", 0.05, 0.95, FLOOD_THRESHOLD, 0.05)
    model_path = st.text_input("Checkpoint path", MODEL_PATH)

st.info("Upload a georeferenced multi-band GeoTIFF that uses the same sensor-band convention and preprocessing as the training notebook.")
uploaded = st.file_uploader("Satellite GeoTIFF", type=["tif", "tiff"])
if uploaded:
    if st.button("Run flood analysis", type="primary"):
        if not os.path.exists(model_path):
            st.error(f"Model checkpoint not found: {model_path}. Train the model in Colab and place the checkpoint there.")
        else:
            with tempfile.TemporaryDirectory() as tmp:
                src = os.path.join(tmp, uploaded.name)
                prob = os.path.join(tmp, "probability.tif")
                mask = os.path.join(tmp, "flood_mask.tif")
                geojson = os.path.join(tmp, "flood_polygons.geojson")
                with open(src, "wb") as f:
                    f.write(uploaded.getbuffer())
                try:
                    with st.spinner("Running tiled inference..."):
                        result = predict_geotiff(src, model_path, prob, mask, threshold=threshold)
                        n = mask_to_geojson(mask, geojson)
                    with rasterio.open(src) as ds:
                        image = ds.read(1).astype("float32")
                    with rasterio.open(mask) as ds:
                        pred = ds.read(1)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.subheader("Input · first band")
                        fig, ax = plt.subplots()
                        ax.imshow(image, cmap="gray")
                        ax.axis("off")
                        st.pyplot(fig)
                        plt.close(fig)
                    with c2:
                        st.subheader("Predicted flood mask")
                        fig, ax = plt.subplots()
                        ax.imshow(pred, cmap="Blues", vmin=0, vmax=1)
                        ax.axis("off")
                        st.pyplot(fig)
                        plt.close(fig)
                    flood_pixels = int(pred.sum())
                    st.metric("Predicted flood pixels", f"{flood_pixels:,}")
                    st.caption(f"Polygon features: {n}. Pixel count is not an area estimate unless pixel dimensions and CRS are correctly interpreted.")
                    for path, label, mime in [(prob, "Download probability GeoTIFF", "image/tiff"),
                                              (mask, "Download flood mask GeoTIFF", "image/tiff"),
                                              (geojson, "Download flood polygons GeoJSON", "application/geo+json")]:
                        with open(path, "rb") as f:
                            st.download_button(label, f.read(), file_name=os.path.basename(path), mime=mime)
                    st.success(f"Completed on {result['device']}. Review the predictions before using them.")
                except Exception as e:
                    st.exception(e)
