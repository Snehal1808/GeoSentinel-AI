# GeoSentinel AI

Satellite-based disaster intelligence. This starter repository implements **V1: flood segmentation** with a PyTorch U-Net baseline, geospatial raster handling, prediction export, and a Streamlit interface. The repository also reserves clean module boundaries for later building-damage and change-detection work.

## Current scope

- Sen1Floods11-compatible semantic segmentation training notebook for Google Colab.
- U-Net baseline for binary flood / non-flood segmentation.
- GeoTIFF prediction with CRS and affine transform preservation.
- Optional conversion of flood masks to GeoJSON polygons.
- Streamlit interface for GeoTIFF inference and visualization.
- FastAPI inference endpoint.
- Evaluation: IoU, Dice, precision, recall, F1.

**Important:** This is a V1 flood-mapping implementation, not a validated emergency-response system. Predictions need human review. The xBD building-damage and Siamese change-detection modules are intentionally not implemented as trained models in this first release.

## Quick start

### 1. Environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

For GPU training, install the CUDA-compatible PyTorch build from https://pytorch.org/get-started/locally/.

### 2. Train in Google Colab

1. Open `notebooks/GeoSentinel_Flood_Training.ipynb` in Google Colab.
2. Set Runtime → Change runtime type → T4 GPU (or another available GPU).
3. Follow the notebook's dataset setup cell. It supports:
   - uploading a prepared Sen1Floods11 directory/ZIP to Google Drive, or
   - pointing `DATA_ROOT` at an already extracted dataset.
4. Inspect the dataset layout and set the image/mask subdirectories and filename matching rules if your downloaded release differs.
5. Run the notebook top-to-bottom.
6. Download `best_flood_unet.pth` and place it in `artifacts/`.

Dataset source: https://github.com/cloudtostreet/Sen1Floods11

Sen1Floods11 distributions and mirrors may have different folder layouts. The notebook deliberately asks you to inspect the extracted files rather than silently assuming one fixed archive layout. Use the dataset's official documentation and terms.

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

Upload a georeferenced GeoTIFF. The model expects the same input channel convention used during training. For the included baseline notebook, configure the channel count to match the selected Sentinel-1 bands (the default notebook configuration is 2 channels; change it if your data differs).

### 4. Run the API

```bash
uvicorn backend.main:app --reload
```

Open `http://127.0.0.1:8000/docs`.

## Dataset organization

The notebook supports paired image and mask directories. A typical normalized layout is:

```text
data/
  train/
    images/
      scene_001.tif
    masks/
      scene_001.tif
  val/
    images/
    masks/
  test/
    images/
    masks/
```

- Images: multi-band GeoTIFFs or NumPy arrays, with one file per scene/tile.
- Masks: single-band raster with flood pixels encoded as `1` and background/non-flood as `0`.
- No-data / unlabeled pixels should be encoded as `255` and ignored in loss/metrics.

If the original release uses another layout or label encoding, adapt the notebook's `PAIRING` and `MASK_MAPPING` cells. Do not assume every non-zero value is flood without inspecting labels.

## Model input contract

- Raster input: `C × H × W`, float32.
- Default normalization: per-channel robust percentile scaling (2nd–98th percentile) for each tile. For reproducible deployment, use the same preprocessing as training.
- Output: flood probability in `[0, 1]`; threshold defaults to `0.5`.
- Model checkpoint stores channel count, normalization metadata, and model state.

## Geospatial outputs

The app/API can export:
- a GeoTIFF flood probability raster,
- a binary GeoTIFF mask,
- a GeoJSON polygon layer when `geopandas`/`shapely` are available.

The exported rasters inherit the input CRS and transform. Area calculations should use an appropriate projected CRS; do not interpret square degrees as square metres.

## Repository map

```text
GeoSentinel-AI/
├── app.py
├── requirements.txt
├── backend/
├── frontend/
├── geospatial/
├── models/flood/
├── notebooks/GeoSentinel_Flood_Training.ipynb
├── tests/
├── utils/
└── artifacts/
```

## Planned next versions

- V2: xBD building localization + damage classification.
- V3: paired-image change detection (Siamese U-Net).
- V4: multi-sensor fusion, confidence/uncertainty, temporal monitoring.
- V5: integrated disaster assessment reporting and deployment hardening.

## Limitations

- The included model is a research baseline, not a certified flood product.
- Sentinel-1 preprocessing is sensor- and product-dependent. Apply the same calibration, terrain correction, speckle handling, polarization selection, and scaling convention to training and inference data.
- A binary segmentation model may confuse permanent water, radar shadow, and flooded land unless the label scheme and training examples address these cases.
- Cloud masking is relevant to optical imagery, not a substitute for SAR preprocessing.
- Infrastructure intersections indicate potential exposure, not proof of road inaccessibility.
