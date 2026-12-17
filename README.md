# GeoSentinel AI

Satellite-based flood and water-extent screening using Sentinel-1 SAR imagery, a Sen1Floods11-trained PyTorch U-Net, and a self-contained Streamlit application.

## Architecture

The Streamlit application loads the trained checkpoint and runs inference directly in the same process. No FastAPI service, API URL, separate Render backend, or second deployment is required.

- Existing checkpoint: artifacts/best_flood_unet.pth (no retraining required).
- Tiled, overlap-blended U-Net inference with bounded-memory accumulators.
- VV/VH GeoTIFF validation.
- Georeferenced flood probability and binary-mask GeoTIFF outputs.
- GeoJSON water-extent polygons and CRS-aware area estimates.
- Before/after water-mask screening with nearest-neighbour reprojection of the after mask onto the before-scene grid.
- Categorical change map distinguishing persistent water, newly detected water and receded water.
- Projected area estimates (km²) for each change class.
- Optional acquisition dates, date interval and scene-coverage metadata in comparison results.
- Downloadable comparison PDF, metrics CSV, GeoJSON and GeoTIFF outputs in a ZIP archive.
- Rule-based flood-event intelligence brief with configurable area thresholds, screening priority, area share, water-extent trend and recommended validation actions.
- Event brief exports in TXT and JSON, also bundled with the comparison ZIP.
- Infrastructure impact screening with direct-overlap and configurable proximity flags.
- Interactive map styling direct overlap, nearby assets and unaffected features.
- Asset-category summaries for buildings, roads, railways, hospitals, schools and other tagged features.
- Road-network length overlapping predicted water, measured in a local metric CRS.
- Optional population exposure estimate from a user-provided population GeoTIFF (people per pixel or people per km²).
- Downloadable infrastructure GeoJSON, category CSV and summary ZIP reports.

## Run locally (Windows)

Python 3.10 or 3.11 is recommended.

1. Clone or download this repository.
2. Run setup_windows.bat.
3. Run run_dashboard.bat.
4. Open the Streamlit URL printed in the terminal (normally http://localhost:8501).

Manual setup:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Community Cloud

1. Select Snehal1808/GeoSentinel-AI in Streamlit Community Cloud.
2. Set Main file path to app.py.
3. Deploy from main.
4. Ensure artifacts/best_flood_unet.pth is present.
5. No GEOSENTINEL_API_URL secret or Render API service is needed.

Inference uses CPU when CUDA is unavailable. Free hosting has limited memory and CPU; start with a small Sentinel-1 AOI. Defaults are 100 MB per upload and 25 million pixels per scene. Adjust MAX_UPLOAD_MB and MAX_PIXELS only when hosting resources permit.

## Input requirements

- GeoTIFF with at least two bands in training order: VV band 1, VH band 2.
- Compatible Sentinel-1 calibration, terrain correction and scaling convention.
- Valid CRS for geospatial exports and area estimation.
- Before/after scenes must have overlapping geographic coverage and valid CRS metadata. The after prediction mask is reprojected to the before-scene grid for pixel-level comparison; this does not replace careful acquisition co-registration.
- Use the same Sentinel-1 relative orbit, polarization, calibration, preprocessing and geographic footprint where possible. Enter the actual acquisition dates in the comparison workspace.
- Newly detected water is a model-derived change signal, not independently verified flooding. Permanent/seasonal water, rainfall, tide, speckle, orbit geometry and preprocessing differences can affect results.
- Infrastructure assets must be a GeoJSON FeatureCollection.

A two-band file alone does not guarantee compatibility: preprocessing and radiometric scaling must match training.

## Infrastructure and population impact screening

The Infrastructure exposure workspace accepts a predicted binary flood-mask GeoTIFF and an infrastructure GeoJSON FeatureCollection. GeoJSON without an explicit CRS is interpreted as WGS84 longitude/latitude in line with RFC 7946. Asset properties such as `building`, `highway`, `railway`, `amenity`, `power` and `man_made` are used to group features.

The dashboard reports:
- Direct geometric overlap with predicted water.
- Assets within a user-selected distance of predicted water (proximity is not direct flooding).
- Category-level totals for all, directly exposed and nearby assets.
- Total road length and the length geometrically intersecting predicted water.
- Optional population represented by cells in a user-supplied population GeoTIFF.

For population analysis, upload a georeferenced population raster covering the same area as the flood mask and select the units documented by its publisher: `people_per_pixel` or `people_per_km2`. Do not guess the units. The raster is aligned to a projected local UTM grid before summation. The result is a rough raster-based estimate, not a verified count of affected residents.

Infrastructure data can be prepared in GIS software or exported as GeoJSON from OpenStreetMap-based tools such as Overpass Turbo. Clip the asset extract to the study area and include useful OSM tags where available. Check the data date, coordinate reference system and coverage before uploading.

## Limitations

Sen1Floods11 labels water extent and does not always distinguish permanent water from newly flooded land. Before/after screening is mask differencing, not a Siamese model. There is no trained building-damage classifier, flood-depth model, or verified road-network accessibility model. Infrastructure overlap and proximity are geometric screening indicators, not confirmed damage, service disruption or road closure. Population estimates inherit the source raster's date, resolution, definitions and uncertainty; they are not counts of confirmed affected people. Event screening tiers are configurable heuristics based only on newly detected water area; they are not official severity classes. Outputs require human review and are not official emergency-response products.

The former FastAPI service is no longer part of the active application or deployment path.
