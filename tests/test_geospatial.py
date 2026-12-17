import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from geospatial.change import compare_masks
from geospatial.exposure import summarize_infrastructure_exposure


def write_mask(path, array):
    profile = {"driver":"GTiff", "height":array.shape[0], "width":array.shape[1],
               "count":1, "dtype":"uint8", "crs":"EPSG:4326",
               "transform":from_origin(77,20,.001,.001), "nodata":255}
    with rasterio.open(path,"w",**profile) as dst:
        dst.write(array,1)


def test_mask_change_classes(tmp_path):
    before = np.zeros((8,8), np.uint8); after = before.copy()
    before[1:3,1:3] = 1; after[1:3,1:3] = 1; after[4:6,4:6] = 1
    before[7,7] = 255; after[7,7] = 255
    b,a = tmp_path/"before.tif",tmp_path/"after.tif"
    out,geo = tmp_path/"change.tif",tmp_path/"change.geojson"
    write_mask(b,before); write_mask(a,after)
    result = compare_masks(b,a,out,geo)
    with rasterio.open(out) as ds: mask = ds.read(1)
    assert result["persistent_water_pixels"] == 4
    assert result["newly_inundated_pixels"] == 4
    assert mask[7,7] == 255 and mask[4,4] == 2
    assert json.loads(geo.read_text())["type"] == "FeatureCollection"


def test_infrastructure_potential_exposure(tmp_path):
    mask = np.zeros((10,10), np.uint8); mask[2:5,2:5] = 1
    mask_path = tmp_path/"mask.tif"; write_mask(mask_path,mask)
    vector = tmp_path/"assets.geojson"
    vector.write_text(json.dumps({"type":"FeatureCollection","features":[{
      "type":"Feature","properties":{"name":"Bridge A","kind":"bridge"},
      "geometry":{"type":"Polygon","coordinates":[[[77.001,19.999],[77.006,19.999],
        [77.006,19.994],[77.001,19.994],[77.001,19.999]]]}}
    ]}))
    result = summarize_infrastructure_exposure(mask_path,vector)
    assert result["asset_count"] == 1
    assert result["potentially_exposed_assets"] == 1
