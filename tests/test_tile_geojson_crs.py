"""Tests that exported tile footprints carry the CRS of the raster."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin

from geoai.utils import create_overview_image, export_tiles_to_geojson

TILES = [
    {"index": 0, "x": 0, "y": 0, "has_features": True},
    {"index": 1, "x": 32, "y": 32, "has_features": False},
]


def export_tiles(src, path):
    export_tiles_to_geojson(TILES, src, str(path), tile_size=32)


def export_overview(src, path):
    tiles = [{**tile, "bounds": src.bounds} for tile in TILES]
    image = path.with_suffix(".png")
    create_overview_image(src, tiles, str(image), 32, 32, geojson_path=str(path))


@pytest.fixture(params=[export_tiles, export_overview])
def footprints(request, tmp_path):
    """Export the tiles of a raster in the given CRS and read them back."""

    def run(crs):
        raster = tmp_path / "image.tif"
        with rasterio.open(
            raster,
            "w",
            driver="GTiff",
            width=64,
            height=64,
            count=3,
            dtype="uint8",
            crs=crs,
            transform=from_origin(500000, 4100000, 10, 10),
        ) as dst:
            dst.write(np.arange(3 * 64 * 64, dtype="uint8").reshape(3, 64, 64))
        output = tmp_path / "tiles.geojson"
        with rasterio.open(raster) as src:
            request.param(src, output)
            return gpd.read_file(output), src.crs, src.bounds

    return run


@pytest.mark.parametrize(
    "crs", ["EPSG:32610", "+proj=laea +lat_0=40 +lon_0=-120 +datum=WGS84 +units=m"]
)
def test_footprints_are_read_in_the_raster_crs(footprints, crs):
    gdf, src_crs, bounds = footprints(crs)

    assert len(gdf) == 2
    assert CRS.from_user_input(gdf.crs) == src_crs
    assert tuple(gdf.total_bounds) == tuple(bounds)


def test_raster_without_crs(footprints):
    gdf, src_crs, bounds = footprints(None)

    assert src_crs is None
    assert tuple(gdf.total_bounds) == tuple(bounds)
