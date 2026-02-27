#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract area statistics from daily raster files using vector or raster masks."""

from __future__ import annotations

import datetime
import os
import re
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import pandas as pd
from osgeo import gdal, ogr, osr
from tqdm import tqdm

pd.set_option("display.float_format", lambda x: f"{x:.0f}")


def extract_time_from_string(search_string: str) -> str:
    """Extract YYYYMMDD string from file name."""
    pattern = r"\d{8}"
    match = re.search(pattern, search_string)
    if match:
        searched_dt = datetime.datetime.strptime(match.group(), "%Y%m%d")
        return searched_dt.strftime("%Y%m%d")
    raise ValueError("No time string found in the search string")


def _build_date_file_list(input_dir: str | Path, filetype: str) -> list[str]:
    start_date = datetime.date(2001, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    date_list = [
        start_date + datetime.timedelta(days=x)
        for x in range((end_date - start_date).days + 1)
    ]
    return [
        str(Path(input_dir).joinpath(f"{dt.strftime('%Y%m%d')}.{filetype}"))
        for dt in date_list
    ]


def create_mask_from_shp(template_tif: str, shp_path: str) -> np.ndarray:
    """Create mask array from polygon shapefile; True means excluded pixel."""
    tif_dataset = gdal.Open(template_tif, gdal.GA_ReadOnly)
    if tif_dataset is None:
        raise FileNotFoundError(f"Template raster not found: {template_tif}")

    tif_projection = tif_dataset.GetProjection()
    tif_geotransform = tif_dataset.GetGeoTransform()
    tif_cols = tif_dataset.RasterXSize
    tif_rows = tif_dataset.RasterYSize

    driver = gdal.GetDriverByName("MEM")
    mask_dataset = driver.Create("", tif_cols, tif_rows, 1, gdal.GDT_Byte)
    mask_dataset.SetProjection(tif_projection)
    mask_dataset.SetGeoTransform(tif_geotransform)

    mask_band = mask_dataset.GetRasterBand(1)
    mask_band.Fill(0)
    mask_band.SetNoDataValue(0)

    shp_dataset = ogr.Open(shp_path)
    if shp_dataset is None:
        raise FileNotFoundError(f"Shapefile not found: {shp_path}")

    shp_layer = shp_dataset.GetLayer()
    shp_spatial_ref = shp_layer.GetSpatialRef()

    coord_transform = osr.CoordinateTransformation(
        shp_spatial_ref,
        tif_dataset.GetSpatialRef(),
    )

    mem_driver = ogr.GetDriverByName("Memory")
    mem_shp_dataset = mem_driver.CreateDataSource("memData")
    mem_shp_layer = mem_shp_dataset.CreateLayer(
        "memLayer",
        srs=tif_dataset.GetSpatialRef(),
        geom_type=ogr.wkbPolygon,
    )

    for feature in shp_layer:
        geometry = feature.GetGeometryRef()
        geometry.Transform(coord_transform)

        mem_feature = ogr.Feature(mem_shp_layer.GetLayerDefn())
        mem_feature.SetGeometry(geometry.Clone())
        mem_shp_layer.CreateFeature(mem_feature)
        mem_feature = None

    gdal.RasterizeLayer(mask_dataset, [1], mem_shp_layer, burn_values=[255])
    mask_arr = mask_band.ReadAsArray()

    # cleanup
    tif_dataset = None
    shp_layer = None
    shp_dataset = None
    mem_shp_layer = None
    mem_shp_dataset = None
    mask_band = None
    mask_dataset = None

    return mask_arr == 0


def create_mask_from_raster(
    template_tif: str,
    mask_raster_path: str,
    valid_mode: Literal["nonzero", "not_nodata"] = "nonzero",
) -> np.ndarray:
    """Create mask array from raster; True means excluded pixel.

    - valid_mode='nonzero': include pixels where mask raster != 0
    - valid_mode='not_nodata': include pixels where mask raster != nodata
    """
    tpl_ds = gdal.Open(template_tif, gdal.GA_ReadOnly)
    mask_ds = gdal.Open(mask_raster_path, gdal.GA_ReadOnly)
    if tpl_ds is None:
        raise FileNotFoundError(f"Template raster not found: {template_tif}")
    if mask_ds is None:
        raise FileNotFoundError(f"Mask raster not found: {mask_raster_path}")

    # align mask raster to template raster grid
    mem_driver = gdal.GetDriverByName("MEM")
    aligned_mask_ds = mem_driver.Create(
        "",
        tpl_ds.RasterXSize,
        tpl_ds.RasterYSize,
        1,
        gdal.GDT_Float32,
    )
    aligned_mask_ds.SetGeoTransform(tpl_ds.GetGeoTransform())
    aligned_mask_ds.SetProjection(tpl_ds.GetProjection())

    gdal.ReprojectImage(
        mask_ds,
        aligned_mask_ds,
        mask_ds.GetProjection(),
        tpl_ds.GetProjection(),
        gdal.GRA_NearestNeighbour,
    )

    mask_band = aligned_mask_ds.GetRasterBand(1)
    mask_arr = mask_band.ReadAsArray()
    nodata = mask_ds.GetRasterBand(1).GetNoDataValue()

    if valid_mode == "not_nodata" and nodata is not None:
        return ~(mask_arr != nodata)
    return ~(mask_arr != 0)


def extract_meanvalues(
    input_dir: str,
    output_path: str,
    filetype: str,
    calc_func: Callable[[np.ma.MaskedArray], float] = np.ma.mean,
    template_type: Literal["shp", "raster"] = "shp",
    template_path: str | None = None,
    raster_valid_mode: Literal["nonzero", "not_nodata"] = "nonzero",
) -> pd.DataFrame:
    """Extract statistics over template area from time-series raster files."""
    files = _build_date_file_list(input_dir, filetype)
    existing_files = [f for f in files if Path(f).exists()]
    if not existing_files:
        raise FileNotFoundError(f"No .{filetype} files found in {input_dir}")

    sample_file = existing_files[0]
    if template_path is None:
        raise ValueError("template_path is required")

    if template_type == "shp":
        mask = create_mask_from_shp(sample_file, template_path)
    elif template_type == "raster":
        mask = create_mask_from_raster(sample_file, template_path, raster_valid_mode)
    else:
        raise ValueError("template_type must be 'shp' or 'raster'")

    date_li, value_li = [], []
    print("[ INFO ] Extract Start!")

    files_bar = tqdm(existing_files)
    for f in files_bar:
        files_bar.set_description(os.path.basename(f))
        date_str = extract_time_from_string(os.path.basename(f))
        date_li.append(date_str)

        f_dst = gdal.Open(f)
        f_mat = f_dst.GetRasterBand(1).ReadAsArray()
        value = calc_func(np.ma.array(f_mat, mask=mask))
        value_li.append(float(value))

    df = pd.DataFrame({"date": date_li, "value": value_li})
    out_file = Path(output_path).joinpath(f"{Path(input_dir).stem}.csv")
    df.to_csv(out_file, index=False)
    return df


if __name__ == "__main__":
    # 使用矢量模板
    extract_meanvalues(
        input_dir=r"E:\DATA\...\tif",
        output_path=r"E:\DATA\...\out",
        filetype="tif",
        template_type="shp",
        template_path=r"E:\DATA\...\Xiangjiang.shp",
    )

    # 使用栅格模板（栅格中 !=0 的像元参与统计）
    extract_meanvalues(
        input_dir=r"E:\DATA\...\tif",
        output_path=r"E:\DATA\...\out",
        filetype="tif",
        template_type="raster",
        template_path=r"E:\DATA\...\mask.tif",
        raster_valid_mode="nonzero",
    )
