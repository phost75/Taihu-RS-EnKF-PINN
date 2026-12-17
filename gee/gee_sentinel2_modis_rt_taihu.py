# -*- coding: utf-8 -*-
"""
Google Earth Engine Python API Real-Time Retrieval Client for Lake Taihu
(Mirroring Planetary Computer STAC Sentinel-2 L2A & MODIS C6.1 Processing)

Requires: pip install earthengine-api && earthengine authenticate
"""
import ee


def build_s2_modis_collections(start_date="2024-07-21", end_date="2024-09-10"):
    ee.Initialize()
    roi = ee.Geometry.Rectangle([119.88, 30.90, 120.62, 31.56])

    def process_s2(img):
        scl = img.select("SCL")
        clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
        b4 = img.select("B4").multiply(0.0001).clamp(0.002, 0.45)
        b5 = img.select("B5").multiply(0.0001).clamp(0.002, 0.55)
        b8a = img.select("B8A").multiply(0.0001).clamp(0.002, 0.65)
        b11 = img.select("B11").multiply(0.0001).clamp(0.001, 0.30)
        w_s2 = (865.0 - 665.0) / (1610.0 - 665.0)
        fai = b8a.subtract(b4.add(b11.subtract(b4).multiply(w_s2))).rename("S2_FAI")
        ndci = b5.subtract(b4).divide(b5.add(b4).max(0.005)).rename("S2_NDCI")
        chla = (
            ndci.multiply(86.115)
            .add(ndci.pow(2).multiply(194.325))
            .add(14.039)
            .add(fai.subtract(0.020).max(0.0).multiply(650.0))
            .clamp(2.0, 260.0)
            .rename("S2_Chla")
        )
        return (
            img.addBands([fai, ndci, chla])
            .updateMask(clear)
            .select(["S2_FAI", "S2_NDCI", "S2_Chla"])
            .copyProperties(img, ["system:time_start"])
        )

    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 40))
        .map(process_s2)
    )
    mod_sr = (
        ee.ImageCollection("MODIS/061/MCD43A4")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    mod_lst = (
        ee.ImageCollection("MODIS/061/MOD11A1")
        .filterBounds(roi)
        .filterDate(start_date, end_date)
    )
    return s2, mod_sr, mod_lst


if __name__ == "__main__":
    s2, mod_sr, mod_lst = build_s2_modis_collections()
    print("GEE Sentinel-2 scenes:", s2.size().getInfo())
    print("GEE MODIS MCD43A4 scenes:", mod_sr.size().getInfo())
    print("GEE MODIS MOD11A1 scenes:", mod_lst.size().getInfo())
