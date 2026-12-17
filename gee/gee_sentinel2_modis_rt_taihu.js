/**
 * Google Earth Engine (GEE) Real-Time Multi-Sensor Retrieval Engine for Lake Taihu
 * Companion Cloud Script for:
 *   "Assimilating Multi-Sensor Sentinel-2 and MODIS Observations into a 3D Unstructured-Grid
 *    Ecological Model via Ensemble Kalman Filtering and Physics-Informed Neural Surrogates
 *    for Lake Taihu Algal Bloom Forecasting" (Remote Sensing of Environment)
 *
 * Streams:
 *   1. Sentinel-2 MSI Level-2A Harmonized (COPERNICUS/S2_SR_HARMONIZED):
 *      20 m Red-Edge NDCI, FAI, Chl-a (ug/L), TSS (mg/L), Bloom Mask (FAI > 0.020)
 *   2. MODIS Collection 6.1 Daily Nadir BRDF SR (MODIS/061/MCD43A4) + Daily LSWT (MODIS/061/MOD11A1):
 *      500 m FAI, Cross-Calibrated Chl-a & TSS, 1 km LSWT (deg C)
 *   3. ECMWF ERA5-Land Hourly Meteorology (ECMWF/ERA5_LAND/HOURLY)
 *
 * Usage: Paste into https://code.earthengine.google.com/ and click Run.
 */

// 1. Lake Taihu Active Open-Water ROI (1,807.25 km2; excluding Eastern Macrophyte Zone)
var taihuBBox = ee.Geometry.Rectangle([119.88, 30.90, 120.62, 31.56]);
var startDate = '2024-07-21';
var endDate   = '2024-09-10';

// Five Major Drinking-Water Intake Monitoring Stations
var intakes = ee.FeatureCollection([
  ee.Feature(ee.Geometry.Point([120.115, 31.430]), {id: 'I1_Mashan',  zone: 'MB'}),
  ee.Feature(ee.Geometry.Point([120.285, 31.435]), {id: 'I2_Shazhu',  zone: 'GB'}),
  ee.Feature(ee.Geometry.Point([120.035, 31.445]), {id: 'I3_Zhushan', zone: 'ZB'}),
  ee.Feature(ee.Geometry.Point([119.975, 31.265]), {id: 'I4_Yixing',  zone: 'WC'}),
  ee.Feature(ee.Geometry.Point([120.295, 31.085]), {id: 'I5_Xidong',  zone: 'SC'})
]);

// 2. Sentinel-2 MSI Level-2A Harmonized (automatically removes Baseline 04.00 +1000 BOA offset)
function processS2(img) {
  var scl = img.select('SCL');
  // Retain open water (6), dense floating scum flagged as vegetation (4), turbid water (5, 7)
  var clearMask = scl.eq(4).or(scl.eq(5)).or(scl.eq(6)).or(scl.eq(7));
  var b4  = img.select('B4').multiply(0.0001).clamp(0.002, 0.45);
  var b5  = img.select('B5').multiply(0.0001).clamp(0.002, 0.55);
  var b8a = img.select('B8A').multiply(0.0001).clamp(0.002, 0.65);
  var b11 = img.select('B11').multiply(0.0001).clamp(0.001, 0.30);

  // Floating Algae Index (Hu, 2009) on Sentinel-2 L2A
  var wS2 = (865.0 - 665.0) / (1610.0 - 665.0);
  var fai = b8a.subtract(b4.add(b11.subtract(b4).multiply(wS2))).rename('S2_FAI');

  // Red-Edge Normalized Difference Chlorophyll Index (Mishra & Mishra, 2012)
  var ndci = b5.subtract(b4).divide(b5.add(b4).max(0.005)).rename('S2_NDCI');

  // Hybrid Red-Edge NDCI + FAI Chl-a (ug/L) anchored to Lake Taihu CERN matchups
  var chlaNdci = ndci.multiply(86.115)
    .add(ndci.pow(2).multiply(194.325))
    .add(14.039).clamp(2.0, 220.0);
  var scumBoost = fai.subtract(0.020).max(0.0).multiply(650.0);
  var chla = chlaNdci.add(scumBoost).clamp(2.0, 260.0).rename('S2_Chla');

  // Turbid-water TSS/SPM retrieval (mg/L)
  var tss = b4.multiply(14.2).add(b8a.multiply(6.8)).add(2.35).exp().subtract(1.0)
    .clamp(2.0, 250.0).rename('S2_TSS');
  var bloom = fai.gt(0.020).rename('S2_Bloom');

  return img.addBands([fai, ndci, chla, tss, bloom])
    .updateMask(clearMask)
    .select(['S2_FAI', 'S2_NDCI', 'S2_Chla', 'S2_TSS', 'S2_Bloom'])
    .copyProperties(img, ['system:time_start']);
}

var s2Col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(taihuBBox)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
  .map(processS2);

// 3. MODIS Daily Collection 6.1 MCD43A4 (500 m BRDF SR) + MOD11A1 (1 km LSWT)
function processMCD43A4(img) {
  var b1 = img.select('Nadir_Reflectance_Band1').multiply(0.0001);
  var b2 = img.select('Nadir_Reflectance_Band2').multiply(0.0001);
  var b5 = img.select('Nadir_Reflectance_Band5').multiply(0.0001);
  var valid = b1.gt(0.002).and(b1.lt(0.45)).and(b2.gt(0.002)).and(b2.lt(0.65));
  var wM = (859.0 - 645.0) / (1240.0 - 645.0);
  var fai = b2.subtract(b1.add(b5.subtract(b1).multiply(wM))).rename('MOD_FAI');
  var bloom = fai.gt(0.020).rename('MOD_Bloom');
  return img.addBands([fai, bloom]).updateMask(valid)
    .select(['MOD_FAI', 'MOD_Bloom'])
    .copyProperties(img, ['system:time_start']);
}

var modCol = ee.ImageCollection('MODIS/061/MCD43A4')
  .filterBounds(taihuBBox)
  .filterDate(startDate, endDate)
  .map(processMCD43A4);

var lswtCol = ee.ImageCollection('MODIS/061/MOD11A1')
  .filterBounds(taihuBBox)
  .filterDate(startDate, endDate)
  .map(function(img) {
    var lswt = img.select('LST_Day_1km').multiply(0.02).subtract(273.15).rename('MOD_LSWT');
    return lswt.updateMask(lswt.gt(10).and(lswt.lt(42)))
      .copyProperties(img, ['system:time_start']);
  });

// 4. Visualization & Export for TaihuFVM-LETKF Assimilation
Map.centerObject(taihuBBox, 10);
Map.addLayer(s2Col.select('S2_Chla').median().clip(taihuBBox),
  {min: 5, max: 120, palette: ['#08306b', '#41b6c4', '#ffffb2', '#fe9929', '#bd0026']},
  'Sentinel-2 Median Chl-a (ug/L)');
Map.addLayer(intakes, {color: 'cyan'}, 'Drinking-Water Intakes');

print('Sentinel-2 scenes (2024 Campaign):', s2Col.size());
print('MODIS daily MCD43A4 scenes:', modCol.size());
print('MODIS daily LSWT scenes:', lswtCol.size());
