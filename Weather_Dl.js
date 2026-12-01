var STATE = ee.FeatureCollection("TIGER/2018/States"),
    DEM1 = ee.Image("USGS/SRTMGL1_003"),
    DAYMT = ee.ImageCollection("NASA/ORNL/DAYMET_V4"),
    LTMW = ee.Image("users/nkincaid/DAYMET_LongTermMean_CA"),
    GRDMT = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET"),
    LFMC = ee.FeatureCollection("projects/apt-trainer-483518-q8/assets/LFMC_WUS");

// ============================================================
// DATE AND LOCATION CONFIGURATION
// ============================================================
var DATE_START = '2015-10-01';
var DATE_END   = '2023-10-01';

var WUS = STATE.filter(ee.Filter.inList('NAME', [
  'Washington', 'Oregon', 'California', 'Nevada', 'Idaho', 'Montana',
  'Utah', 'Arizona', 'Wyoming', 'Colorado', 'New Mexico', 'Texas'
]));

var CA = STATE.filter(ee.Filter.inList('NAME', ['California']));

var bound = WUS;


// for weather lets do 7, 30, and 150 day (Capps et al 2022)

// ============================================================
// COLLECTION CONFIG — day-of values (band, output name, scale)
// ============================================================
var COLLECTIONS = [
  {
    name:       'Daymet',
    collection: DAYMT,
    bands:      ['dayl', 'prcp', 'srad', 'tmax', 'tmin', 'vp'],
    newnames:   ['DAYL', 'PRCP', 'SRAD', 'TMAX', 'TMIN', 'VAPR'],
    scale:      1000,
  },
  {
    name:       'Gridmet',
    collection: GRDMT,
    bands:      ['vs'],
    newnames:   ['WSPD'],
    scale:      4638.3,
  },
];

// ============================================================
// ROLLING WINDOW CONFIG
// ============================================================
// Daymet-band means (previous N days, NOT including the sample day itself)
var MEAN_WINDOWS = [
  { collection: DAYMT, band: 'srad', newname: 'SRAD', scale: 1000, days: [7, 30, 150] },
  { collection: DAYMT, band: 'tmax', newname: 'TMAX', scale: 1000, days: [7, 30, 150] },
  { collection: DAYMT, band: 'vp',   newname: 'VAPR', scale: 1000, days: [7, 30, 150] },
  { collection: GRDMT, band: 'vs',   newname: 'WSPD', scale: 4638.3, days: [7, 30] },
];

// Sum windows (currently just PRCP)
var SUM_WINDOWS = [
  { collection: DAYMT, band: 'prcp', newname: 'PRCP', scale: 1000, days: [7, 30, 150] },
];

// ============================================================
// SITES
// ============================================================
var sites = LFMC
  .filterBounds(bound)
  .filter(ee.Filter.notNull(['DATE']))
  .map(function(f) {
    var dateParsed = ee.Date.parse('yyyy-MM-dd', ee.String(f.get('DATE')));
    return f.set('system:time_start', dateParsed.millis());
  })
  .filterDate(DATE_START, DATE_END);

sites = sites.map(function(f) {
  var coords = f.geometry().centroid(1).coordinates();
  return f
    .set('lon', coords.get(0))
    .set('lat', coords.get(1));
});

// ============================================================
// HELPERS
// ============================================================

var MISSING_VALUE = -9999; // sentinel for missing day-of / window data

function addDayOf(f, cfg) {
  var date = ee.Date(f.get('system:time_start'));
  var geom = f.geometry();

  var filtered = ee.ImageCollection(cfg.collection)
    .filterDate(date, date.advance(1, 'day'))
    .select(cfg.bands, cfg.newnames);

  var fallback = ee.Image.constant(ee.List.repeat(MISSING_VALUE, cfg.newnames.length))
    .rename(cfg.newnames);

  var img = ee.Image(ee.Algorithms.If(filtered.size().gt(0), filtered.first(), fallback));

  var vals = img.reduceRegion({ reducer: ee.Reducer.first(), geometry: geom, scale: cfg.scale });

  return f.set(vals);
}

function addWindowStat(f, cfg, days, statType) {
  var date = ee.Date(f.get('system:time_start'));
  var geom = f.geometry();
  var start = date.advance(-days, 'day');

  var filtered = ee.ImageCollection(cfg.collection)
    .filterDate(start, date) 
    .select(cfg.band);

  var stat = statType === 'sum' ? filtered.sum() : filtered.mean();
  var fallback = ee.Image.constant(MISSING_VALUE).rename(cfg.band);

  var reduced = ee.Image(ee.Algorithms.If(filtered.size().gt(0), stat, fallback));

  var val = reduced.reduceRegion({ reducer: ee.Reducer.first(), geometry: geom, scale: cfg.scale }).get(cfg.band);

  var propName = cfg.newname + '_' + days;
  return f.set(propName, val);
}

// ============================================================
// MAIN EXTRACTION
// ============================================================
var sitesWithWeather = sites.map(function(f) {

  COLLECTIONS.forEach(function(cfg) {
    f = addDayOf(f, cfg);
  });

  // rolling means (srad, tmax, vapr, wdsp)
  MEAN_WINDOWS.forEach(function(cfg) {
    cfg.days.forEach(function(days) {
      f = addWindowStat(f, cfg, days, 'mean');
    });
  });

  // rolling sums (prcp)
  SUM_WINDOWS.forEach(function(cfg) {
    cfg.days.forEach(function(days) {
      f = addWindowStat(f, cfg, days, 'sum');
    });
  });

  return f;
});

// ============================================================
// EXPORT
// ============================================================

var dayOfCols = [];
COLLECTIONS.forEach(function(cfg) { dayOfCols = dayOfCols.concat(cfg.newnames); });

var windowCols = [];
MEAN_WINDOWS.forEach(function(cfg) {
  cfg.days.forEach(function(days) { windowCols.push(cfg.newname + '_' + days); });
});
SUM_WINDOWS.forEach(function(cfg) {
  cfg.days.forEach(function(days) { windowCols.push(cfg.newname + '_' + days); });
});

var LFMC_COLS = ['SORTID', 'DATE'];

var exportCols = ['lon', 'lat', 'system:time_start']
  .concat(LFMC_COLS)
  .concat(dayOfCols)
  .concat(windowCols);

Export.table.toDrive({
  collection: sitesWithWeather,
  description: 'LFMC_weather_extraction',
  folder: 'GEE_exports',
  fileNamePrefix: 'lfmc_weather_' + DATE_START + '_' + DATE_END,
  fileFormat: 'CSV',
  selectors: exportCols
});

print('Sites with weather (preview):', sitesWithWeather.limit(5));
print('Export columns:', exportCols);
