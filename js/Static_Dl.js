var LFMC = ee.FeatureCollection("projects/apt-trainer-483518-q8/assets/LFMC_WUS"),
    STATE = ee.FeatureCollection("TIGER/2018/States"),
    DEM = ee.ImageCollection("USGS/3DEP/10m_collection"),
    DAYMT = ee.ImageCollection("NASA/ORNL/DAYMET_V4"),
    GRDMT = ee.ImageCollection("IDAHO_EPSCOR/GRIDMET"),
    NLCD = ee.ImageCollection("USGS/NLCD_RELEASES/2021_REL/NLCD"),
    DW = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1");

// ============================================================
// DATE AND LOCATION CONFIGURATION
// ============================================================
var DATE_START = '2015-10-01';
var DATE_END   = '2023-10-01';
var bound = STATE.filter(ee.Filter.inList('NAME', [
  'Washington', 'Oregon', 'California', 'Nevada', 'Idaho', 'Montana',
  'Utah', 'Arizona', 'Wyoming', 'Colorado', 'New Mexico', 'Texas'
]));


var sites = LFMC
  .filterBounds(bound)
  .map(function(f) {
    var dateParsed = ee.Date.parse('yyyy-MM-dd', ee.String(f.get('DATE')));
    return f.set('system:time_start', dateParsed.millis()).buffer(80);
  })
  .filterDate(DATE_START, DATE_END)
  .filter(ee.Filter.eq('FUNCTIONALTYPE', PFType));

sites = sites.map(function(f) {
  var coords = f.geometry().centroid(1).coordinates();
  var d = ee.Date(f.get('system:time_start'));
  return f
    .set('lon', coords.get(0))
    .set('lat', coords.get(1))
    .set('year', d.get('year'))
    .set('month', d.get('month'));
});


// ============================================================
// Adding Static Params
// ============================================================

// Reduce to one row per unique site for terrain + landcover
// (these don't depend on observation date, so a single row per
// SITENAME is all we need)
var uniqueSites = sites.distinct('SITENAME');

// Terrain
var topo = DEM.mosaic().setDefaultProjection(DEM.first().projection());
var terrain = ee.Terrain.products(topo);
var elevation = terrain.select('elevation');
var slope     = terrain.select('slope');
var aspect    = terrain.select('aspect');
var terrainBands = elevation.addBands(slope).addBands(aspect);

uniqueSites = uniqueSites.map(function(f) {
  var stats = terrainBands.reduceRegion({
    reducer:    ee.Reducer.mean(),
    geometry:   f.geometry(),
    scale:      10,
    maxPixels:  1e9,
    bestEffort: true,
    tileScale:  4
  });
  return f
    .set('elevation', stats.get('elevation'))
    .set('slope',     stats.get('slope'))
    .set('aspect',    stats.get('aspect'));
});

// Landcover
var LC = NLCD.filterBounds(bound).mosaic().select('landcover');
uniqueSites = uniqueSites.map(function(f) {
  var stats = LC.reduceRegion({
    reducer:    ee.Reducer.mode(),
    geometry:   f.geometry(),
    scale:      30,
    maxPixels:  1e9,
    bestEffort: true
  });
  return f
    .set('NLCD', stats.get('landcover'));
});

print(uniqueSites.size(), 'unique sites (terrain + landcover)');

Export.table.toDrive({
  collection:     uniqueSites,
  description:    'LFMC_static_terrain_landcover_' + PFType,
  folder:         'LFMC_Site_Static',
  fileNamePrefix: 'LFMC_static_terrain_landcover_' + PFType,
  fileFormat:     'CSV',
  selectors:      ['SITENAME', 'lon', 'lat', 'elevation', 'slope', 'aspect', 'NLCD']
});

// ============================================================
// Monthly weather climatology per unique site (site x month)
// ============================================================

// Merge DAYMET + GRIDMET into 12 monthly composites (as before)
var CLIMATOLOGY_YEARS = 20;
var CLIMATOLOGY_END   = ee.Date(DATE_END);
var CLIMATOLOGY_START = CLIMATOLOGY_END.advance(-CLIMATOLOGY_YEARS, 'year');

var DAYMT_BANDS = ['srad', 'prcp', 'tmax', 'tmin', 'vp'];
var GRDMT_BANDS = ['vs'];
var DAYMT_filtered = DAYMT.filterBounds(bound)
  .filterDate(CLIMATOLOGY_START, CLIMATOLOGY_END)
  .select(DAYMT_BANDS);
var GRDMT_filtered = GRDMT.filterBounds(bound)
  .filterDate(CLIMATOLOGY_START, CLIMATOLOGY_END)
  .select(GRDMT_BANDS);
var months = ee.List.sequence(1, 12);

var DAYMT_monthly = ee.ImageCollection.fromImages(
  months.map(function(m) {
    return DAYMT_filtered.filter(ee.Filter.calendarRange(m, m, 'month')).mean().set('month', m);
  })
);
var GRDMT_monthly = ee.ImageCollection.fromImages(
  months.map(function(m) {
    return GRDMT_filtered.filter(ee.Filter.calendarRange(m, m, 'month')).mean().set('month', m);
  })
);
var meanWeather = ee.ImageCollection(
  months.map(function(m) {
    m = ee.Number(m);
    var daymetImg = DAYMT_monthly.filter(ee.Filter.eq('month', m)).first();
    var grdmetImg = GRDMT_monthly.filter(ee.Filter.eq('month', m)).first();
    return daymetImg.addBands(grdmetImg).set('month', m);
  })
);

// Cross unique sites x 12 months -> one row per site-month pair
var siteMonthPairs = uniqueSites.map(function(f) {
  return ee.FeatureCollection(
    months.map(function(m) {
      return f.set('month', m);
    })
  );
}).flatten();

var weatherBySiteMonth = siteMonthPairs.map(function(f) {
  var monthlyImage = meanWeather.filter(ee.Filter.eq('month', f.get('month'))).first();
  var stats = monthlyImage.reduceRegion({
    reducer:    ee.Reducer.mean(),
    geometry:   f.geometry(),
    scale:      1000,
    maxPixels:  1e9,
    bestEffort: true,
    tileScale:  4
  });
  return f
    .set('avgprecip',  stats.get('prcp'))
    .set('avgsolrad',  stats.get('srad'))
    .set('avgmaxtemp', stats.get('tmax'))
    .set('avgmintemp', stats.get('tmin'))
    .set('avgwvp',     stats.get('vp'))
    .set('avgwind',    stats.get('vs'));
});

Export.table.toDrive({
  collection:     weatherBySiteMonth,
  description:    'LFMC_static_weather_' + PFType,
  folder:         'LFMC_Site_Static',
  fileNamePrefix: 'LFMC_static_weather_' + PFType,
  fileFormat:     'CSV',
  selectors:      ['SITENAME', 'month', 'avgprecip', 'avgsolrad',
                    'avgmaxtemp', 'avgmintemp', 'avgwvp', 'avgwind']
});
