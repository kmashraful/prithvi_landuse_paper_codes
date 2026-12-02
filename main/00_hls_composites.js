// Seasonal HLS L30 v2 median composites for 2024 over Oregon, Washington and Idaho.
// Run in the Google Earth Engine Code Editor.
// Output  GeoTIFF tiles HLS_<season>_2024*.tif in Google Drive (EPSG:4326 at a 30 m scale; bands B4, B3, B2, B5, B6, B7)

// Mask cloud (Fmask bit 1) and cloud shadow (Fmask bit 3)
function maskHLS(image) {
  var fmask = image.select('Fmask').toInt();
  var cloudBit = 1 << 1;
  var cloudShadowBit = 1 << 3;
  var mask = fmask.bitwiseAnd(cloudBit).eq(0)
             .and(fmask.bitwiseAnd(cloudShadowBit).eq(0));
  return image.updateMask(mask);
}

var hls = ee.ImageCollection('NASA/HLS/HLSL30/v002')
            .filterDate('2024-01-01', '2025-01-01').map(maskHLS);

var seasons = {
  maraprmay: ['2024-03-01', '2024-05-31'],
  junjulaug: ['2024-06-01', '2024-08-31'],
  septoctnov: ['2024-09-01', '2024-11-30']
};

var bandsToKeep = ['B4', 'B3', 'B2', 'B5', 'B6', 'B7'];

var dataset = ee.FeatureCollection('WM/geoLab/geoBoundaries/600/ADM1');
var western_states_list = ['Oregon', 'Washington', 'Idaho'];
var western_states = dataset.filter(ee.Filter.inList('shapeName', western_states_list));
var region = western_states.geometry();

Map.centerObject(western_states, 6);

Object.keys(seasons).forEach(function(season) {
  var dates = seasons[season];
  var start = dates[0];
  var end = dates[1];

  var seasonImages = hls.filterDate(start, end);
  var composite = seasonImages.median();

  var renamedBandNames = composite.bandNames().map(function(b) {
    return ee.String(b).cat('_' + season);
  });
  composite = composite.rename(renamedBandNames);

  var filteredNames = bandsToKeep.map(function(b){ return b + '_' + season; });
  composite = composite.select(filteredNames).clip(region);

  var visParams = {
    bands: ['B4_' + season, 'B3_' + season, 'B2_' + season],
    min: 0.06,
    max: 0.6,
    gamma: 1.3
  };

  Export.image.toDrive({
    image: composite,
    description: 'HLS_' + season + '_2024',
    folder: 'HLS_2024',
    fileNamePrefix: 'HLS_' + season + '_2024',
    region: region,
    scale: 30,
    maxPixels: 1e13
  });

  Map.addLayer(composite, visParams, season + ' (true color)', false);
});

Map.addLayer(western_states.style({color: '000000', fillColor: '00000000', width: 1}), {}, 'Western states boundary');
