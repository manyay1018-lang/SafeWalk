const test = require('node:test');
const assert = require('node:assert/strict');
const travel = require('../web/travel_places.js');

test('location denial gives a manual place-search fallback', () => {
  assert.match(travel.placeLocationError({ code: 1 }), /permission was denied/i);
  assert.match(travel.placeLocationError({ code: 1 }), /search for a starting place/i);
});

test('route parameters are built from selected place results without requiring typed coordinates', () => {
  const params = travel.routeParams(
    { name: 'Current location', latitude: 12.97, longitude: 77.59 },
    { name: 'Sample Metro Station', latitude: 12.98, longitude: 77.60 },
    'main_roads'
  );
  assert.equal(params.get('start_lat'), '12.97');
  assert.equal(params.get('end_lon'), '77.6');
  assert.equal(params.get('preference'), 'main_roads');
});

test('route is rejected until destination is selected from search results', () => {
  assert.throws(() => travel.routeParams({ latitude: 12.97, longitude: 77.59 }, null), /select one of the matching places/i);
});
