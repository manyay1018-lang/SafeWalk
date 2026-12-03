const test = require('node:test');
const assert = require('node:assert/strict');
const picker = require('../web/location_picker.js');

test('failed reverse geocoding can retain a confirmable approximate map pin', () => {
  const pin = picker.approximatePin(12.97163, 77.59462);
  assert.equal(pin.latitude, 12.97163);
  assert.equal(pin.longitude, 77.59462);
  assert.match(pin.address, /12\.972, 77\.595/);
  assert.equal(pin.fallback, true);
});

test('invalid map points are rejected instead of converted to fake locations', () => {
  assert.throws(() => picker.approximatePin(120, 500), /invalid/i);
});

test('map opens without a location at a neutral zoom instead of a Bengaluru road-graph center', () => {
  assert.deepEqual(picker.initialMapView(null, null), {center: [20, 0], zoom: 2});
});

test('map initial view follows the selected location when one exists', () => {
  assert.deepEqual(picker.initialMapView(null, {latitude: 40.7, longitude: -74}), {
    center: [40.7, -74], zoom: 15
  });
});

test('missing addresses are reported as missing map data, not shown as another address', () => {
  assert.equal(picker.addressLabel(''), 'Address not provided by OpenStreetMap');
  assert.equal(picker.addressLabel('Station Road'), 'Station Road');
});
