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
