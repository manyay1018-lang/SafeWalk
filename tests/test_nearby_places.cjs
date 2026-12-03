const test = require('node:test');
const assert = require('node:assert/strict');
const nearby = require('../web/nearby_places.js');

test('nearby location uses an explicit selection or saved manual point and has no city fallback', () => {
  assert.equal(nearby.resolveNearbyLocation({}), null);
  assert.deepEqual(nearby.resolveNearbyLocation({ savedManual: { latitude: '1.2', longitude: '2.3' } }), {
    latitude: 1.2, longitude: 2.3, source: 'saved manual'
  });
});

test('a selected nearby point takes priority over current and saved manual points', () => {
  assert.deepEqual(nearby.resolveNearbyLocation({
    selected: { latitude: 3, longitude: 4 },
    current: { latitude: 1, longitude: 2 },
    savedManual: { latitude: 5, longitude: 6 }
  }), { latitude: 3, longitude: 4, source: 'selected' });
});

test('facility labels distinguish clinics, hospitals, public toilets, and waiting places', () => {
  assert.equal(nearby.facilityLabel('clinic'), 'Clinic');
  assert.equal(nearby.facilityLabel('hospital'), 'Hospital');
  assert.equal(nearby.facilityLabel('public_toilet'), 'Public toilet');
  assert.equal(nearby.facilityLabel('waiting_place'), 'Bench / waiting place');
});

test('missing OSM addresses remain missing instead of becoming invented address text', () => {
  assert.equal(nearby.addressLabel('  Main Road, Bengaluru  '), 'Main Road, Bengaluru');
  assert.equal(nearby.addressLabel(''), null);
});
