const test = require('node:test');
const assert = require('node:assert/strict');
require('../web/nearby_places.js');
const app = require('../web/nearby_app.js');

test('nearby search recognizes common facility terms and returns the stored category', () => {
  assert.equal(app.inferredCategory('community clinic'), 'clinic');
  assert.equal(app.inferredCategory('public toilet'), 'public_toilet');
  assert.equal(app.inferredCategory('tea cafe'), 'cafe');
  assert.equal(app.inferredCategory('Manipal'), null);
});

test('nearby requests require explicit coordinates and support a free-text place query', () => {
  const params = app.queryParams({latitude: 12.3, longitude: 77.4}, 'pharmacy', 'Apollo');
  assert.equal(params.get('latitude'), '12.3');
  assert.equal(params.get('longitude'), '77.4');
  assert.equal(params.get('category'), 'pharmacy');
  assert.equal(params.get('q'), 'Apollo');
});

test('nearby address output does not manufacture a street address', () => {
  const escape = value => String(value).replaceAll('&', '&amp;');
  assert.equal(app.renderAddress('', escape), 'Address not provided by OpenStreetMap');
  assert.equal(app.renderAddress('Station Road', escape), 'Address: Station Road');
});
