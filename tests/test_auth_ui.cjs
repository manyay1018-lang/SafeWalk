const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const html = fs.readFileSync(require.resolve('../web/index.html'), 'utf8');

test('registration collects required identity and matching password fields', () => {
  for (const id of ['full-name', 'username', 'register-email', 'register-phone', 'password', 'confirm-password']) {
    assert.match(html, new RegExp(`id="${id}"`));
  }
  assert.match(html, /confirm_password:\$\('confirm-password'\)\.value/);
  assert.match(html, /password!==body\.confirm_password/);
  assert.match(html, /const credentials=identifier\.includes\('@'\)\?\{email:identifier/);
});

test('new sessions use same-origin cookies instead of persisting tokens in localStorage', () => {
  assert.match(html, /options\.credentials='same-origin'/);
  assert.doesNotMatch(html, /localStorage\.setItem\('safewalk_token'/);
  assert.match(html, /protected HTTP-only cookie/);
  assert.match(html, /api\('\/api\/session\/upgrade'/);
});

test('both travel map controls are wired to separate picker targets', () => {
  assert.match(html, /start-map-open'\)\.onclick=\(\)=>locationPicker\.open\('start'\)/);
  assert.match(html, /destination-map-open'\)\.onclick=\(\)=>locationPicker\.open\('destination'\)/);
});
