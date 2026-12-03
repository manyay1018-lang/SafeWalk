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

test('external map assets cannot block initial frontend event binding', () => {
  assert.match(html, /leaflet\.css[^>]*media="print" onload=/);
  assert.match(html, /leaflet\.js[^>]*defer/);
});

test('assistant facility follow-up uses the travel Leaflet map with filters and real coordinates', () => {
  assert.match(html, /result\.map_requested\)showAssistantFacilityMap\(result\.recommendations\)/);
  assert.match(html, /L\.circleMarker\(\[Number\(item\.latitude\),Number\(item\.longitude\)\]/);
  assert.match(html, /assistant-map-filters/);
  assert.match(html, /Use as destination/);
  assert.match(html, /opening_status==='verified'/);
  assert.match(html, /maxZoom:15/);
});

test('successful owner login opens admin while user login opens home', () => {
  assert.match(html, /showPage\(user\?\.role==='admin'\?'admin':'home'\)/);
  assert.match(html, /Owner signed in\. Administrator dashboard opened\./);
});

test('navigation and mobile controls stay visible and keyboard focused', () => {
  assert.match(html, /\.bottom\{overflow-x:auto/);
  assert.match(html, /\.bottom\{position:sticky;top:66px/);
  assert.match(html, /:focus-visible/);
});

test('private wellbeing controls have one persistent handler, with no stale session-only override', () => {
  assert.equal((html.match(/\$\('mood-save'\)\.onclick=/g) || []).length, 1);
  assert.equal((html.match(/\$\('journal-delete-all'\)\.onclick=/g) || []).length, 1);
  assert.doesNotMatch(html, /safewalk_mood_session/);
});

test('private wellness journal requires explicit consent and uses server storage only', () => {
  assert.match(html, /data-page="journal"[^>]*>♡ My Journal/);
  assert.match(html, /id="journal-consent" type="checkbox"/);
  assert.match(html, /\/api\/wellness\/journal/);
  assert.match(html, /consent_confirmed:true/);
  assert.match(html, /Delete all journal entries/);
  assert.doesNotMatch(html, /localStorage\.(?:setItem|getItem)\([^)]*(?:journal|crisis-text)/i);
});
