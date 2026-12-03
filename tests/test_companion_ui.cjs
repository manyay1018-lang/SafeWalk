const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const html = fs.readFileSync(require.resolve('../web/index.html'), 'utf8');
const app = fs.readFileSync(require.resolve('../web/companion_app.js'), 'utf8');

test('discovery is clearly women-only and asks for private self-identification before opt-in', () => {
  assert.match(html, /Women travelling to similar destinations/);
  assert.match(html, /id="companion-women-confirm"/);
  assert.match(app, /women_only_confirmed:\$\('companion-women-confirm'\)\.checked/);
  assert.match(app, /\/api\/companion\/profile/);
});

test('interest uses broad selectable windows and discovery renders real API matches', () => {
  assert.match(html, /<select id="companion-window">/);
  assert.match(html, /value="weekday_evening"/);
  assert.match(html, /Exact departure times are not accepted/);
  assert.match(app, /\/api\/companion\/matches/);
  assert.match(app, /item\.compatibility/);
  assert.match(app, /item\.travel_mode/);
  assert.match(app, /Looking for compatible opted-in travel interests/);
  assert.match(app, /No compatible opted-in travel interests found/);
  assert.match(app, /setResults\(error\.message,true\)/);
});

test('posting refreshes matches and requests, with accepted-only messaging controls', () => {
  assert.match(app, /await Promise\.all\(\[findMatches\(\),refreshRequests\(\)\]\)/);
  assert.match(app, /item\.status==='accepted'/);
  assert.match(app, /data-decision="accepted"/);
  assert.match(app, /data-send[\s\S]*encodeURIComponent\(button\.dataset\.send\)[\s\S]*\/messages/);
});

test('companion client uses same-origin authenticated cookies and does not persist discovery data', () => {
  assert.match(app, /credentials:'same-origin'/);
  assert.doesNotMatch(app, /localStorage|sessionStorage/);
  assert.doesNotMatch(app, /phone_e164|email|home_address|latitude|longitude/);
});
