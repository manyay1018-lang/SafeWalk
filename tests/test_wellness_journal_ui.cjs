const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const html = fs.readFileSync(require.resolve('../web/index.html'), 'utf8');

test('wellbeing composer saves a consented mood with optional text and tags to the account API', () => {
  assert.match(html, /id="mood"/);
  assert.match(html, /id="crisis-text"[^>]*maxlength="2000"/);
  assert.match(html, /if\(!\$\('journal-consent'\)\.checked\)/);
  assert.match(html, /consent_confirmed:true/);
  assert.match(html, /api\(path,\{method:journalEditingId\?'PUT':'POST'/);
});

test('saved journal is fetched on entry to its signed-in page and supports filters', () => {
  assert.match(html, /if\(name==='journal'&&user\)loadJournal\(\)/);
  assert.match(html, /api\('\/api\/wellness\/journal'/);
  assert.match(html, /params\.set\('date_from'/);
  assert.match(html, /params\.set\('date_to'/);
  assert.match(html, /params\.set\('mood'/);
  assert.match(html, /journal-filter-from'\)\.onchange=loadJournal/);
});

test('entries can be read, edited with renewed consent, deleted individually, and deleted in bulk', () => {
  assert.match(html, /read\.textContent='Read entry'/);
  assert.match(html, /function editJournalEntry\(id\)/);
  assert.match(html, /Review this entry and confirm consent again before saving changes/);
  assert.match(html, /api\(`\/api\/wellness\/journal\/\$\{encodeURIComponent\(entry\.id\)\}`,\{method:'DELETE'\}\)/);
  assert.match(html, /confirm\('Delete all of your journal entries and mood history\?/);
  assert.match(html, /api\('\/api\/wellness\/journal',\{method:'DELETE'\}\)/);
});

test('mood history visualization is built from returned entries and logout clears rendered private content', () => {
  assert.match(html, /function renderJournalChart\(entries\)/);
  assert.match(html, /for\(const entry of entries\)/);
  assert.match(html, /clearJournalClientData\(\);window\.safeWalkClearMyReports\?\.\(\);window\.safeWalkKindnessClear\?\.\(\);token=/);
  assert.doesNotMatch(html, /localStorage\.(?:setItem|getItem)\([^)]*(?:journal|crisis-text)/i);
});

test('admin page data sources do not query or render journal content', () => {
  const adminStart = html.indexOf('async function loadAdmin()');
  assert.notEqual(adminStart, -1);
  const adminCode = html.slice(adminStart, html.indexOf('\n', adminStart));
  assert.match(adminCode, /\/api\/admin\/(?:summary|heatmap|reports)/);
  assert.doesNotMatch(adminCode, /wellness\/journal|journalEntries|crisis-text/);
  assert.doesNotMatch(html, /console\.(?:log|warn|error)\([^\n]*(?:journal|crisis-text)/i);
});
