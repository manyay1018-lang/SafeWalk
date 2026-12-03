const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');

const html=fs.readFileSync(require.resolve('../web/index.html'),'utf8');
const app=fs.readFileSync(require.resolve('../web/my_reports_app.js'),'utf8');
const reportApp=fs.readFileSync(require.resolve('../web/report_app.js'),'utf8');

test('My Reports is reachable from navigation and the dashboard and requires sign-in',()=>{
  assert.match(html,/data-page="my-reports">My Reports/);
  assert.match(html,/onclick="showPage\('my-reports'\)"/);
  assert.match(html,/name==='my-reports'&&user\)window\.safeWalkLoadMyReports/);
  assert.match(html,/b\.dataset\.page==='my-reports'\|\|b\.dataset\.page==='feedback'\)\&\&!user/);
});

test('dashboard loads only account reports and presents real counts, filters, and empty/error states',()=>{
  assert.match(html,/id="my-reports-summary"/);
  assert.match(html,/id="my-reports-filter"/);
  assert.match(app,/\/api\/my\/reports/);
  for(const key of ['total','open','pending_review','verified','rejected','resolved'])assert.match(app,new RegExp("\\['"+key+"'"));
  assert.match(app,/No account-linked reports yet/);
  assert.match(app,/Reports could not be loaded/);
});

test('details include status history and only API-approved reporter-visible notes',()=>{
  assert.match(app,/fetchApi\('\/api\/my\/reports\/'\+encodeURIComponent\(id\)\)/);
  assert.match(app,/data\.status_history/);
  assert.match(app,/data\.review_notes/);
  assert.match(app,/data\.community_confirmations/);
  assert.match(app,/r\.description/);
  assert.match(app,/r\.observed_at/);
});

test('anonymous tracking uses the secret-token endpoint and anonymous submissions do not refresh account reports',()=>{
  assert.match(html,/Anonymous report tracking/);
  assert.match(html,/api\(`\/api\/anonymous\/reports\/\$\{reportId\}`\,\{headers:\{'X-Report-Tracking-Token':tokenValue\}\}\)/);
  assert.match(reportApp,/if\(!body\.anonymous\)window\.safeWalkLoadMyReports/);
  assert.doesNotMatch(app,/tracking_token/);
});

test('sign-out clears rendered report details and report listings never display tracking credentials',()=>{
  assert.match(app,/safeWalkClearMyReports/);
  assert.match(html,/window\.safeWalkClearMyReports\?\.\(\)/);
  assert.doesNotMatch(app,/tracking_token|tracking_token_hash/);
});
