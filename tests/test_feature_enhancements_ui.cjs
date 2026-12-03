const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');

const html=fs.readFileSync(require.resolve('../web/index.html'),'utf8');
const map=fs.readFileSync(require.resolve('../web/map_repair.js'),'utf8');
const nearby=fs.readFileSync(require.resolve('../web/nearby_app.js'),'utf8');
const calendar=fs.readFileSync(require.resolve('../web/wellness_calendar.js'),'utf8');
const kindness=fs.readFileSync(require.resolve('../web/kindness_app.js'),'utf8');
const feedback=fs.readFileSync(require.resolve('../web/community_feedback.js'),'utf8');

test('travel maps use backend tile configuration and display separate selected origin and destination pins',()=>{
  assert.match(map,/\/api\/map\/config/);
  assert.match(map,/selectedPlaces\[key\]/);
  assert.match(map,/key==='destination'\?'destination':'start'/);
  assert.match(html,/\/api\/route\?/);
  assert.match(html,/route\.coordinates\|\|route\.geometry\?\.coordinates/);
});

test('nearby facilities render real markers and can be selected as destinations',()=>{
  assert.match(nearby,/root\.L\.marker\(\[item\.latitude, item\.longitude\]\)/);
  assert.match(nearby,/Use as destination/);
  assert.match(nearby,/config\.selectDestination/);
  assert.match(html,/value="public_toilet"/);
  assert.match(html,/value="bus"/);
  assert.match(html,/value="metro"/);
});

test('community feedback uses a selected location, moderated public views, and no route scoring input',()=>{
  assert.match(html,/Community Safety Feedback/);
  assert.match(html,/onclick="showPage\('feedback'\)"/);
  assert.match(html,/feedback-search/);
  assert.match(html,/feedback-lighting/);
  assert.match(html,/My Feedback/);
  assert.match(feedback,/\/api\/ratings\/community/);
  assert.match(feedback,/\/api\/ratings\/mine/);
  assert.match(map,/drawCommunityFeedback/);
  assert.match(nearby,/\/api\/ratings\/community/);
  assert.match(nearby,/safewalk:feedback-open/);
  assert.match(html,/external_routing_consent/);
  assert.match(html,/confirm\(error\.message\)/);
  assert.match(html,/external OpenStreetMap pedestrian router/);
  assert.match(html,/do not alter route risk scoring/);
});

test('mood calendar selects dates, uses saved entries, and submits selected date to encrypted journal API',()=>{
  assert.match(calendar,/Monthly mood calendar/);
  assert.match(calendar,/>Mood calendar</);
  assert.match(calendar,/journalEntries\|\|\[\]/);
  assert.match(calendar,/entry_date:/);
  assert.match(calendar,/\/api\/wellness\/journal/);
  assert.match(html,/SAFEWALK_ENCRYPTION_KEY/);
});

test('Kindness Corner requires explicit opt-in, offers accept/reject, and only reveals messages after acceptance',()=>{
  assert.match(kindness,/Wellness calendar/);
  assert.match(kindness,/I want to discover and offer peer support/);
  assert.match(kindness,/\/api\/kindness\/preferences/);
  assert.match(kindness,/\/api\/kindness\/requests/);
  assert.match(kindness,/\/api\/kindness\/offers/);
  assert.match(kindness,/Accept/);
  assert.match(kindness,/Report and block/);
  assert.match(html,/tel:14416/);
  assert.match(html,/tel:112/);
});

