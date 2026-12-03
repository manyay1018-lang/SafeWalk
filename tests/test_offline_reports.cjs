const test=require('node:test');
const assert=require('node:assert/strict');
const {webcrypto}=require('node:crypto');
const {create}=require('../web/offline_reports.js');

function memoryStorage(){
  const values=new Map();
  return {getItem:key=>values.get(key)??null,setItem:(key,value)=>values.set(key,String(value)),removeItem:key=>values.delete(key)};
}

test('offline environmental reports are encrypted in tab-scoped storage and sync later',async()=>{
  const storage=memoryStorage(),queue=create(storage,webcrypto);
  const report={category:'pothole',description:'sensitive user text',latitude:12.97,longitude:77.59,observation_kind:'environmental'};
  assert.equal(await queue.enqueue(report),1);
  const stored=storage.getItem('safewalk_offline_report_queue');
  assert.ok(stored);
  assert.equal(stored.includes('sensitive user text'),false);
  assert.equal(stored.includes('12.97'),false);
  let sent;
  const result=await queue.flush(async body=>{sent=body});
  assert.equal(result.sent,1);
  assert.deepEqual(sent,report);
  assert.equal(await queue.count(),0);
  assert.equal(storage.getItem('safewalk_offline_report_key'),null);
});

test('private safety reports cannot enter the offline queue',async()=>{
  const storage=memoryStorage(),queue=create(storage,webcrypto);
  await assert.rejects(queue.enqueue({observation_kind:'crime_report',description:'private'}),/not queued offline/);
  assert.equal(await queue.count(),0);
});
