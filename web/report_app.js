(() => {
  const $=id=>document.getElementById(id);
  let offlineQueue=null;
  try{offlineQueue=window.SafeWalkOfflineReports?.create()||null}catch{}
  const api=async(path,options={})=>{
    const token=localStorage.getItem('safewalk_token')||'';
    const response=await fetch(path,{...options,credentials:'same-origin',headers:{...(options.body instanceof FormData?{}:{'Content-Type':'application/json'}),...(token?{Authorization:'Bearer '+token}:{}),...(options.headers||{})}});
    const body=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(body.detail||'Request failed ('+response.status+')');
    return body;
  };
  const tell=(text,error=false)=>{const node=$('report-msg');node.textContent=text;node.classList.toggle('danger',error)};
  async function flushOfflineReports(){
    if(!offlineQueue||!navigator.onLine)return;
    const result=await offlineQueue.flush(async body=>{
      const saved=await api('/api/reports',{method:'POST',body:JSON.stringify(body)});
      if(saved.tracking_token){$('track-id').value=saved.id;$('track-token').value=saved.tracking_token}
      if(!body.anonymous)window.safeWalkLoadMyReports?.();
    });
    if(result.sent)tell(result.sent+' encrypted offline report(s) submitted. '+result.remaining+' remain queued.');
  }
  window.addEventListener('online',()=>flushOfflineReports().catch(()=>tell('Offline reports remain encrypted in this tab and will retry when connected.')));
  flushOfflineReports().catch(()=>{});
  $('report-btn')?.addEventListener('click',async()=>{
    const place=window.safeWalkSelectedPlaces?.report;
    if(!place||!Number.isFinite(Number(place.latitude))||!Number.isFinite(Number(place.longitude))){tell('Choose an incident place or use current location before saving.',true);return}
    const category=$('category').value;
    const privateCategories=new Set(['teasing and bullying','harassment','following or stalking concern','inappropriate behaviour','other public-space concern']);
    const body={category,description:$('description').value,latitude:Number(place.latitude),longitude:Number(place.longitude),severity:Number($('severity').value),observed_at:$('incident-time').value?new Date($('incident-time').value).toISOString():null,observation_kind:privateCategories.has(category.toLowerCase())?'crime_report':'environmental',anonymous:$('anonymous-report').checked};
    const image=$('report-image').files?.[0];
    if(image&&image.size>10*1024*1024){tell('Choose an image smaller than 10 MB.',true);return}
    if(image&&!['image/jpeg','image/png'].includes(image.type)){tell('Only JPG and PNG images are supported.',true);return}
    try{
      const saved=await api('/api/reports',{method:'POST',body:JSON.stringify(body)});
      if(saved.tracking_token){$('track-id').value=saved.id;$('track-token').value=saved.tracking_token}
      let detail='Report saved. Status: '+saved.status+'. '+saved.message;if(!body.anonymous)detail+=' Open My Reports for your account-linked report details.';
      if(saved.possible_duplicate)detail+=' Similar recent reports: '+saved.similar_recent_reports+'.';
      if(image){
        try{
          const form=new FormData();form.append('file',image,image.name);
          const result=await api('/api/reports/'+encodeURIComponent(saved.id)+'/road-image',{method:'POST',body:form,headers:body.anonymous&&saved.tracking_token?{'X-Report-Tracking-Token':saved.tracking_token}:{}});
          const road=result.road_damage||result;
          const roadText=road.detections.map(d=>d.class_name+' '+Math.round(d.confidence*100)+'%').join(', ')||'No road damage was detected by the model in the submitted image';
          const infra=result.infrastructure;
          const infraText=infra?.status==='ok'?infra.predictions.map(d=>d.class_name+' '+Math.round(d.confidence*100)+'%').join(', '):
            infra?.status==='low_confidence'?'classifier abstained; low-score candidates: '+(infra.top_candidates||[]).map(d=>d.class_name+' '+Math.round(d.score*100)+'%').join(', '):
              infra?.status==='runtime_unavailable'?'classifier runtime unavailable':'classifier pending labeled data/model';
          detail+=' Road-damage model: '+roadText+'. Infrastructure classifier: '+infraText+'. The uploaded photo was analyzed and discarded. The road-damage model only identifies visible road-damage categories; it cannot assess crime, harassment, or overall personal safety. Results are review aids, not verified findings.';
        }catch(error){detail+=' Report saved, but image analysis failed: '+error.message}
      }
      $('report-image').value='';
      if(!body.anonymous)window.safeWalkLoadMyReports?.();
      tell(detail);
    }catch(error){
      if(body.observation_kind==='environmental'&&offlineQueue&&(!navigator.onLine||error instanceof TypeError)){
        try{
          const count=await offlineQueue.enqueue(body);
          tell('Encrypted environmental report queued in this browser tab ('+count+' pending). It will sync when online. Private reports and photos are not queued; keep this tab open until sync completes.');
          return;
        }catch(queueError){tell(queueError.message,true);return}
      }
      tell(error.message,true)
    }
  });
})();
