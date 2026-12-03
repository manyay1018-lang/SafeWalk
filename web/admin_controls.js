(() => {
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  async function api(path,options={}) {
    const token=localStorage.getItem('safewalk_token')||'';
    const response=await fetch(path,{...options,credentials:'same-origin',headers:{'Content-Type':'application/json',...(token?{Authorization:'Bearer '+token}:{})}});
    const body=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(body.detail||'Request failed ('+response.status+')');
    return body;
  }
  async function load() {
    try{
      const summary=await api('/api/admin/summary');
      const damage=document.getElementById('admin-damage-summary');
      if(damage){
        const imageSummaries=summary.road_damage_summaries||[];
        damage.innerHTML=imageSummaries.map(item=>{
          const label=item.image_label==='no_damage_detected'?'No road damage was detected by the model in the submitted image':item.image_label;
          return '<div>'+esc(label)+': '+item.count+'</div>';
        }).join('')||'<small>No road-image model summaries have been attached.</small>';
        if(imageSummaries.length)damage.innerHTML+='<small>The road-damage model identifies only visible road-damage categories. It cannot assess crime, harassment, or overall personal safety; results are review aids, not verified findings.</small>';
      }
      const data=await api('/api/admin/analytics');
      const target=document.getElementById('spark-analytics');
      if(data.available)target.innerHTML='<p>Published '+esc(data.published_at)+'. '+esc(data.meaning)+'</p><h3>By category</h3>'+data.categories.map(x=>'<div>'+esc(x.category)+': '+x.reports+' · mean severity '+Number(x.mean_severity).toFixed(2)+'</div>').join('')+'<h3>Recent daily totals</h3>'+data.daily.slice(-14).map(x=>'<div>'+esc(x.observed_day)+': '+x.reports+'</div>').join('')+'<p>Coarse hotspot cells: '+data.grid.length+'</p>';
      else target.textContent=data.detail;
      const reports=await api('/api/admin/companion-reports');
      const queue=document.getElementById('companion-moderation');
      queue.innerHTML=reports.map(item=>'<div class="item"><strong>'+esc(item.status)+'</strong> · '+esc(item.created_at)+'<p>'+esc(item.reason)+'</p><label>Set status <select data-moderation="'+esc(item.id)+'"><option '+(item.status==='open'?'selected':'')+'>open</option><option '+(item.status==='under_review'?'selected':'')+'>under_review</option><option '+(item.status==='resolved'?'selected':'')+'>resolved</option></select></label> <button class="button ghost" data-disable-matching="'+item.target_user_id+'">Disable matching for reported account</button></div>').join('')||'<p>No companion reports.</p>';
      queue.querySelectorAll('[data-moderation]').forEach(select=>select.onchange=async()=>{try{await api('/api/admin/companion-reports/'+encodeURIComponent(select.dataset.moderation),{method:'PATCH',body:JSON.stringify({status:select.value})})}catch(error){select.title=error.message}});
      queue.querySelectorAll('[data-disable-matching]').forEach(button=>button.onclick=async()=>{if(!confirm('Disable companion matching and close open travel requests for this account?'))return;try{await api('/api/admin/companion-users/'+encodeURIComponent(button.dataset.disableMatching)+'/disable',{method:'POST'});button.textContent='Matching disabled'}catch(error){button.title=error.message}});
      let kindnessRoot=document.getElementById('kindness-moderation');
      if(!kindnessRoot){kindnessRoot=document.createElement('div');kindnessRoot.id='kindness-moderation';kindnessRoot.className='card';kindnessRoot.style.marginTop='14px';kindnessRoot.innerHTML='<h2>Kindness Corner moderation</h2><h3>Support requests</h3><div id="kindness-admin-requests"></div><h3>Member reports</h3><div id="kindness-admin-reports"></div>';document.getElementById('admin').append(kindnessRoot)}
      const [supportRequests,supportReports]=await Promise.all([api('/api/admin/kindness-requests'),api('/api/admin/kindness-reports')]);
      const requestRoot=document.getElementById('kindness-admin-requests');
      requestRoot.innerHTML=supportRequests.map(item=>'<article class="item"><strong>'+esc(item.category.replaceAll('_',' '))+'</strong> · '+esc(item.status)+' · '+esc(item.alias)+'<br><small>Account '+Number(item.user_id)+' · expires '+esc(item.expires_at)+'</small><br><label>Status <select data-kindness-request="'+esc(item.id)+'"><option '+(item.status==='open'?'selected':'')+'>open</option><option '+(item.status==='under_review'?'selected':'')+'>under_review</option><option '+(item.status==='resolved'?'selected':'')+'>resolved</option></select></label></article>').join('')||'<p>No support requests.</p>';
      requestRoot.querySelectorAll('[data-kindness-request]').forEach(select=>select.onchange=async()=>{try{await api('/api/admin/kindness-requests/'+encodeURIComponent(select.dataset.kindnessRequest),{method:'PATCH',body:JSON.stringify({status:select.value})})}catch(error){select.title=error.message}});
      const reportRoot=document.getElementById('kindness-admin-reports');
      reportRoot.innerHTML=supportReports.map(item=>'<article class="item"><strong>'+esc(item.status)+'</strong> · '+esc(item.created_at)+'<p>'+esc(item.reason)+'</p><small>Reporter '+Number(item.reporter_id)+' · reported account '+Number(item.target_user_id)+'</small><br><label>Status <select data-kindness-report="'+esc(item.id)+'"><option '+(item.status==='open'?'selected':'')+'>open</option><option '+(item.status==='under_review'?'selected':'')+'>under_review</option><option '+(item.status==='resolved'?'selected':'')+'>resolved</option></select></label></article>').join('')||'<p>No member reports.</p>';
      reportRoot.querySelectorAll('[data-kindness-report]').forEach(select=>select.onchange=async()=>{try{await api('/api/admin/kindness-reports/'+encodeURIComponent(select.dataset.kindnessReport),{method:'PATCH',body:JSON.stringify({status:select.value})})}catch(error){select.title=error.message}});
    }catch(error){const target=document.getElementById('spark-analytics');if(target)target.textContent=error.message}
  }
  document.addEventListener('DOMContentLoaded',()=>{
    document.querySelector('[data-page="admin"]')?.addEventListener('click',load);
  });
})();
