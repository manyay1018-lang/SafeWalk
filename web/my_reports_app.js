(() => {
  const $=id=>document.getElementById(id);
  const esc=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let entries=[];
  const fetchApi=async(path)=>{
    const token=localStorage.getItem('safewalk_token')||'';
    const response=await fetch(path,{credentials:'same-origin',headers:token?{Authorization:'Bearer '+token}:{}});
    const data=await response.json().catch(()=>({}));
    if(!response.ok)throw new Error(data.detail||'Request failed ('+response.status+')');
    return data;
  };
  const fmt=value=>value?new Date(value).toLocaleString():'Not provided';
  const locationLabel=item=>Number.isFinite(Number(item.latitude))&&Number.isFinite(Number(item.longitude))?Number(item.latitude).toFixed(5)+', '+Number(item.longitude).toFixed(5):'Location unavailable';
  function renderSummary(summary){
    const labels=[['total','Total reports'],['open','Open'],['pending_review','Pending review'],['verified','Verified'],['rejected','Rejected'],['resolved','Resolved']];
    $('my-reports-summary').innerHTML=labels.map(([key,label])=>'<div class="item"><small>'+label+'</small><strong style="display:block;font-size:24px">'+Number(summary[key]||0)+'</strong></div>').join('');
  }
  function renderList(){
    const root=$('my-reports-list');
    if(!entries.length){root.innerHTML='<div class="item"><strong>No account-linked reports yet.</strong><p>Reports submitted anonymously are tracked separately and never appear here.</p><button class="button secondary" onclick="showPage(\'safety\')">Submit a report</button></div>';return}
    root.innerHTML=entries.map(item=>'<article class="item"><div class="journal-entry-heading"><strong>'+esc(item.category)+'</strong><span class="pill">'+esc(item.status)+' · '+esc(item.verification_status)+'</span></div><p><strong>Location:</strong> '+esc(locationLabel(item))+'</p><p><strong>Submitted:</strong> '+esc(fmt(item.created_at))+'</p><small>Report ID: '+esc(item.id)+'</small><div class="actions" style="margin-top:10px"><button class="button secondary" data-report-details="'+esc(item.id)+'">View details</button></div></article>').join('');
    root.querySelectorAll('[data-report-details]').forEach(button=>button.onclick=()=>loadDetails(button.dataset.reportDetails));
  }
  async function loadDetails(id){
    const root=$('my-report-details');root.classList.remove('hidden');root.textContent='Loading report details…';
    try{
      const data=await fetchApi('/api/my/reports/'+encodeURIComponent(id));const r=data.report;
      root.innerHTML='<div class="actions" style="justify-content:space-between"><h2>Report details</h2><button class="button ghost" data-close-report>Close details</button></div><p><strong>Report ID:</strong> '+esc(r.id)+'</p><p><strong>Category:</strong> '+esc(r.category)+' · <strong>Severity:</strong> '+Number(r.severity)+'</p><p><strong>Location:</strong> '+esc(locationLabel(r))+'</p><p><strong>Submitted:</strong> '+esc(fmt(r.created_at))+'</p><p><strong>Incident date:</strong> '+esc(fmt(r.observed_at))+'</p><p><strong>Current status:</strong> '+esc(r.status)+' · <strong>Review:</strong> '+esc(r.verification_status)+'</p><h3>Description</h3><p class="journal-entry-text">'+esc(r.description||'No description was provided.')+'</p><h3>Community confirmations</h3><p>Reported present: '+Number(data.community_confirmations.present||0)+' · Reported resolved: '+Number(data.community_confirmations.resolved||0)+'</p><h3>Status history</h3><div class="list">'+(data.status_history||[]).map(event=>'<div class="item"><strong>'+esc(event.action.replaceAll('_',' '))+'</strong><br><small>'+esc(fmt(event.created_at))+'</small></div>').join('')+'</div><h3>Notes shared by the reviewer</h3><div class="list">'+(data.review_notes||[]).map(note=>'<div class="item"><strong>'+esc(note.action.replaceAll('_',' '))+'</strong><p>'+esc(note.note)+'</p><small>'+esc(fmt(note.created_at))+'</small></div>').join('')+'</div>';
      root.querySelector('[data-close-report]').onclick=()=>root.classList.add('hidden');
      root.scrollIntoView({behavior:'smooth',block:'start'});
    }catch(error){root.innerHTML='<div class="actions"><strong>Could not load report details.</strong><button class="button ghost" data-close-report>Close</button></div><p class="danger">'+esc(error.message)+'</p>';root.querySelector('[data-close-report]').onclick=()=>root.classList.add('hidden')}
  }
  async function load(){
    $('my-reports-list').innerHTML='<p class="muted">Loading reports from your account…</p>';
    $('my-reports-status').textContent='';
    try{
      const filter=$('my-reports-filter').value;const data=await fetchApi('/api/my/reports'+(filter?'?status='+encodeURIComponent(filter):''));
      entries=data.reports||[];renderSummary(data.summary||{});renderList();
      $('my-reports-status').textContent=entries.length+' report'+(entries.length===1?'':'s')+' loaded from your account.';
    }catch(error){$('my-reports-list').innerHTML='<p class="danger">'+esc(error.message)+'</p>';$('my-reports-summary').innerHTML='';$('my-reports-status').textContent='Reports could not be loaded.'}
  }
  window.safeWalkLoadMyReports=load;
  window.safeWalkClearMyReports=()=>{entries=[];$('my-reports-list')?.replaceChildren();$('my-reports-summary')?.replaceChildren();$('my-report-details')?.replaceChildren()};
  $('my-reports-filter')?.addEventListener('change',load);
})();
