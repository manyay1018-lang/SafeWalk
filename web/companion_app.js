(() => {
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  async function call(path, options = {}) {
    const response = await fetch(path, {...options, credentials:'same-origin', headers:{'Content-Type':'application/json', ...(options.headers || {})}});
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.detail || 'Request failed ('+response.status+')');
    return body;
  }
  function message(text, error = false) {
    if (!$('companion-msg')) return;
    $('companion-msg').textContent=text;
    $('companion-msg').classList.toggle('danger',error);
  }
  function setResults(text, error=false) {
    $('companion-results').replaceChildren();
    const status=document.createElement('p'); status.className=error?'danger':'muted'; status.textContent=text;
    $('companion-results').append(status);
  }
  async function loadProfile() {
    const profile=await call('/api/companion/profile');
    $('companion-optin').checked=profile.opted_in;
    $('companion-alias').value=profile.alias||'';
    $('companion-women-confirm').checked=profile.women_only_confirmed;
  }
  async function refreshRequests() {
    $('companion-requests').innerHTML='<p class="muted">Loading connection requests…</p>';
    const data=await call('/api/companion/requests');
    const rows=[...data.incoming.map(item=>({...item,direction:'Incoming'})),...data.outgoing.map(item=>({...item,direction:'Outgoing'}))];
    $('companion-requests').innerHTML=rows.map(item=>'<article class="item"><strong>'+item.direction+' request · '+esc(item.alias)+'</strong><p>Status: '+esc(item.status)+'</p>'+(item.status==='pending'&&item.direction==='Incoming'?'<button class="button secondary" data-decision="accepted" data-request="'+esc(item.id)+'">Accept</button> <button class="button ghost" data-decision="rejected" data-request="'+esc(item.id)+'">Reject</button>':'')+(item.status==='accepted'?'<button class="button secondary" data-thread="'+esc(item.id)+'">Open messages</button><div class="item" data-messages="'+esc(item.id)+'" aria-live="polite"></div><label class="field">Message accepted companion<textarea maxlength="500" data-message="'+esc(item.id)+'" placeholder="Avoid sharing home addresses or exact live location."></textarea></label><button class="button" data-send="'+esc(item.id)+'">Send message</button>':'')+'<div class="actions"><button class="button ghost" data-block="'+Number(item.user_id)+'">Block</button><button class="button ghost" data-report="'+Number(item.user_id)+'">Report and block</button></div></article>').join('')||'<p class="muted">No connection requests yet.</p>';
    $('companion-requests').querySelectorAll('[data-decision]').forEach(button=>button.onclick=async()=>{try{await call('/api/companion/requests/'+encodeURIComponent(button.dataset.request),{method:'PATCH',body:JSON.stringify({status:button.dataset.decision})});await refreshRequests();message('Request status updated.')}catch(error){message(error.message,true)}});
    $('companion-requests').querySelectorAll('[data-block]').forEach(button=>button.onclick=()=>blockUser(button.dataset.block));
    $('companion-requests').querySelectorAll('[data-report]').forEach(button=>button.onclick=()=>reportUser(button.dataset.report));
    $('companion-requests').querySelectorAll('[data-thread]').forEach(button=>button.onclick=()=>loadThread(button.dataset.thread));
    $('companion-requests').querySelectorAll('[data-send]').forEach(button=>button.onclick=async()=>{const input=button.parentElement.querySelector('[data-message]');try{await call('/api/companion/requests/'+encodeURIComponent(button.dataset.send)+'/messages',{method:'POST',body:JSON.stringify({message:input.value})});input.value='';await loadThread(button.dataset.send)}catch(error){message(error.message,true)}});
  }
  async function loadThread(requestId) {
    try{const rows=await call('/api/companion/requests/'+encodeURIComponent(requestId)+'/messages');const target=$('companion-requests').querySelector('[data-messages="'+CSS.escape(requestId)+'"]');target.textContent=rows.map(item=>item.message).join('\n')||'No messages yet.'}catch(error){message(error.message,true)}
  }
  async function blockUser(userId) {
    if(!confirm('Block this account? Their interests and requests will be hidden from you.'))return;
    try{await call('/api/companion/users/'+encodeURIComponent(userId)+'/block',{method:'POST'});message('Account blocked.');await Promise.all([findMatches(),refreshRequests()])}catch(error){message(error.message,true)}
  }
  async function reportUser(userId) {
    const reason=prompt('Briefly describe the concern. This is sent to the SafeWalk administrator.');
    if(!reason)return;
    try{await call('/api/companion/users/'+encodeURIComponent(userId)+'/report',{method:'POST',body:JSON.stringify({reason})});message('Report queued for administrator review; account blocked.');await Promise.all([findMatches(),refreshRequests()])}catch(error){message(error.message,true)}
  }
  async function findMatches() {
    setResults('Looking for compatible opted-in travel interests…');
    try{
      const matches=await call('/api/companion/matches');
      if(!matches.length){setResults('No compatible opted-in travel interests found. Post an active interest and check back later.');return}
      $('companion-results').innerHTML=matches.map(item=>'<article class="item"><strong>'+esc(item.alias)+'</strong><p><strong>Destination area:</strong> '+esc(item.destination_area)+'</p><p><strong>Departure window:</strong> '+esc(item.departure_window)+'</p>'+(item.travel_mode?'<p><strong>Travel mode:</strong> '+esc(item.travel_mode)+'</p>':'')+'<p class="muted">'+esc(item.compatibility)+'</p><div class="actions">'+(item.connection_status?'<span class="pill">Request '+esc(item.connection_status)+'</span>':'<button class="button" data-trip="'+esc(item.trip_id)+'">Send connection request</button>')+'<button class="button ghost" data-block="'+Number(item.user_id)+'">Block</button><button class="button ghost" data-report="'+Number(item.user_id)+'">Report and block</button></div></article>').join('');
      $('companion-results').querySelectorAll('[data-trip]').forEach(button=>button.onclick=async()=>{button.disabled=true;try{await call('/api/companion/trips/'+encodeURIComponent(button.dataset.trip)+'/requests',{method:'POST'});message('Request sent. Messaging is available after the recipient accepts.');await Promise.all([refreshRequests(),findMatches()])}catch(error){message(error.message,true);button.disabled=false}});
      $('companion-results').querySelectorAll('[data-block]').forEach(button=>button.onclick=()=>blockUser(button.dataset.block));
      $('companion-results').querySelectorAll('[data-report]').forEach(button=>button.onclick=()=>reportUser(button.dataset.report));
    }catch(error){setResults(error.message,true)}
  }
  window.safeWalkCompanionOpen=()=>{
    loadProfile().catch(error=>message(error.message,true));
    refreshRequests().catch(error=>{$('companion-requests').innerHTML='<p class="danger">'+esc(error.message)+'</p>'});
  };
  document.addEventListener('DOMContentLoaded',()=>{
    $('companion-save')?.addEventListener('click',async()=>{try{const profile=await call('/api/companion/profile',{method:'PUT',body:JSON.stringify({opted_in:$('companion-optin').checked,alias:$('companion-alias').value,women_only_confirmed:$('companion-women-confirm').checked})});$('companion-optin').checked=profile.opted_in;message('Privacy settings saved. Turning opt-in off closes your active travel interest.');await Promise.all([findMatches(),refreshRequests()])}catch(error){message(error.message,true)}});
    $('companion-post')?.addEventListener('click',async()=>{try{const result=await call('/api/companion/trips',{method:'POST',body:JSON.stringify({destination_area:$('companion-area').value,departure_window:$('companion-window').value})});message('Travel interest posted. Checking for compatible interests…');await Promise.all([findMatches(),refreshRequests()]);$('companion-area').value=''}catch(error){message(error.message,true)}});
    $('companion-find')?.addEventListener('click',findMatches);
  });
})();
