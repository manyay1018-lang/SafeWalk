(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const moodColors = {Happy:'#d78d79',Calm:'#4f8b72',Okay:'#6f8790',Lonely:'#8a72a8',Anxious:'#c18455',Sad:'#7287ad',Stressed:'#bf715e',Overwhelmed:'#b96c75',Unsafe:'#9c4f4f'};
  const today = new Date();
  let month = new Date(today.getFullYear(), today.getMonth(), 1);
  const todayIso=`${today.getFullYear()}-${String(today.getMonth()+1).padStart(2,'0')}-${String(today.getDate()).padStart(2,'0')}`;
  let selectedDate = todayIso;
  const composer = $('mood')?.closest('.card');
  if (!composer || !$('journal-history')) return;

  const style = document.createElement('style');
  style.textContent = '.mood-calendar{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px;margin:14px 0}.mood-calendar-grid{display:grid;grid-template-columns:repeat(7,minmax(0,1fr));gap:5px}.mood-calendar-grid button{min-height:40px;border:1px solid var(--line);border-radius:9px;background:#fff;color:var(--ink)}.mood-calendar-grid button[aria-pressed=true]{outline:2px solid var(--green);background:var(--mint)}.mood-calendar-grid small{display:block;font-size:9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.mood-calendar-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px}.mood-calendar-head button{border:1px solid var(--line);background:#fff;border-radius:8px;padding:5px 10px}@media(max-width:520px){.mood-calendar-grid{gap:3px}.mood-calendar-grid button{min-height:36px;padding:2px;font-size:12px}.mood-calendar-grid small{font-size:8px}}';
  document.head.append(style);
  const calendar = document.createElement('section');
  calendar.className = 'mood-calendar'; calendar.setAttribute('aria-label','Monthly mood calendar');
  calendar.innerHTML = '<h2>Mood calendar</h2><div class="mood-calendar-head"><button type="button" id="calendar-prev" aria-label="Previous month">‹</button><strong id="calendar-month"></strong><button type="button" id="calendar-next" aria-label="Next month">›</button></div><div class="mood-calendar-grid" id="calendar-grid"></div><p id="calendar-selected" class="muted" aria-live="polite"></p><button type="button" class="button secondary" id="calendar-new-entry">Write an entry for this date</button>';
  $('journal-chart').before(calendar);
  const dateInput = document.createElement('div'); dateInput.className='field'; dateInput.innerHTML='<label for="journal-entry-date">Entry date</label><input id="journal-entry-date" type="date">';
  composer.insertBefore(dateInput, $('mood').closest('.field'));
  $('journal-entry-date').value = selectedDate;
  function ymd(y,m,d){return `${y}-${String(m+1).padStart(2,'0')}-${String(d).padStart(2,'0')}`;}
  function draw() {
    const year=month.getFullYear(), mon=month.getMonth(), grid=$('calendar-grid');
    $('calendar-month').textContent=month.toLocaleDateString(undefined,{month:'long',year:'numeric'}); grid.replaceChildren();
    ['M','T','W','T','F','S','S'].forEach(day=>{const el=document.createElement('strong');el.textContent=day;el.style.textAlign='center';grid.append(el)});
    const first=(new Date(year,mon,1).getDay()+6)%7, days=new Date(year,mon+1,0).getDate();
    for(let i=0;i<first;i++){const blank=document.createElement('span');grid.append(blank)}
    for(let d=1;d<=days;d++){
      const value=ymd(year,mon,d), entries=(journalEntries||[]).filter(e=>e.entry_date===value), b=document.createElement('button');
      b.type='button';b.textContent=String(d);b.setAttribute('aria-pressed',String(value===selectedDate));b.title=entries.length?entries.map(e=>e.mood).join(', '):value;
      if(entries.length){const marker=document.createElement('small');marker.textContent=entries.map(e=>e.mood).join(' · ');marker.style.color=moodColors[entries.at(-1).mood]||'var(--green)';b.append(marker)}
      b.onclick=()=>{selectedDate=value;$('journal-entry-date').value=value;$('calendar-selected').textContent=`Selected ${new Date(`${value}T12:00:00`).toLocaleDateString()}; ${entries.length} saved entr${entries.length===1?'y':'ies'}.`;draw()};grid.append(b);
    }
    $('calendar-selected').textContent=`Selected ${new Date(`${selectedDate}T12:00:00`).toLocaleDateString()}; ${(journalEntries||[]).filter(e=>e.entry_date===selectedDate).length} saved entr${(journalEntries||[]).filter(e=>e.entry_date===selectedDate).length===1?'y':'ies'}.`;
  }
  $('calendar-prev').onclick=()=>{month=new Date(month.getFullYear(),month.getMonth()-1,1);draw()};
  $('calendar-next').onclick=()=>{month=new Date(month.getFullYear(),month.getMonth()+1,1);draw()};
  $('journal-entry-date').onchange=()=>{if($('journal-entry-date').value){selectedDate=$('journal-entry-date').value;const [y,m]=selectedDate.split('-').map(Number);month=new Date(y,m-1,1);draw()}};
  $('calendar-new-entry').onclick=()=>{clearJournalComposer();selectedDate=selectedDate||todayIso;$('journal-entry-date').value=selectedDate;showPage('wellbeing');msg('mood-msg',`Writing a private entry for ${selectedDate}.`)};
  $('journal-new-entry').addEventListener('click',()=>{selectedDate=$('journal-entry-date').value||todayIso;$('journal-entry-date').value=selectedDate;});
  $('mood-save').onclick=async()=>{
    if(!user){msg('mood-msg','Sign in before saving a private journal entry.',true);return}
    if(!$('journal-consent').checked){msg('mood-msg','Confirm consent before saving this private entry.',true);return}
    if(!$('mood').value){msg('mood-msg','Choose a mood before saving.',true);return}
    const body={mood:$('mood').value,entry_date:$('journal-entry-date').value||selectedDate,text:$('crisis-text').value,tags:currentJournalTags(),consent_confirmed:true};
    try{const path=journalEditingId?`/api/wellness/journal/${encodeURIComponent(journalEditingId)}`:'/api/wellness/journal';await api(path,{method:journalEditingId?'PUT':'POST',body:JSON.stringify(body)});clearJournalComposer();selectedDate=body.entry_date;const [y,m]=selectedDate.split('-').map(Number);month=new Date(y,m-1,1);$('journal-filter-from').value='';$('journal-filter-to').value='';$('journal-filter-mood').value='';showPage('journal');await loadJournal();draw();msg('journal-status','Your encrypted private journal entry was saved.')}
    catch(e){msg('mood-msg',e.message,true)}
  };
  const originalRender=renderJournal;
  const originalLoad=loadJournal;
  const originalEdit=editJournalEntry;
  editJournalEntry=function(id){originalEdit(id);const entry=(journalEntries||[]).find(row=>row.id===id);if(entry){selectedDate=entry.entry_date||String(entry.created_at).slice(0,10);const [y,m]=selectedDate.split('-').map(Number);month=new Date(y,m-1,1);$('journal-entry-date').value=selectedDate;draw()}};
  renderJournalChart=function(entries){
    const root=$('journal-chart');root.replaceChildren();const title=document.createElement('h2');title.textContent='Mood history';root.append(title);
    const explanation=document.createElement('p');explanation.className='muted';explanation.textContent='Self-reported check-ins by entry date. This view describes saved entries and does not diagnose or predict a condition.';root.append(explanation);
    if(!entries.length){const empty=document.createElement('p');empty.textContent='No check-ins match these filters yet.';root.append(empty);return}
    const groups=new Map();for(const entry of entries){const day=entry.entry_date||String(entry.created_at).slice(0,10);if(!groups.has(day))groups.set(day,[]);groups.get(day).push(entry)}
    for(const [day,items] of [...groups].sort(([a],[b])=>a.localeCompare(b)).slice(-30)){const row=document.createElement('div');row.className='journal-chart-day';const label=document.createElement('strong');label.textContent=new Date(`${day}T12:00:00`).toLocaleDateString();const dots=document.createElement('div');dots.className='journal-chart-dots';for(const entry of items){const dot=document.createElement('span');dot.className='journal-mood-dot';dot.style.backgroundColor=moodColors[entry.mood]||'#6f8790';dot.title=`${entry.mood} · ${new Date(entry.created_at).toLocaleTimeString()}`;dot.setAttribute('aria-label',entry.mood);dots.append(dot)}row.append(label,dots);root.append(row)}
  };
  loadJournal=async()=>{await originalLoad();draw()};
  window.renderWellnessCalendar=draw;
  draw();
  // renderJournal remains the trusted renderer for private text and CRUD actions.
  void originalRender;
})();
