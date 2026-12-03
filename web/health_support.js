(() => {
  document.addEventListener('DOMContentLoaded',()=>{
    const tools=document.getElementById('health-tools');
    if(tools){
      const reminder=document.createElement('div');
      reminder.className='item';
      reminder.innerHTML='<label><input type="checkbox" id="cycle-reminder"> Show an approximate in-app period reminder when I open this page</label><div id="cycle-reminder-msg" aria-live="polite"></div>';
      tools.prepend(reminder);
      const checkbox=document.getElementById('cycle-reminder');
      const output=document.getElementById('cycle-reminder-msg');
      checkbox.checked=sessionStorage.getItem('safewalk_cycle_reminder')==='1';
      const refreshReminder=async()=>{
        if(!checkbox.checked){output.textContent='';return}
        try{
          const response=await fetch('/api/private-records?limit=200',{credentials:'same-origin'});
          if(!response.ok)throw new Error('Sign in and enable private health records to use this reminder.');
          const records=await response.json();
          const period=records.find(item=>item.record_type==='period');
          if(!period){output.textContent='Save a period record to enable this in-app estimate.';return}
          const due=new Date(period.data.last_period_start);
          due.setDate(due.getDate()+Number(period.data.cycle_days));
          const today=new Date();today.setHours(0,0,0,0);
          const days=Math.round((due-today)/86400000);
          output.textContent=Math.abs(days)<=3?'Your approximate period window is around now. This estimate may be wrong.':days>3?'Your approximate next period window is in about '+days+' day(s).':'Your predicted date has passed; update your period record if useful.';
        }catch(error){output.textContent=error.message}
      };
      checkbox.addEventListener('change',()=>{sessionStorage.setItem('safewalk_cycle_reminder',checkbox.checked?'1':'0');refreshReminder()});
      document.querySelector('[data-page="health"]')?.addEventListener('click',refreshReminder);
      document.querySelector('[onclick="showPage(\'health\')"]')?.addEventListener('click',refreshReminder);
      const symptomReminder=document.createElement('div');
      symptomReminder.className='item';
      symptomReminder.innerHTML='<label><input type="checkbox" id="symptom-reminder"> Remind me to check in when I open this page</label><div id="symptom-reminder-msg" aria-live="polite"></div>';
      reminder.after(symptomReminder);
      const symptomToggle=document.getElementById('symptom-reminder');
      const symptomOutput=document.getElementById('symptom-reminder-msg');
      const refreshSymptomReminder=()=>{
        symptomToggle.checked=sessionStorage.getItem('safewalk_symptom_reminder')==='1';
        if(!symptomToggle.checked){symptomOutput.textContent='';return}
        const today=new Date().toISOString().slice(0,10);
        const already=sessionStorage.getItem('safewalk_symptom_reminder_shown')===today;
        symptomOutput.textContent=already?'Check-in reminder shown today.':'Optional reminder: take a moment for a wellbeing or symptom check-in if you want. Nothing is saved unless you choose to save it. No notification runs when the app is closed.';
        sessionStorage.setItem('safewalk_symptom_reminder_shown',today);
      };
      symptomToggle.addEventListener('change',()=>{sessionStorage.setItem('safewalk_symptom_reminder',symptomToggle.checked?'1':'0');refreshSymptomReminder()});
      document.querySelector('[onclick="showPage(\'health\')"]')?.addEventListener('click',refreshSymptomReminder);
    }
    const button=document.getElementById('health-support-btn');
    const topic=document.getElementById('health-topic');
    const output=document.getElementById('health-support-result');
    if(!button||!topic||!output)return;
    button.addEventListener('click',async()=>{
      output.textContent='Loading information…';
      try{
        const response=await fetch('/api/health/support',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({topic:topic.value})});
        const data=await response.json();
        if(!response.ok)throw new Error(data.detail||'Information is unavailable.');
        output.textContent=data.message+' Sources: '+data.sources.map(source=>source.name+' ('+source.url+')').join('; ');
      }catch(error){output.textContent=error.message}
    });
  });
})();
