(() => {
  const QUEUE_KEY='safewalk_offline_report_queue';
  const SESSION_KEY='safewalk_offline_report_key';
  const LIMIT=20;
  const base64=bytes=>btoa(String.fromCharCode(...new Uint8Array(bytes)));
  const bytes=value=>Uint8Array.from(atob(value),char=>char.charCodeAt(0));
  function create(storage=globalThis.sessionStorage,cryptoApi=globalThis.crypto){
    async function key(){
      let raw=storage.getItem(SESSION_KEY);
      if(!raw){const random=cryptoApi.getRandomValues(new Uint8Array(32));raw=base64(random);storage.setItem(SESSION_KEY,raw)}
      return cryptoApi.subtle.importKey('raw',bytes(raw),{name:'AES-GCM'},false,['encrypt','decrypt']);
    }
    async function read(){
      const records=JSON.parse(storage.getItem(QUEUE_KEY)||'[]');
      const cryptKey=await key(),out=[];
      for(const item of records){
        try{
          const plain=await cryptoApi.subtle.decrypt({name:'AES-GCM',iv:bytes(item.iv)},cryptKey,bytes(item.ciphertext));
          out.push({record:item,body:JSON.parse(new TextDecoder().decode(plain))});
        }catch{throw new Error('Queued reports could not be decrypted in this browser session; they were kept queued and not sent.')}
      }
      return out;
    }
    return {
      async enqueue(body){
        if(body.observation_kind!=='environmental')throw new Error('Private safety reports are not queued offline.');
        const rows=JSON.parse(storage.getItem(QUEUE_KEY)||'[]');
        if(rows.length>=LIMIT)throw new Error('Offline report queue is full. Reconnect to submit queued reports.');
        const cryptKey=await key(),iv=cryptoApi.getRandomValues(new Uint8Array(12));
        const ciphertext=await cryptoApi.subtle.encrypt({name:'AES-GCM',iv},cryptKey,new TextEncoder().encode(JSON.stringify(body)));
        rows.push({iv:base64(iv),ciphertext:base64(ciphertext),queued_at:new Date().toISOString()});
        storage.setItem(QUEUE_KEY,JSON.stringify(rows));
        return rows.length;
      },
      async count(){return JSON.parse(storage.getItem(QUEUE_KEY)||'[]').length},
      async flush(send){
        const rows=await read(),remaining=[];let sent=0;
        for(const item of rows){
          try{await send(item.body);sent++}catch{remaining.push(item.record)}
        }
        storage.setItem(QUEUE_KEY,JSON.stringify(remaining));
        if(!remaining.length)storage.removeItem(SESSION_KEY);
        return {sent,remaining:remaining.length};
      },
      clear(){storage.removeItem(QUEUE_KEY);storage.removeItem(SESSION_KEY)}
    };
  }
  globalThis.SafeWalkOfflineReports={create};
  if(typeof module!=='undefined'&&module.exports)module.exports={create};
})();
