'use strict';
const el=id=>document.getElementById(id);let token='',selected=null,selectedEvent=null,events=[],query='',status={},handled=new Set(),recording=false,connected=false,displayBusy=false;
async function api(path,options){const r=await fetch(path,{signal:AbortSignal.timeout(5000),...options});const data=await r.json();if(!r.ok)throw Error(data.error||'Request failed');return data;}
function message(s){el('message').textContent=s;}
function relativeTime(timestamp){
  const seconds=Math.max(0,Math.floor((Date.now()-Date.parse(timestamp))/1000));
  if(!Number.isFinite(seconds))return '';
  return seconds<60?`${seconds}s ago`:seconds<3600?`${Math.floor(seconds/60)}m ago`:`${Math.floor(seconds/3600)}h ago`;
}
function displayConnection(){
  const label=!connected?'DISCONNECTED':status.paused?'PAUSED':status.frame_age_s==null?'WAITING FOR VIDEO':status.frame_age_s>2?'VIDEO STALE':!status.stable?'MOVING / SETTLING':status.demo?'SIMULATED VIDEO':'LIVE VIDEO';
  el('live').textContent=label;
  el('live').dataset.state=!connected?'error':label==='LIVE VIDEO'?'live':'warning';
  el('live').title='Video delivery status. Sound-source confidence is shown separately in the acoustic viewer and event evidence.';
}
function displayRig(){
  const position=status.rig?.array_origin_camera_m;
  if(!Array.isArray(position)||position.length!==3||!position.every(Number.isFinite))return;
  const vertical=Math.round(Math.abs(position[1])*1000);
  const relation=vertical===0?'level with':`${vertical} mm ${position[1]<0?'above':'below'}`;
  el('rig-setup').textContent=`Configured mic centre: ${relation} the camera lens. Check against the holder; C in the camera window adjusts horizontal angle only.`;
  el('rig-setup').title=`Configured right / down / forward offset: ${position.map(v=>Math.round(v*1000)).join(' / ')} mm. This does not verify physical calibration.`;
}
function fitVideo(width,height){
  if(Number.isFinite(width)&&Number.isFinite(height)&&width>0&&height>0)
    el('video-shell').style.aspectRatio=`${width} / ${height}`;
}

async function action(action,id,text){try{const r=await api('/api/action',{method:'POST',headers:{'Content-Type':'application/json','X-SoundScope-Token':token},body:JSON.stringify({action,id,text})});message('Request queued. No automatic follow-up calls.');return r;}catch(e){message(e.message);}}
function renderEvents(){el('events').replaceChildren();el('count').textContent=`${events.length} events`;if(!events.length){const p=document.createElement('p');p.className='hint';p.textContent=query?'No matching events. Try a sound description, left/right, or “last five minutes”.':'Waiting for a completed sound event. Short sounds finish after a quiet gap; continuous sounds are saved in bounded segments.';el('events').append(p);}
for(const ev of events){const b=document.createElement('button');b.className='event'+(ev.id===selected?' selected':'');const t=document.createElement('time');t.textContent=new Date(ev.timestamp).toLocaleTimeString()+' · '+relativeTime(ev.timestamp);t.dateTime=ev.timestamp;const h=document.createElement('strong');h.textContent=ev.label||'Unidentified sound';const q=document.createElement('span');q.className='quality';q.textContent=(ev.synthetic?'SYNTHETIC · ':'')+(ev.quality||'unknown').toUpperCase();const p=document.createElement('p');p.textContent=ev.phrase||ev.acoustic_description||'Sound event';b.append(t,h,q,p);b.onclick=()=>showEvent(ev,true);el('events').append(b);}}
function showEvent(ev,reveal=false){selected=ev.id;selectedEvent=ev;el('snapshot').dataset.event='';el('detail').hidden=false;el('detail-title').textContent=ev.label||'Event evidence';el('phrase').textContent=ev.phrase||ev.acoustic_description;el('robot-result').textContent='';const fields={'Direction':`${ev.bearing_deg==null?'unavailable':Math.abs(Number(ev.bearing_deg)).toFixed(1)+'° '+(ev.bearing_deg<0?'left':'right')}; ${ev.elevation_deg==null?'elevation unavailable':Number(ev.elevation_deg).toFixed(1)+'° elevation'}`,'Surface range':ev.range_m==null?'Unavailable':`${ev.range_m.toFixed(2)} m · candidate only`,'Input level':ev.level_dbfs==null?'Unavailable':`${ev.level_dbfs.toFixed(1)} dBFS · uncalibrated`,'Signal / noise':ev.snr_db==null?'Unavailable':`${ev.snr_db.toFixed(1)} dB`,'Direction quality':ev.quality_reason||ev.quality||'unknown','Sound label':ev.label_source||'unknown','Emitting object':'Unverified'};el('measurements').replaceChildren();for(const [k,v] of Object.entries(fields)){const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;el('measurements').append(dt,dd);}updateButtons();renderEvents();if(reveal)el('detail').scrollIntoView({behavior:'smooth',block:'start'});}
function updateButtons(){
for(const id of ['palette','opacity','heatmap-toggle'])el(id).disabled=!connected;
if(status.display&&!displayBusy&&document.activeElement!==el('opacity')){el('palette').value=status.display.heatmap_palette;el('opacity').value=Math.round(status.display.heatmap_opacity*100);el('opacity-value').value=el('opacity').value+'%';el('heatmap-toggle').checked=status.display.heatmap;}

const exhausted=status.meta?.remaining===0;const off=!connected||!status.meta?.enabled||exhausted,busy=(status.jobs||[]).some(j=>['queued','running'].includes(j.state)),media=(status.media_available||{})[selected]||{},ev=events.find(e=>e.id===selected)||selectedEvent;
const blockedReason=!connected?'Reconnect the local app first.':!status.meta?.enabled?'Meta is off; local listening, display controls and history search still work.':exhausted?'The manual Meta call allowance is used up. Local listening and search still work.':busy?'Wait for the current request to finish.':recording?'Recording a voice search.':'';
for(const id of ['voice','interpret']){el(id).disabled=off||busy||recording;el(id).title=blockedReason;}
el('voice').textContent=recording?'Listening…':'Speak a search · 1 call';
el('preview').disabled=!connected||!selected;

el('sound').disabled=off||busy||!media.audio;el('context').disabled=off||busy||!media.image;el('segment').disabled=off||busy||!media.image||ev?.pixel==null;
el('sound').title=blockedReason||(media.audio?'':'No retained audio clip');el('context').title=blockedReason||(media.image?'':'No matched camera snapshot');el('segment').title=blockedReason||(media.image&&ev?.pixel!=null?'':'Requires a matched camera snapshot and acoustic/depth candidate');
if(selected&&ev){const image=el('snapshot');image.hidden=!media.image;if(media.image){if(image.dataset.event!==selected){image.dataset.event=selected;image.src='/event.jpg?id='+encodeURIComponent(selected)+'&v='+Date.now();}el('snapshot-note').textContent='Frozen event snapshot. A SAM outline describes a visible region, not a confirmed sound source.';}else{image.dataset.event='';image.removeAttribute('src');el('snapshot-note').textContent=ev.pairing_status==='audio_only'?'Audio/direction only. '+ev.pairing_reason+' Nearby-object and SAM actions are unavailable.':'Snapshot expired from RAM; event metadata remains in history.';}}
}
async function refresh(){try{status=await api('/api/status');const reconnected=!connected&&el('live').textContent==='DISCONNECTED';connected=true;if(reconnected)message('Reconnected to the local app.');token=status.token;el('mode').textContent=status.demo?'SYNTHETIC DEMO':status.mode==='wrist'?'WRIST RIG':'STANDALONE';const m=status.meta;el('credits').textContent=m.enabled?`Meta ${m.calls_used}/${m.max_calls} calls · ${m.remaining} left`:'Meta OFF · zero API calls';el('credits').title=m.enabled?`${m.remaining} requests remain in this allowance. Each model button attempts at most one call.`:'Meta is disabled. Live localization, heatmaps and local search use no API credits.';el('rig').textContent=status.mode==='wrist'?'Rigid sensor pair · robot preview only':'Standalone · no motion commands';displayConnection();displayRig();events=await api(query?'/api/search?q='+encodeURIComponent(query):'/api/events');renderEvents();el('jobs').replaceChildren();for(const j of status.jobs||[]){const d=document.createElement('div');d.className='job';d.textContent=`${j.action}: ${j.state}${j.error?' — '+j.error:''}`;el('jobs').append(d);if(j.state==='done'&&!handled.has(j.id)){handled.add(j.id);if(j.result?.transcript){el('query').value=j.result.transcript;query=j.result.transcript;message('Transcribed. Searching locally; robot remains still.');}else if(j.action==='interpret'){query=j.result.query||el('query').value;el('query').value=query;message('Interpreted search. Robot commands are not executed from this dashboard.');}if(selected){const ev=events.find(e=>e.id===selected);if(ev)showEvent(ev);}}}updateButtons();}catch(e){connected=false;displayConnection();updateButtons();message('Dashboard disconnected. The last image is frozen. Restart the local app to reconnect.');}finally{setTimeout(refresh,1200);}}
let lastFrameUrl=null;
async function refreshImage(){
  let nextUrl=null,delay=160;
  try{
    const response=await fetch('/frame.jpg?t='+Date.now(),{signal:AbortSignal.timeout(2000)});
    if(!response.ok)throw Error('No frame');
    nextUrl=URL.createObjectURL(await response.blob());
    const probe=new Image();probe.src=nextUrl;await probe.decode();
    fitVideo(probe.naturalWidth,probe.naturalHeight);el('feed').src=nextUrl;el('feed').hidden=false;el('empty').hidden=true;
    if(lastFrameUrl)URL.revokeObjectURL(lastFrameUrl);
    lastFrameUrl=nextUrl;nextUrl=null;
  }catch(e){
    delay=1000;
    if(!lastFrameUrl){el('feed').hidden=true;el('empty').hidden=false;el('empty').textContent='Waiting for a camera frame. Check that the local app is running and the camera is connected.';}
  }finally{if(nextUrl)URL.revokeObjectURL(nextUrl);setTimeout(refreshImage,delay);}
}
el('snapshot').onerror=()=>{el('snapshot').hidden=true;el('snapshot-note').textContent='Snapshot unavailable; event metadata remains in history.';};
el('searchform').onsubmit=e=>{e.preventDefault();query=el('query').value;message('Local concept search — no Meta credits used.');};el('clear').onclick=()=>{query='';el('query').value='';};el('close').onclick=()=>{el('detail').hidden=true;selected=null;};el('interpret').onclick=()=>action('interpret',null,el('query').value);for(const id of ['sound','context','segment'])el(id).onclick=()=>action(id,selected);el('preview').onclick=async()=>{try{el('robot-result').textContent=JSON.stringify(await api('/api/preview?id='+encodeURIComponent(selected)),null,2);}catch(e){message(e.message);}};
function encodeWav(samples){const b=new ArrayBuffer(44+samples.length*2),v=new DataView(b);const str=(o,s)=>{for(let i=0;i<s.length;i++)v.setUint8(o+i,s.charCodeAt(i));};str(0,'RIFF');v.setUint32(4,b.byteLength-8,true);str(8,'WAVE');str(12,'fmt ');v.setUint32(16,16,true);v.setUint16(20,1,true);v.setUint16(22,1,true);v.setUint32(24,16000,true);v.setUint32(28,32000,true);v.setUint16(32,2,true);v.setUint16(34,16,true);str(36,'data');v.setUint32(40,samples.length*2,true);samples.forEach((s,i)=>v.setInt16(44+i*2,Math.max(-1,Math.min(1,s))*32767,true));return b;}
el('voice').onclick=async()=>{let stream,ctx,processor;try{recording=true;updateButtons();stream=await navigator.mediaDevices.getUserMedia({audio:true});ctx=new AudioContext();await ctx.resume();const src=ctx.createMediaStreamSource(stream);processor=ctx.createScriptProcessor(4096,1,1);const chunks=[];processor.onaudioprocess=e=>chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));src.connect(processor);const silent=ctx.createGain();silent.gain.value=0;processor.connect(silent);silent.connect(ctx.destination);message('Listening for 5 seconds…');await new Promise(r=>setTimeout(r,5000));processor.disconnect();stream.getTracks().forEach(t=>t.stop());const n=chunks.reduce((s,c)=>s+c.length,0);if(!n)throw Error('No microphone samples');const mono=new Float32Array(n);let offset=0;for(const c of chunks){mono.set(c,offset);offset+=c.length;}const offline=new OfflineAudioContext(1,Math.ceil(n*16000/ctx.sampleRate),16000),buffer=offline.createBuffer(1,n,ctx.sampleRate);buffer.copyToChannel(mono,0);const source=offline.createBufferSource();source.buffer=buffer;source.connect(offline.destination);source.start();const rendered=await offline.startRendering();await api('/api/voice',{method:'POST',headers:{'Content-Type':'audio/wav','X-SoundScope-Token':token},body:encodeWav(rendered.getChannelData(0))});message('Transcribing with Muse Voice. One call; local search follows.');}catch(e){message(e.message);}finally{processor?.disconnect();stream?.getTracks().forEach(t=>t.stop());await ctx?.close();recording=false;updateButtons();}};
refresh();refreshImage();

async function applyDisplay(){
  displayBusy=true;
  try{status.display=await api('/api/display',{method:'POST',headers:{'Content-Type':'application/json','X-SoundScope-Token':token},body:JSON.stringify({heatmap:el('heatmap-toggle').checked,heatmap_palette:el('palette').value,heatmap_opacity:Number(el('opacity').value)/100})});}
  catch(e){message(e.message);}finally{displayBusy=false;}
}
el('palette').onchange=applyDisplay;el('heatmap-toggle').onchange=applyDisplay;
el('opacity').oninput=()=>{el('opacity-value').value=el('opacity').value+'%';};
el('opacity').onchange=applyDisplay;

el('large-view').onclick=()=>{
  const expanded=document.body.classList.toggle('large-view');
  el('large-view').setAttribute('aria-pressed',String(expanded));
  el('large-view').textContent=expanded?'Show timeline':'Large view';
};
