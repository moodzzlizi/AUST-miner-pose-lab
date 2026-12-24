import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
const EDGE='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const PORT=9223, PROFILE='D:/kuangshan/miner_system/runtime/edge_qa_profile', OUT='D:/kuangshan/miner_system/runtime/qa';
fs.mkdirSync(OUT,{recursive:true});
try { fs.rmSync(PROFILE,{recursive:true,force:true}); } catch(e) {}
const child=spawn(EDGE,['--headless=new','--disable-gpu','--hide-scrollbars','--no-first-run','--no-default-browser-check','--disable-extensions','--disable-background-networking','--mute-audio','--remote-debugging-port='+PORT,'--remote-allow-origins=*','--user-data-dir='+PROFILE,'--window-size=1440,1000','about:blank'],{stdio:'ignore'});
child.on('error', (e)=>console.error('SPAWN_ERROR',e));
let targets=null; for(let i=0;i<80;i++){ try{ let r=await fetch('http://127.0.0.1:'+PORT+'/json/list'); if(r.ok){ targets=await r.json(); break; } }catch(e){} await delay(250); }
if(!targets) throw new Error('CDP_not_ready');
const target=targets.find(t=>t.type==='page'); if(!target) throw new Error('no_page_target '+JSON.stringify(targets));
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((res,rej)=>{ws.onopen=res;ws.onerror=rej;});
let seq=0; const pending=new Map(); let events=[]; ws.onmessage=(ev)=>{ let m=JSON.parse(ev.data); if(m.id){let p=pending.get(m.id); if(p){pending.delete(m.id); m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);}} else {events.push(m);} };
function send(method,params={}){ return new Promise((resolve,reject)=>{let id=++seq; pending.set(id,{resolve,reject}); ws.send(JSON.stringify({id,method,params}));}); }
let consoleErrors=[]; let knownEvents=0;
function drainEvents(){ while(knownEvents<events.length){ let e=events[knownEvents++]; if(e.method==='Runtime.exceptionThrown') consoleErrors.push('EXCEPTION '+JSON.stringify(e.params.exceptionDetails).slice(0,1000)); if(e.method==='Runtime.consoleAPICalled' && e.params.type==='error') consoleErrors.push('CONSOLE '+JSON.stringify(e.params.args).slice(0,600)); if(e.method==='Log.entryAdded' && ['error','warning'].includes(e.params.entry.level)) consoleErrors.push('LOG '+e.params.entry.level+' '+e.params.entry.text.slice(0,500)); } }
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable'); await send('Page.navigate',{url:'http://127.0.0.1:8000/'});
async function ev(expression,awaitPromise=true){ let r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise,userGesture:true}); if(r.exceptionDetails) throw new Error('EVAL '+JSON.stringify(r.exceptionDetails).slice(0,1200)); return r.result.value; }
for(let i=0;i<120;i++){ try{ let r=await ev('document.readyState'); if(r==='complete') break; }catch(e){} await delay(200); }
for(let i=0;i<120;i++){ let ok=await ev("document.getElementById('healthChip').className.includes('chip-ok') && document.getElementById('modelSnapshot').innerText.includes('CV')"); if(ok) break; await delay(200); }
console.log('HOME', await ev('JSON.stringify({title:document.title,w:innerWidth,h:innerHeight,health:document.getElementById("healthChip").innerText,accept:document.getElementById("fileInput").accept,cardLen:document.getElementById("modelSnapshot").innerText.length})'));
let shot=await send('Page.captureScreenshot',{format:'png'}); fs.writeFileSync(path.join(OUT,'frontend_home.png'),Buffer.from(shot.data,'base64'));
const manifest=JSON.parse(fs.readFileSync('D:/kuangshan/demo_samples/manifest.json','utf8'));
const photo=manifest.photos.find(x=>x.id==='photo_12'), video=manifest.videos.find(x=>x.id==='video_10');
function injectFile(abs, name, type){ const b64=fs.readFileSync(abs).toString('base64'); const expr='(async()=>{const s='+JSON.stringify(b64)+'; const bin=atob(s); const u=new Uint8Array(bin.length); for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i); const f=new File([u],'+JSON.stringify(name)+',{type:'+JSON.stringify(type)+'}); const dt=new DataTransfer(); dt.items.add(f); const inp=document.getElementById("fileInput"); inp.files=dt.files; inp.dispatchEvent(new Event("change",{bubbles:true})); return {chosen:document.getElementById("fileChosen").textContent,btn:document.getElementById("analyzeBtn").disabled}; })()'; return ev(expr); }
console.log('PHOTO_INJECT',await injectFile(path.join('D:/kuangshan/demo_samples',photo.file),path.basename(photo.file),'image/jpeg'));
await ev('document.getElementById("analyzeBtn").click()');
let pstate=''; for(let i=0;i<240;i++){ pstate=await ev('JSON.stringify({busy:state.busy,has:!document.getElementById("resultArea").hidden,err:document.getElementById("errorBox").innerText.slice(0,300),img:!!document.querySelector("#photoCanvas")&&document.querySelector("#photoCanvas").width})'); let o=JSON.parse(pstate); if(o.has&&!o.busy&&o.img) break; await delay(500); }
console.log('PHOTO_STATE',pstate);
console.log('PHOTO_DOM',await ev('JSON.stringify({title:document.querySelector(".result-title-wrap h2")?.innerText,persons:document.querySelectorAll(".person-option").length,summary:document.querySelector(".summary-grid")?.innerText.slice(0,700),canvas:[document.querySelector("#photoCanvas").width,document.querySelector("#photoCanvas").height],detail:document.querySelector("#detailPanel")?.innerText.slice(0,600)})'));
await ev('document.documentElement.style.scrollBehavior="auto"; document.getElementById("resultArea").scrollIntoView({block:"start"}); window.scrollBy(0,-70);'); await delay(500);
shot=await send('Page.captureScreenshot',{format:'png'}); fs.writeFileSync(path.join(OUT,'frontend_photo_result.png'),Buffer.from(shot.data,'base64'));
let click2=await ev('(()=>{const a=document.querySelectorAll(".person-option"); if(a.length>1){a[1].click(); return document.querySelector("#detailPanel").innerText.slice(0,500);} return "one person";})()'); console.log('PHOTO_PERSON2',click2);
await ev('document.getElementById("modeVideo").click()'); await delay(300);
console.log('VIDEO_MODE',await ev('JSON.stringify({accept:document.getElementById("fileInput").accept,title:document.getElementById("uploadTitle").innerText,chip:document.getElementById("uploadModelChip").innerText,shown:!document.getElementById("resultArea").hidden})'));
console.log('VIDEO_INJECT',await injectFile(path.join('D:/kuangshan/demo_samples',video.file),path.basename(video.file),'video/mp4'));
await ev('document.getElementById("analyzeBtn").click()');
let vstate=''; for(let i=0;i<360;i++){ vstate=await ev('JSON.stringify({busy:state.busy,has:!document.getElementById("resultArea").hidden,err:document.getElementById("errorBox").innerText.slice(0,300),wins:document.querySelectorAll(".window-item").length,canvasW:document.querySelector("#videoCanvas")?.width||0})'); let o=JSON.parse(vstate); if(o.has&&!o.busy&&o.wins>0) break; await delay(500); }
console.log('VIDEO_STATE',vstate);
console.log('VIDEO_DOM',await ev('JSON.stringify({summary:document.querySelector(".summary-grid")?.innerText.slice(0,700),wins:document.querySelectorAll(".window-item").length,active:document.querySelectorAll(".window-item.is-active").length,detail:document.querySelector("#detailPanel")?.innerText.slice(0,550),canvas:[document.querySelector("#videoCanvas").width,document.querySelector("#videoCanvas").height],video:[document.querySelector("#videoPlayer").videoWidth,document.querySelector("#videoPlayer").videoHeight]})'));
await ev('document.documentElement.style.scrollBehavior="auto"; document.getElementById("resultArea").scrollIntoView({block:"start"}); window.scrollBy(0,-70);'); await delay(500);
shot=await send('Page.captureScreenshot',{format:'png'}); fs.writeFileSync(path.join(OUT,'frontend_video_result.png'),Buffer.from(shot.data,'base64'));
console.log('VIDEO_CLICK',await ev('(()=>{const w=document.querySelectorAll(".window-item"); w[0].click(); return JSON.stringify({active:document.querySelectorAll(".window-item.is-active").length,detail:document.querySelector(".window-detail")?.innerText.slice(0,350)});})()'));
drainEvents(); console.log('ERRORS_COUNT',consoleErrors.length); console.log('ERRORS',consoleErrors.slice(0,20).join(' ||| '));
console.log('PAGE_METRICS',await ev('JSON.stringify({w:document.documentElement.scrollWidth,h:document.documentElement.scrollHeight,overflow:document.documentElement.scrollWidth>innerWidth+2})'));
await send('Browser.close').catch(()=>{}); ws.close(); await delay(500); try{child.kill();}catch(e){} process.exit(0);