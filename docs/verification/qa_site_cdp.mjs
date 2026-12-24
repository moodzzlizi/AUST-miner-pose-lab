
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
const EDGE='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const PORT=9224, PROFILE='D:/kuangshan/miner_system/runtime/edge_site_qa_profile', OUT='D:/kuangshan/miner_system/runtime/qa';
fs.mkdirSync(OUT,{recursive:true});
try { fs.rmSync(PROFILE,{recursive:true,force:true}); } catch(e) {}
const child=spawn(EDGE,['--headless=new','--disable-gpu','--hide-scrollbars','--no-first-run','--no-default-browser-check','--disable-extensions','--disable-background-networking','--mute-audio','--remote-debugging-port='+PORT,'--remote-allow-origins=*','--user-data-dir='+PROFILE,'--window-size=1440,1000','about:blank'],{stdio:'ignore'});
let targets=null; for(let i=0;i<80;i++){ try{ let r=await fetch('http://127.0.0.1:'+PORT+'/json/list'); if(r.ok){ targets=await r.json(); break; } }catch(e){} await delay(250); }
if(!targets) throw new Error('CDP_not_ready');
const target=targets.find(t=>t.type==='page'); if(!target) throw new Error('no_page_target');
const ws=new WebSocket(target.webSocketDebuggerUrl);
await new Promise((res,rej)=>{ws.onopen=res;ws.onerror=rej;});
let seq=0; const pending=new Map(); let events=[]; ws.onmessage=(ev)=>{ let m=JSON.parse(ev.data); if(m.id){let p=pending.get(m.id); if(p){pending.delete(m.id); m.error?p.reject(new Error(JSON.stringify(m.error))):p.resolve(m.result);}} else {events.push(m);} };
function send(method,params={}){ return new Promise((resolve,reject)=>{let id=++seq; pending.set(id,{resolve,reject}); ws.send(JSON.stringify({id,method,params}));}); }
let consoleErrors=[]; let knownEvents=0;
function drainEvents(){ while(knownEvents<events.length){ let e=events[knownEvents++]; if(e.method==='Runtime.exceptionThrown') consoleErrors.push('EXCEPTION '+JSON.stringify(e.params.exceptionDetails).slice(0,1000)); if(e.method==='Runtime.consoleAPICalled' && e.params.type==='error') consoleErrors.push('CONSOLE '+JSON.stringify(e.params.args).slice(0,600)); if(e.method==='Log.entryAdded' && ['error'].includes(e.params.entry.level)) consoleErrors.push('LOG '+e.params.entry.text.slice(0,500)); } }
await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
try { await send('Browser.grantPermissions',{origin:'http://127.0.0.1:8000',permissions:['clipboardReadWrite','clipboardSanitizedWrite']}); console.log('CLIPBOARD_PERMISSION granted'); } catch(e) { console.log('CLIPBOARD_PERMISSION error',e.message); }
await send('Page.navigate',{url:'http://127.0.0.1:8000/'});
async function ev(expression,awaitPromise=true){ let r=await send('Runtime.evaluate',{expression,returnByValue:true,awaitPromise,userGesture:true}); if(r.exceptionDetails) throw new Error('EVAL '+JSON.stringify(r.exceptionDetails).slice(0,1200)); return r.result.value; }
for(let i=0;i<120;i++){ try{ let r=await ev('document.readyState'); if(r==='complete') break; }catch(e){} await delay(200); }
for(let i=0;i<120;i++){ let ok=await ev('document.getElementById("healthChip").className.includes("chip-ok") && document.getElementById("modelSnapshot").innerText.includes("CV")'); if(ok) break; await delay(200); }
await delay(400);
const checks=[]; function check(name,ok,detail=''){checks.push({name,ok:!!ok,detail:String(detail).slice(0,1200)}); console.log((ok?'PASS ':'FAIL ')+name+(detail?' :: '+String(detail).slice(0,500):''));}
async function snap(name){ let sc=await send('Page.captureScreenshot',{format:'png'}); fs.writeFileSync(path.join(OUT,name),Buffer.from(sc.data,'base64')); }
async function waitFor(expr,ms=9000){ let end=Date.now()+ms; while(Date.now()<end){ try{ if(await ev(expr)) return true; }catch(e){} await delay(120); } return false; }

let initial=JSON.parse(await ev('(()=>{const q=s=>document.querySelector(s); const links=[...document.querySelectorAll(".top-link")]; const s=q("#devlogScroller"); return JSON.stringify({title:document.title,nav:links.map(a=>a.textContent.trim()),navTargets:links.every(a=>{const h=a.getAttribute("href")||""; return h.startsWith("http") ? h==="https://github.com/moodzzlizi/AUST-miner-pose-lab" : !!document.querySelector(h)}), githubTop:links.find(a=>a.textContent.trim()==="GitHub 链接")?.href||null,railCount:document.querySelectorAll(".section-rail a").length,devlogScrollable:s.scrollHeight>s.clientHeight+500,initialNode:q(".devlog-node.is-active")?.dataset.chapter,progress:q("#devlogProgress")?.textContent.trim(),docVisible:[...document.querySelectorAll(".doc-pane")].filter(p=>!p.hidden).map(p=>p.dataset.docPane),pageHeight:document.documentElement.scrollHeight,overflow:document.documentElement.scrollWidth>innerWidth+2})})()'));
console.log('INITIAL',JSON.stringify(initial));
check('top nav has five menu items',JSON.stringify(initial.nav)===JSON.stringify(['开发日志','核心代码展示','API 调用文档','软件下载','GitHub 链接']),initial.nav.join(' | '));
check('every top nav target exists',initial.navTargets);
check('the GitHub menu item is the real repository URL',initial.githubTop==='https://github.com/moodzzlizi/AUST-miner-pose-lab',initial.githubTop);
check('section rail has five anchors',initial.railCount===5,initial.railCount);
check('devlog scroller is internally scrollable',initial.devlogScrollable);
check('initial devlog chapter is 1 / 6',initial.initialNode==='0'&&initial.progress==='01 / 06',initial.initialNode+' '+initial.progress);
check('only overview doc pane visible initially',initial.docVisible.length===1&&initial.docVisible[0]==='overview',initial.docVisible.join(','));
check('desktop has no horizontal overflow',initial.overflow===false,'height='+initial.pageHeight);
await snap('site_home.png');

await ev('document.documentElement.style.scrollBehavior="auto"; document.getElementById("devlog").scrollIntoView({block:"start"});'); await delay(350);
let dnav=JSON.parse(await ev('JSON.stringify({active:document.querySelector(".top-link.is-active")?.textContent.trim(),rail:document.querySelector(".section-rail a.is-active")?.dataset.sectionRail})'));
check('scroll spy activates 开发日志 when #devlog is reached',dnav.active==='开发日志',JSON.stringify(dnav));
check('section rail follows the active section',dnav.rail==='devlog',dnav.rail);
await snap('site_devlog_01.png');

await ev('document.querySelector(\'.devlog-node[data-chapter="1"]\').click()');
let far1=await waitFor('document.querySelector(".devlog-node.is-active").dataset.chapter === "1" && Math.abs(document.getElementById("devlogScroller").scrollTop - document.querySelectorAll(".devlog-chapter")[1].offsetTop) < 8',9000);
await delay(250);
let d1=JSON.parse(await ev('JSON.stringify({active:document.querySelector(".devlog-node.is-active").dataset.chapter,cur:document.querySelectorAll(".devlog-node[aria-current=step]").length,progress:document.getElementById("devlogProgress").textContent.trim(),prev:document.getElementById("devlogPrev").disabled,next:document.getElementById("devlogNext").disabled})'));
check('clicking chapter node scrolls the scroller to chapter 2',far1,JSON.stringify(d1));
check('chapter 2 click updates active node, aria-current and progress',d1.active==='1'&&d1.cur===1&&d1.progress==='02 / 06',JSON.stringify(d1));
await snap('site_devlog_framework.png');

await ev('document.querySelector(\'.devlog-node[data-chapter="4"]\').click()');
let far4=await waitFor('document.querySelector(".devlog-node.is-active").dataset.chapter === "4" && Math.abs(document.getElementById("devlogScroller").scrollTop - document.querySelectorAll(".devlog-chapter")[4].offsetTop) < 8',9000);
await delay(250);
check('chapter 5 metrics can be reached from the rail and finishes at its top',far4);
await snap('site_devlog_metrics.png');

await ev('(()=>{const s=document.getElementById("devlogScroller"); s.style.scrollBehavior="auto"; s.scrollTop=s.scrollHeight;})()');
await delay(300);
let bottom=JSON.parse(await ev('(()=>{const s=document.getElementById("devlogScroller"); const a=document.querySelector(".devlog-node.is-active"); return JSON.stringify({top:Math.round(s.scrollTop),max:Math.round(s.scrollHeight-s.clientHeight),active:a?.dataset.chapter,progress:document.getElementById("devlogProgress").textContent.trim(),next:document.getElementById("devlogNext").disabled,prev:document.getElementById("devlogPrev").disabled})})()'));
check('direct scrolling inside the box activates last chapter',bottom.active==='5'&&bottom.progress==='06 / 06'&&bottom.next===true,JSON.stringify(bottom));
await ev('document.getElementById("devlogPrev").click()');
let back4=await waitFor('document.querySelector(".devlog-node.is-active").dataset.chapter === "4"',5000);
await delay(300);
check('devlog previous button steps back one chapter',back4);
await ev('(()=>{const s=document.getElementById("devlogScroller"); s.style.scrollBehavior="auto"; s.scrollTop=0;})()'); await delay(300);
check('devlog returns to chapter 1 when scrolled to top',(await ev('document.querySelector(".devlog-node.is-active").dataset.chapter'))==='0');
await ev('(()=>{const s=document.getElementById("devlogScroller"); s.focus(); s.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowDown",bubbles:true}));})()');
let kbd=await waitFor('document.querySelector(".devlog-node.is-active").dataset.chapter === "1"',5000);
check('devlog scroller shares arrow-key navigation',kbd);
await ev('(()=>{const s=document.getElementById("devlogScroller"); s.style.scrollBehavior="auto"; s.scrollTop=0;})()'); await delay(200);

await ev('document.getElementById("code").scrollIntoView({block:"start"});'); await delay(350);
let cn=JSON.parse(await ev('JSON.stringify({active:document.querySelector(".top-link.is-active")?.textContent.trim()})'));
check('scroll spy activates 核心代码展示',cn.active==='核心代码展示',cn.active);
let codeRepo=JSON.parse(await ev('JSON.stringify({repoLinks:[...document.querySelectorAll("#code .repo-slots a")].map(a=>a.href), externalAttrs:[...document.querySelectorAll("#code .repo-slots a")].every(a=>a.target==="_blank"&&a.rel.includes("noopener")), codeAnchors:document.querySelectorAll("#code a").length, stale:["待补充","等待 GitHub","链接预留"].some(s=>document.querySelector("#code").innerText.includes(s))})'));
const expectedDirs=['miner_system/miner_demo/vision','miner_system/miner_demo/classifiers','miner_system/miner_demo/frontend','stgcn_work/tuning_v3','mlp_work','research_v2/final'];
const expectedRepoLinks=expectedDirs.map(p=>'https://github.com/moodzzlizi/AUST-miner-pose-lab/tree/main/'+p).sort();
check('code section exposes six real GitHub tree links for core directories',JSON.stringify(codeRepo.repoLinks.slice().sort())===JSON.stringify(expectedRepoLinks)&&codeRepo.externalAttrs,JSON.stringify(codeRepo));
check('code section has no stale GitHub placeholder and has its repo button',codeRepo.stale===false&&codeRepo.codeAnchors===7,JSON.stringify({anchors:codeRepo.codeAnchors,stale:codeRepo.stale}));
console.log('CODE',JSON.stringify(codeRepo));
await snap('site_code.png');

await ev('document.getElementById("api-docs").scrollIntoView({block:"start"});'); await delay(350);
let an=JSON.parse(await ev('JSON.stringify({active:document.querySelector(".top-link.is-active")?.textContent.trim(),base:document.querySelector("[data-api-base]").textContent,tabs:document.querySelectorAll(".doc-tab").length,panes:document.querySelectorAll(".doc-pane").length})'));
check('scroll spy activates API 调用文档',an.active==='API 调用文档',an.active);
check('API base label equals the serving origin',an.base==='http://127.0.0.1:8000',an.base);
check('API docs have five tabs and five panes',an.tabs===5&&an.panes===5,JSON.stringify(an));
let docResults=[];
for (const key of ['photo','video','response','errors']) {
  let r=JSON.parse(await ev('(()=>{document.querySelector(\'.doc-tab[data-doc="'+key+'"]\').click(); const vis=[...document.querySelectorAll(".doc-pane")].filter(p=>!p.hidden).map(p=>p.dataset.docPane); const t=document.querySelector(".doc-tab[aria-selected=true]"); return JSON.stringify({vis,sel:t?.dataset.doc,tabindex:[...document.querySelectorAll(".doc-tab")].filter(x=>x.tabIndex===0).length});})()'));
  docResults.push(r); check('API docs tab '+key+' selects exactly its pane',r.vis.length===1&&r.vis[0]===key&&r.sel===key&&r.tabindex===1,JSON.stringify(r));
}
await ev('(()=>{const t=document.getElementById("tab-errors"); t.focus(); t.dispatchEvent(new KeyboardEvent("keydown",{key:"ArrowRight",bubbles:true}));})()');
let wrap=JSON.parse(await ev('JSON.stringify({sel:document.querySelector(".doc-tab[aria-selected=true]")?.dataset.doc,vis:[...document.querySelectorAll(".doc-pane")].filter(p=>!p.hidden).map(p=>p.dataset.docPane),focus:document.activeElement?.dataset.doc})'));
check('API docs arrow keys wrap from errors to overview and move focus',wrap.sel==='overview'&&wrap.vis[0]==='overview'&&wrap.focus==='overview',JSON.stringify(wrap));
await ev('document.querySelector(\'.doc-tab[data-doc="photo"]\').click()'); await delay(150);
await snap('site_api_docs.png');
let copystate=await ev('(()=>{const t=document.getElementById("code-photo").textContent; window.__qaCopiedLen=t.length; window.__qaCopiedStart=t.slice(0,45); window.__qaCopiedText=t; return JSON.stringify({len:t.length,start:t.slice(0,45)});})()');
await ev('document.querySelector(".copy-btn[data-copy=code-photo]").scrollIntoView({block:"center"});'); await delay(250);
let cr=JSON.parse(await ev('(()=>{const b=document.querySelector(".copy-btn[data-copy=code-photo]"); const r=b.getBoundingClientRect(); return JSON.stringify({x:r.left+r.width/2,y:r.top+r.height/2,w:r.width,h:r.height,top:r.top,bottom:r.bottom,viewport:innerHeight,isVisible:r.top>=0&&r.bottom<=innerHeight});})()'));
check('copy button is visible for a real pointer click',cr.isVisible,JSON.stringify(cr));
await send('Input.dispatchMouseEvent',{type:'mouseMoved',x:cr.x,y:cr.y,button:'none'});
await send('Input.dispatchMouseEvent',{type:'mousePressed',x:cr.x,y:cr.y,button:'left',clickCount:1});
await send('Input.dispatchMouseEvent',{type:'mouseReleased',x:cr.x,y:cr.y,button:'left',clickCount:1});
await delay(500);
let cbtn=JSON.parse(await ev('JSON.stringify({text:document.querySelector(".copy-btn[data-copy=code-photo]").textContent.trim(),copied:document.querySelector(".copy-btn[data-copy=code-photo]").classList.contains("is-copied"),len:window.__qaCopiedLen,start:window.__qaCopiedStart})'));
console.log('COPY',cbtn);
check('copy button writes the photo example and shows copied feedback',cbtn.copied===true&&/已复制/.test(cbtn.text),cbtn.text);
let clipread=await ev('(async()=>{try{return await navigator.clipboard.readText()}catch(e){return "ERR:"+e.name}})()');
console.log('CLIPBOARD_READ',typeof clipread==='string'?clipread.slice(0,80):clipread);
let expectedText=await ev('window.__qaCopiedText');
let clipboardMatch=false;
if(typeof clipread==='string' && !clipread.startsWith('ERR:')) { clipboardMatch=clipread.replace(/\r\n/g,'\n')===expectedText.replace(/\r\n/g,'\n'); check('clipboard content matches the displayed code block (normalized newlines)',clipboardMatch,clipread.length+' vs '+expectedText.length); }

await ev('document.getElementById("download").scrollIntoView({block:"start"});'); await delay(500);
await waitFor('!document.getElementById("downloadSize").textContent.includes("构建后回填")',5000);
let dn=JSON.parse(await ev('JSON.stringify({active:document.querySelector(".top-link.is-active")?.textContent.trim(),href:document.getElementById("downloadLink").getAttribute("href"),size:document.getElementById("downloadSize").textContent.trim(),githubLinks:[...document.querySelectorAll("#github a")].map(a=>a.href).filter(h=>h.includes("github.com/moodzzlizi/AUST-miner-pose-lab")),stale:["待补充","稍后补充","链接预留"].some(s=>document.getElementById("download").innerText.includes(s))})'));
console.log('DOWNLOAD_DOM',dn);
check('scroll spy activates 软件下载',dn.active==='软件下载',dn.active);
check('GitHub card links the real repository and has no stale placeholder',dn.githubLinks.length>=1&&dn.stale===false,JSON.stringify(dn.githubLinks)+' stale='+dn.stale);
let dh=await fetch('http://127.0.0.1:8000/static/downloads/miner_demo_offline_20261225.zip',{method:'HEAD'});
console.log('DOWNLOAD_HEAD',dh.status,dh.headers.get('content-length'));
check('offline download exists and returns HTTP 200 to HEAD',dh.status===200,dh.status);
check('download size label is filled after build',dn.size!=='构建后回填'&&dn.size.length>0,dn.size);
await snap('site_download.png');

await send('Emulation.setDeviceMetricsOverride',{width:1024,height:800,deviceScaleFactor:1,mobile:false}); await delay(400);
let t1024=JSON.parse(await ev('JSON.stringify({w:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth+2,scrollW:document.documentElement.scrollWidth})'));
check('1024px layout has no horizontal page overflow',t1024.overflow===false,JSON.stringify(t1024));
await send('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:false}); await delay(400);
await ev('window.scrollTo(0,0)'); await delay(250);
let t390=JSON.parse(await ev('JSON.stringify({w:innerWidth,overflow:document.documentElement.scrollWidth>innerWidth+2,scrollW:document.documentElement.scrollWidth,navScroll:document.querySelector(".top-nav").scrollWidth,docs:document.documentElement.scrollHeight})'));
check('390px layout has no horizontal page overflow',t390.overflow===false,JSON.stringify(t390));
await snap('site_mobile_home.png');

drainEvents(); console.log('ERRORS_COUNT',consoleErrors.length); console.log('ERRORS',consoleErrors.slice(0,20).join(' ||| '));
let failed=checks.filter(c=>!c.ok);
console.log('SITE_CHECKS',checks.length-failed.length+'/'+checks.length,'failed',failed.length);
let report={generated_at:new Date().toISOString(),url:'http://127.0.0.1:8000/',code_dirs:codeRepo.repoLinks,checks,console_errors:consoleErrors,page_initial:initial,github:initial.githubTop,responsive:t1024,mobile:t390,doc_results:docResults,copy:{button:cbtn.text,buttons_copied:cbtn.copied,copied_bytes:copystate.len,clipboard_match:clipboardMatch},download_status:dh.status,download_bytes:Number(dh.headers.get('content-length'))};
fs.writeFileSync(path.join(OUT,'site_qa_report.json'),JSON.stringify(report,null,2));
await send('Browser.close').catch(()=>{}); ws.close(); await delay(500); try{child.kill();}catch(e){}
process.exit(failed.length||consoleErrors.length?1:0);