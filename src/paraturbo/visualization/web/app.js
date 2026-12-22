// SPDX-License-Identifier: MIT
// One state model drives an embedded notebook and the lazy local multi-machine gallery.
(() => {
"use strict";
const {$,ic,esc,fmt,pct,btn,tiny,action,set,hide,active,toast,copy,dialog,slider}=PTUI;
const {clip,Surface}=PTGeometry;
const ws=ATLAS.workspace;
if(!ws?.cases?.length&&!ws?.labs?.length){
 $("busy").textContent="未找到工作区。请确认数据文件与入口页面保存在同一目录。";
 return;
}
const reduced=matchMedia("(prefers-reduced-motion: reduce)");
const m={ws,view:"row",page:"work",tab:"shape",mag:1,idx:0,i:0,family:0,light:false,hub:true,dials:true,outline:false,
 cut:true,annotate:true,grid:false,metal:false,all:false,shine:.15,lesson:false,play:false,spin:false,
 focus:false,palette:"copper",zebra:false,flat:false,zoomCut:"full",curve:"spike",alt:false};
const cases=ws.cases||[],studies=ws.studies||[],labs=ws.labs||[];
m.lab=false;m.amplitude=1;
const home=ws.home||(labs.length?labs[0].id+"/B01":cases[0].case+"/0");
const safe=new Set([...cases.map(c=>c.case),...studies.map(c=>c.id),...labs.map(c=>c.id)]);
const ids=new Set(["catalog","movies","library"]);
const events={},pending=new Map();
const panels=PTPanels.create(m,events),gallery=PTGallery.create(m,events);
const view=PTView.mount(m,events);
const lab=PTLab.create(m,events,view);events.lab=lab;
const ready=new Set(Object.keys(ATLAS));
let serial=0,lastTime=0,playId=0,lastWork,lastMatch,lastLab,chart=null;
function stop(){lab.stop();play(false);view.spin(false);view.clearProbe()}
function close(){
 if($("dialog").open)$("dialog").close();
 side("");
}
function side(which){
 document.body.dataset.side=which;hide("shade",!which);
}
function focus(on){
 m.focus=on;document.body.classList.toggle("focus",on);
 if(m.s)panels.viewport();
}
function updateHash(p,add=false){
 const hash="#"+p;
 if(location.hash===hash)return;
 try{history[add?"pushState":"replaceState"](null,"",hash)}
 catch{location.hash=hash}
}
function path(){
 if(m.lab)return m.s.record.id+"/"+m.trial.key+(m.alt?"/h1":"");
 return m.s.record.id+"/"+m.i+(m.alt?"/similarity":"");
}
function load(id){
 if(ATLAS[id])return Promise.resolve(ATLAS[id]);
 if(pending.has(id))return pending.get(id);
 if(!safe.has(id)||!/^[a-zA-Z0-9_-]+$/.test(id))return Promise.reject(new Error("无效的机型编号"));
 const p=new Promise((ok,no)=>{
  const code=document.createElement("script");
  code.src="viewer/"+id+".js";
  const finish=()=>{
   pending.delete(id);code.remove();
   if(!ATLAS[id])no(new Error("请确认对应机型的本地数据存在"));
   else ok(ATLAS[id]);
  };
  code.onload=code.onerror=finish;document.head.appendChild(code);
 });
 pending.set(id,p);return p;
}
function cue(i,smooth=false,reset=false,restore=false){
 const s=m.s,r=s.record;
 const old=m.idx;
 if(typeof i==="string"&&/^[A-E][0-9]{2}$/.test(i))i=r.tests.findIndex(x=>x.key===i);
 m.i=clip(Math.round(i)||0,0,r.tests.length-1);
 const data=r.tests[m.i];
 if(m.lab){
   lab.cue(data,smooth,reset,restore);
   panels.list();panels.viewport();panels.details();
   if(!restore)$("details").scrollTop=0;
   document.title=data.title+" · "+r.name+" · ParaTurbo";
   $("bench").dataset.record=r.id;$("bench").dataset.index=m.i;
   lastLab=path();updateHash(lastLab);
   return;
 }
 m.alt=!!(smooth&&data.revised);
 const a=m.trial=m.alt?{...data,...data.revised}:data;
 s.set(a,m.mag);
 if(!m.lesson){
   m.family=a.peakAt?.[0]??0;
   m.idx=reset?(a.peakAt?.[2]??Math.floor((s.peakIndex/3)/s.nc)%s.ns):old;
 }else{
   m.family=0;m.idx=reset?Math.floor(s.peakIndex/3/s.nc)%s.ns:old;
 }
 m.trace=PTPlots.rowSection(s,m.family,m.idx);
 view.upload(reset);
 const scroll=$("options").scrollTop;
 const h=$("details").scrollTop;
 panels.list();panels.viewport();panels.details();
 $("options").scrollTop=scroll;
 $("details").scrollTop=restore?h:0;
 const chosen=document.querySelector(".case.selected"),box=$("options").getBoundingClientRect();
 if(chosen){
   const a=chosen.getBoundingClientRect();
   if(a.top<box.top||a.bottom>box.bottom)chosen.scrollIntoView({block:"nearest"});
 }
 if(m.lesson)lastMatch=path();else lastWork=path();
 updateHash(path());
 document.title=(m.lesson?"曲面匹配":a.title)+" · "+r.name+" · ParaTurbo";
 $("bench").dataset.record=r.id;$("bench").dataset.index=m.i;
}
async function open(id,i=0,smooth=false,add=false){
 if(!safe.has(id))id=home.split("/")[0];
 const token=++serial;
 stop();close();
 if(add)updateHash(id+"/"+i+(smooth?"/similarity":""),true);
 if($("collection").hidden===false){hide("bench",false);hide("collection",true)}
 m.page="work";
 try{
  const same=m.s?.record.id===id;
  if(!same){
    $("busy").textContent="正在载入叶片";hide("busy",false);
    $("viewport").setAttribute("aria-busy","true");
    const record=await PTKernel.unpack(await load(id));if(token!==serial)return;
    const live=record.branch==="cagd";
    if(live!==m.lab){
      m.view="row";m.tab="shape";m.mag=1;m.zoomCut="full";m.metal=false;m.zebra=false;
    }
    m.lab=live;document.body.classList.toggle("lab",live);
    const lesson=!!record.target;
    if(lesson!==m.lesson){m.view=lesson?"single":"row";m.zoomCut="full";m.mag=1;m.tab="shape";m.metal=false;m.zebra=false}
    if(record.count===1)m.view="single";
    if(m.view==="cascade"&&record.count<3)m.view="row";
    m.lesson=lesson;m.s=new Surface(record);
    for(const k of Object.keys(ATLAS))if(k!==id&&!ready.has(k))delete ATLAS[k];
  }
  gallery.header();
  cue(i,smooth,!same);
  hide("busy",true);$("viewport").setAttribute("aria-busy","false");
  if(!same&&!reduced.matches)$("stage").animate([{opacity:.52},{opacity:1}],{duration:400,easing:"ease-out"});
  if(!same&&m.s.record.isH&&m.tab==="audit")m.curve="spike";
 }catch(e){
   if(token!==serial)return;
   console.error(e);hide("busy",false);$("busy").textContent=e.message;
 }
}
function route(hash,add=false){
 const [id,q,mode]=hash.replace(/^#/,"").split("/");
 if(ids.has(id)){
    serial++;close();focus(false);gallery.collection(id);
    updateHash(id,add);document.title="ParaTurbo";return;
 }
 return open(id,q||0,mode==="similarity"||mode==="h1",add);
}
function choose(idx,f=m.family){
 const {s}=m;
 idx=clip(Math.round(idx),0,s.ns-1);
 if(f!==m.family){
  m.family=f;m.trace=PTPlots.rowSection(s,f,idx);m.idx=idx;panels.details();
 }
 m.idx=idx;
 if(m.lab)lab.changeHeight();
 panels.updateCut();
 view.request();
}
function step(i,manual=true){
 if(!m.s)return;
 if(m.lab){lab.setAmount(clip(i/100));return}
 if(manual)play(false);
 if(m.lesson){
  if(m.i!==i)cue(i,false,false,true);
 }else choose(i);
}
function play(on){
 if(m.lab){lab.play(on);return}
 m.play=on;clearTimeout(playId);
 if(!m.s||!action("play"))return;
 if(!on){action("play").innerHTML=ic("play");active(action("play"),false);return}
 view.clearProbe();
 const end=m.lesson?m.s.record.tests.length-1:m.s.ns-1;
 const current=()=>m.lesson?m.i:m.idx;
 if(current()>=end-1)step(0,false);
 action("play").innerHTML=ic("pause");active(action("play"),true);
 function tick(){
   if(!m.play)return;
   const finish=current()===end;
   if(finish){play(false);return}
   if(!document.hidden)step(current()+1,false);
   playId=setTimeout(tick,m.lesson?490:Math.max(90,5100/end));
 }
 playId=setTimeout(tick,m.lesson?410:150);
}
function setCamera(v){
 if(!m.s||!["single","cascade","row"].includes(v))return;
 if(!action("view-"+v))return;
 m.view=v;view.reset();panels.viewport();
}
function navigate(key){
 if(key==="assembly"&&ws.assembly){location.href=m.s?.record.assembly||ws.assembly;return}
 if(key==="study"&&ws.research){location.href=ws.research;return}
 if(key==="lab"&&labs.length){
   if(ws.parts){location.href="index.html";return}
   const origin=m.s?.record.origin||m.s?.record.id;
   const candidate=labs.find(x=>x.origin===origin)||labs[0];
   route(lastLab?.split("/")[0]===candidate.id?lastLab:candidate.id+"/B01",true);return;
 }
 if(key==="match"){
   const origin=m.s?.record.origin||m.s?.record.id;
   const suggested=studies.find(s=>s.origin===origin)?.id||studies[0]?.id;
   if(suggested)route(m.lesson&&lastMatch?lastMatch:suggested+"/0",true);return;
 }
 if(key==="work"){
   const origin=m.s?.record.origin;
   route(origin&&origin!==lastWork?.split("/")[0]?origin+"/0":lastWork||cases[0].case+"/0",true);
   return;
 }
 if(ids.has(key))route(key,true);
}
function dispatch(cmd){
 const [key,...rest]=cmd.split("-"),value=rest.join("-");
 if(key==="nav"){navigate(value);return}
 if(key==="choose"){
   const change=studies.some(q=>q.id===value);
   const target=labs.some(q=>q.id===value);
   open(value,target?(m.lab?m.trial.key:"B01"):change||m.lesson||m.lab?0:m.i,m.alt,true);return;
 }
 if(key==="jump"){
   const [id,pos]=value.split("!");
   open(id,pos,false,true);return;
 }
 if(key==="movie"){gallery.film(value);return}
 if(key==="solid"){panels.solids(value);return}
 switch(cmd){
   case "search":gallery.search();return;
   case "back":route(m.s?path():home,true);return;
   case "theme":m.light=!m.light;document.body.classList.toggle("light",m.light);gallery.header();view.request();return;
   case "close":case "close-side":close();return;
   case "help":gallery.help();return;
   case "history":gallery.history();return;
   case "library":navigate("library");return;
   case "left":case "right":side(cmd);return;
 }
 if(!m.s)return;
 if(m.lab&&lab.dispatch(cmd))return;
 switch(key){
   case "test":play(false);cue(Number(value));side("");return;
   case "view":setCamera(value);return;
   case "part":choose(m.idx,Number(value));return;
   case "tab":m.tab=value;panels.details();$("details").scrollTop=0;return;
   case "cut":m.zoomCut=value;panels.details();if($("dialog").open)panels.zoom();return;
   case "palette":if(PTGeometry.palettes[value]){m.palette=value;document.body.dataset.palette=value;panels.viewport();panels.display();view.request()}return;
   case "style":m.all=value==="all";m.zebra=value==="zebra";m.metal=m.zebra||value==="metal";panels.viewport();panels.display();view.request();return;
   case "toggle":if(typeof m[value]==="boolean"){m[value]=!m[value];active(action(cmd),m[value]);active(action(value),m[value]);view.request()}return;
 }
 switch(cmd){
   case "chooser":gallery.chooser();break;
   case "plus":case "minus":step(m.lab?Math.round(m.amplitude*100)+(cmd==="plus"?5:-5):(m.lesson?m.i:m.idx)+(cmd==="plus"?1:-1));break;
   case "original":case "similarity":cue(m.i,cmd==="similarity",false,true);break;
   case "play":play(!m.play);break;
   case "peak":choose(m.trace.indexOf(Math.max(...m.trace)));break;
   case "finish":m.zebra=m.metal&&!m.zebra;m.metal=m.zebra||!m.metal;panels.viewport();view.request();break;
   case "spin":view.spin(!m.spin);break;
   case "reset":view.reset();break;
   case "focus":focus(!m.focus);break;
   case "outline":case "grid":m[cmd]=!m[cmd];active(action(cmd),m[cmd]);view.request();break;
   case "display":panels.display();break;
   case "snap":view.snap();close();break;
   case "zoom":panels.zoom();break;
   case "flow":panels.flow();break;
   case "files":panels.filesDialog();break;
   case "csv":panels.exportCut();break;
   case "copy":copy(panels.snippet());break;
 }
}
Object.assign(events,{stop,choose,cue,panels,cutLabel:panels.cutLabel,overlay:lab.overlay});
document.addEventListener("click",e=>{
 const button=e.target.closest("[data-do]");
 if(button){dispatch(button.dataset.do);return}
 const d=$("dialog");
 if(e.target===d){
   const r=d.getBoundingClientRect();
   if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)close();
 }
 if(e.target===$("shade"))close();
});
$("dialog").addEventListener("close",()=>{
 // A queued close may belong to the previous film in a newly opened dialog.
 if($("dialog").open)return;
 const video=$("dialog").querySelector("video");if(video){video.pause();video.remove()}
});
document.addEventListener("input",e=>{
 const obj=e.target,n=Number(obj.value);
 switch(obj.id){
  case "scrub":step(n);break;
  case "mag":m.mag=n;if(m.lab){lab.replot();break}m.s.set(m.trial,n);view.upload();panels.updateCut();break;
  case "location":choose(n);break;
  case "metric":m.curve=obj.value;panels.details();break;
  case "shine":m.shine=n;slider(obj,n);view.request(true);break;
 }
});
function paint(e){
 const q=clip((e.clientX-chart.x)/chart.w);
 if(chart.kind==="step")step(Math.round(q*(m.s.record.tests.length-1)));else {play(false);choose(q*(m.s.ns-1))}
}
document.addEventListener("pointerdown",e=>{
 const el=e.target.closest("[data-plot]");if(!el)return;
 const p=el.ownerSVGElement,b=p.getBoundingClientRect(),k=b.width/p.viewBox.baseVal.width;
 chart={kind:el.dataset.plot,x:b.left+k*Number(el.dataset.left),w:k*Number(el.dataset.width)};
 paint(e);
});
document.addEventListener("pointermove",e=>{if(chart&&e.buttons)paint(e)});
for(const name of ["pointerup","pointercancel","blur"])window.addEventListener(name,()=>{chart=null});
document.addEventListener("keydown",e=>{
 if(e.defaultPrevented)return;
 if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){e.preventDefault();gallery.search();return}
 if(e.altKey||e.ctrlKey||e.metaKey||$("dialog").open)return;
 if(e.key==="Escape"){close();if(m.focus)focus(false);return}
 if(["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName)||m.page!=="work"||!m.s)return;
 if(e.key===" "&&e.target.tagName==="BUTTON"&&e.target.matches(":focus-visible"))return;
 const cmd=({r:"reset",o:"spin",f:"focus",b:"outline",g:"grid",m:"finish","1":"view-row","2":"view-cascade","3":"view-single"," ":"play","?":"help",
  w:m.lab?"wipe":null,arrowleft:"minus",arrowright:"plus",arrowup:"up",arrowdown:"down"})[e.key.toLowerCase()];
 if(cmd){
  e.preventDefault();
  if(cmd==="up"||cmd==="down"){play(false);cue(m.i+(cmd==="up"?-1:1))}
  else dispatch(cmd);
 }
});
window.addEventListener("hashchange",()=>{if(m.page==="work"&&m.s&&location.hash==="#"+path())return;route(location.hash)});
document.body.dataset.palette=m.palette;gallery.header();gallery.subscribe();
route(location.hash||home);
})();
