// SPDX-License-Identifier: MIT
// Display geometry fields on the row's own (eta, chord) chart. Do not fill merged edges.
(() => {
"use strict";
const {$,esc,fmt,sign,btn,set,save,pct}=PTUI;
const {metrics,block,note}=PTInstruments;
const {clip,mix}=PTGeometry;
const Nx=129,Ny=33,stride=6,span=Ny-1,source=new Map(),loaded=new Map();
window.PTFields=Object.create(null);
window.PTBlocks??=Object.create(null);
function js(name){
 if(!/^(?:blocks\/field-[a-f0-9]{64}|assets\/fieldindex-[a-zA-Z0-9_-]+)\.js$/.test(name))throw new Error("Invalid chart URL");
 return new Promise((ok,no)=>{
   const s=document.createElement("script");s.src=name;
   s.onload=()=>{s.remove();ok()};s.onerror=()=>{s.remove();no(new Error("几何场文件未找到"))};document.head.appendChild(s);
 });
}
async function inflate(payload){
 const stream=new Blob([PTKernel.binary(payload)]).stream().pipeThrough(new DecompressionStream("deflate"));
 return new Response(stream).arrayBuffer();
}
async function grid(key){
 if(loaded.has(key))return loaded.get(key);
 const f=(async()=>{
  await js("blocks/field-"+key+".js");
  const raw=await inflate(PTBlocks[key]);delete PTBlocks[key];
  if(raw.byteLength!==Nx*Ny*stride*8)throw new Error("几何场尺寸不符");
  if(globalThis.crypto?.subtle){
   const digest=await crypto.subtle.digest("SHA-256",raw);
   if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("")!==key)throw new Error("几何场校验失败");
  }
  return new Float64Array(raw);
 })();
 if(loaded.size>12)loaded.delete(loaded.keys().next().value);
 loaded.set(key,f);return f;
}
async function load(id,tag,f){
 if(!source.has(id))source.set(id,(async()=>{
   await js("assets/fieldindex-"+id+".js");
   return JSON.parse(new TextDecoder().decode(await inflate(PTFields[id])));
 })());
 const data=await source.get(id),def=data[tag][f],base=data.M_R00_S00[f];
 const [p,q]=await Promise.all([grid(def.key),grid(base.key)]);
 const result={def,base,p,q,id,tag,f};
 return result;
}
const label=(cmd,t,hit)=>btn(cmd,t,"",hit?"chosen":"",null,'aria-pressed="'+!!hit+'"');
const cols={
 b:[[51,63,88],[73,117,148],[129,184,191],[218,216,189],[249,173,101]],
 n:[[86,132,212],[137,181,220],[206,208,207],[226,164,119],[186,87,54]]
};
function map(v,ramp){
 const t=clip(v)*(ramp.length-1),i=Math.min(ramp.length-2,Math.floor(t));
 return mix(ramp[i],ramp[i+1],t-i).map(Math.round);
}
function create(m,changed){
 let seq=0,mode=2,delta=false,xi=64,iy=16,record,lo,hi;
 function value(i){
    return record.p[i+mode]-(delta?record.q[i+mode]:0);
 }
 function pointer(e){
  const el=$("fields");
  if(!record||!el)return;
  const rect=el.getBoundingClientRect();
  const u=clip((e.clientX-rect.left)/rect.width);
  xi=Math.round(128*Math.acos(1-2*u)/Math.PI);
  iy=Math.round(span*clip(1-(e.clientY-rect.top)/rect.height));
  changed(Math.round((m.s.ns-1)*iy/span));
  observe();
 }
 function observe(){
    if(!record||!$("field-readout"))return;
    const k=(iy*Nx+xi)*stride;
    const read=i=>Number.isFinite(i)?fmt(i,6):"叶缘";
    const take=i=>sign(record.def.angles[i][iy]-record.base.angles[i][iy],4);
    $("field-x").style.left=((1-Math.cos(Math.PI*xi/(Nx-1)))*50)+"%";$("field-y").style.top=100*(1-iy/span)+"%";
    set("field-readout",'<div class="bar"><small>η '+fmt(iy/span,4)+'</small><small>弦向 '+pct((1-Math.cos(Math.PI*xi/(Nx-1)))/2,2)+'</small></div>'+
      metrics(PTUI.number("z / r",fmt(1000*record.p[k],3)+" / "+fmt(1000*record.p[k+1],3),"mm"),
      PTUI.number("周向通流比 b",read(record.p[k+2])),PTUI.number("中弧法矢 nᵣ",read(record.p[k+5])),
      PTUI.number("当前值 − 原型",read(record.p[k+mode]-record.q[k+mode])))+
      block("与原型相比",metrics(PTUI.number("进口金属角",take(0),"°"),PTUI.number("出口金属角",take(1),"°"),
        PTUI.number("安装角",take(2),"°")),pct(iy/span,1)+" 叶高")+
      note("按相同叶高和弦向位置配对。金属角由距两端 5%、10%、15% 的中弧线外推，端点合并处不画法矢。"));
 }
 function paint(){
   const el=$("fields");if(!el||!record)return;
   const g=el.getContext("2d");
   const ramp=mode===2&&!delta?cols.b:cols.n;
   lo=Infinity;hi=-lo;
   for(let i=0;i<record.p.length;i+=stride){
     const v=value(i);if(Number.isFinite(v)){lo=Math.min(v,lo);hi=Math.max(v,hi)}
   }
   if(delta||mode!==2){hi=Math.max(-lo,hi);lo=-hi}
   const W=el.width,H=el.height;
   const img=g.createImageData(W,H);
   const colormap=Array.from({length:256},(_,i)=>map(i/255,ramp));
   for(let y=0;y<H;y++){
     const j=Math.round((1-y/(H-1))*span);
     for(let x=0;x<W;x++){
       const i=Math.round(128*Math.acos(1-2*x/(W-1))/Math.PI);
       const v=value(stride*(Nx*j+i));
       const offset=4*(y*W+x);
       if(!Number.isFinite(v))continue;
       img.data.set(colormap[clip(Math.round(255*((v-lo)/(hi-lo||1))),0,255)],offset);
       img.data[offset+3]=255;
     }
   }
   g.putImageData(img,0,0);
   set("field-legend",'<div class="spectral" style="background:linear-gradient(90deg,'+ramp.map(c=>"rgb("+c+")").join(",")+')"></div>'+
    '<div class="bar"><small>'+fmt(lo,6)+'</small><small>'+fmt(hi,6)+'</small></div>');
   observe();
 }
 async function show(key){
   const id=m.s.record.id,current=++seq;
   record=null;
   if(!key){
     set("details",block("几何场",note("连续预览未抽取几何场。请选取矩阵点，或在 Python 中对当前文件调用 pt.blade_fields。")));
     return;
   }
   const bar='<div class="bar"><div class="segmented">'+label("chart-0","转子",m.family===0)+label("chart-1","静子",m.family===1)+'</div>'+
     '<div class="segmented">'+label("field-2","b",mode===2)+label("field-5","nᵣ",mode===5)+label("field-3","n_z",mode===3)+label("field-4","nθ",mode===4)+'</div></div>';
   const plot='<div class="bar field-head"><small>叶尖</small>'+label("difference","减去原型",delta)+'</div>'+
     '<div class="heatmap"><canvas width="600" height="360" id="fields"></canvas><i id="field-x"></i><i id="field-y"></i></div>'+
     '<div class="bar"><small>叶根　前缘</small><small>尾缘</small></div><div id="field-legend"></div>';
   set("details",block("几何场",bar+plot,"33 × 129")+'<div id="field-readout">读取中</div>');
   try{
     const cache=await load(id,key,m.family);
     if(seq!==current||!$("fields"))return;
     record=cache;iy=clip(Math.round(m.idx/(m.s.ns-1)*span),0,span);
     $("fields").onpointermove=pointer;$("fields").onpointerdown=pointer;
     paint();
   }catch(e){if($("field-readout"))set("field-readout",note(esc(e.message)));console.error(e)}
 }
 function dispatch(cmd,key){
   if(cmd.startsWith("chart-"))m.family=+cmd.at(-1);
   else if(cmd.startsWith("field-"))mode=+cmd.at(-1);
   else if(cmd==="difference")delta=!delta;
   else return false;
   show(key);return true;
 }
 return {show,dispatch};
}
window.PTFieldView={create};
})();
