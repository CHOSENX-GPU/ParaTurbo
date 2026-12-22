// SPDX-License-Identifier: MIT
// Small, dependency-free UI primitives. All record strings are text, never markup.
(() => {
"use strict";
const $=id=>document.getElementById(id);
const glyph={
 finish:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM5 17 17 5M9 20 20 9M13 21l8-8",
 blade:"M4 20C8 18 9 14 8 10S8 5 10 3l10 2c-4 2-5 6-5 10s-2 5-3 6L4 20ZM9 18c4-4 1-9 5-12",
 grad:"M3 3v17h18M6 6c4 0 4 10 9 10h6M12 10h3m-1.5-1.5v3",
 tiles:"M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
 film:"M4 4h16a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2ZM10 8l6 4-6 4Z",
 book:"M12 6c-2-2-6-2-10-1v14c4-1 8-1 10 1 2-2 6-2 10-1V5c-4-1-8-1-10 1Zm0 0v14",
 rotor:"M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0ZM12 9l3-4M15 12l4 3M12 15l-3 4M9 12l-4-3",
 bolt:"M13 2 4 14h7l-1 8L20 9h-8z",
 search:"M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0Zm-2 5 6 6",
 expand:"M8 3H3v5m13-5h5v5M3 16v5h5m8 0h5v-5",
 shrink:"M3 9h6V3m6 0v6h6M3 15h6v6m6 0v-6h6",
 arrow:"M4 12h15m-6-6 6 6-6 6",
 outward:"M6 18 18 6M6 6h12v12",
 next:"m9 5 7 7-7 7",prev:"m15 5-7 7 7 7",
 down:"m6 9 6 6 6-6",select:"m8 9 4-4 4 4M8 15l4 4 4-4",
 more:"M5 12h.1M12 12h.1M19 12h.1",
 cross:"M6 6l12 12M6 18 18 6",
 orbit:"M5 7c-5 0-4 8 7 10s13-4 8-6M18 10a6 6 0 1 0-11 4M4 4l2 3-3 2m15 7 .1 3 3-1",
 focus:"M7 3H3v4m14-4h4v4M3 17v4h4m10 0h4v-4M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0Z",
 compare:"M12 2v20M9 5H4v14h5M15 7h5v10h-5",
 mesh:"M4 4h16v16H4zM9 4v16m6-16v16M4 9h16m-16 6h16",
 reset:"M4 4v6h6M4 10a8 8 0 1 1 1 7",
 capture:"M3 7h4l2-3h6l2 3h4v13H3ZM16 13a4 4 0 1 0-8 0 4 4 0 1 0 8 0Z",
 tune:"M3 7h3m5 0h10M3 17h9m5 0h4M11 7a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0ZM17 17a2.5 2.5 0 1 0-5 0 2.5 2.5 0 1 0 5 0Z",
 play:"M7 4.5 19 12 7 19.5Z",pause:"M7 5h3v14H7zM14 5h3v14h-3z",
 back:"M5 5v14m14-14L8 12l11 7z",
 end:"M19 5v14M5 5l11 7-11 7z",
 guide:"M2 12h20M12 2v20M20 12a8 8 0 1 1-16 0 8 8 0 1 1 16 0Z",
 layers:"m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5",
 eye:"M1 12c6-10 16-10 22 0-6 10-16 10-22 0ZM15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0Z",
 info:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 11v5m0-9v.5",
 ok:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM7 12l3 3 7-7",
 clock:"M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 6v6l4 2",
 note:"M5 2h10l5 5v15H5ZM14 2v6h6M9 12h7m-7 5h5",
 code:"m7 6-6 6 6 6m10 0 6-6-6-6M14 3l-4 18",
 download:"M12 3v12M6 9l6 6 6-6M3 16v5h18v-5",
 copy:"M8 8h13v13H8zM4 16H3V3h13v1",
 warn:"m12 3 10 18H2ZM12 9v5m0 3v.1",
 left:"M3 4h18v16H3zM9 4v16",right:"M3 4h18v16H3zM15 4v16",
 moon:"M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z",
 sun:"M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0ZM12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
 dot:"M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0Z",
 wave:"M2 12h5l4-9 3 18 4-9h4",chart:"M3 18 10 11l4 3 7-10M4 5h4",
 folder:"M2 5h8l2 2h10l-2 13H4L2 5Z",
 stack:"M3 18 9 3h4L8 18zM11 18l5-13h4l-4 13Z",
 light:"M16 15c6-6 1-12-4-12S2 9 8 15l1 2h6ZM10 21h4",
 check:"M5 12l5 5 10-11"
};
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"})[c]);
const fmt=(v,n=4)=>Number.isFinite(v)?v.toFixed(n):"—";
const mm=(m,n=4)=>fmt(m*1e3,n);
const sign=(v,n=2)=>v>0?"+"+fmt(v,n):fmt(v,n).replace("-","−");
const pct=(v,n=1)=>fmt(100*v,n)+"%";
const ic=(name,size=17)=>'<svg aria-hidden="true" class="ico" width="'+size+'" height="'+size+'" viewBox="0 0 24 24" fill="'+(["play","pause","dot"].includes(name)?"currentColor":"none")+'" stroke="currentColor" stroke-width="'+(name==="more"?3.3:1.65)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+glyph[name]+'"/></svg>';
const btn=(cmd,label,icon="",cl="",content=null,more="")=>'<button type="button" data-do="'+esc(cmd)+'" class="'+cl+'" aria-label="'+esc(label)+'" title="'+esc(label)+'" '+more+'>'+(icon?ic(icon):"")+(content??esc(label))+'</button>';
const tiny=(cmd,label,icon,cl="")=>btn(cmd,label,icon,"tiny "+cl,"");
const link=(href,label,icon="outward",cl="")=>{
 const valid=/^[a-zA-Z0-9._/-]+(?:#[a-zA-Z0-9._/-]*)?$/.test(href)&&!href.startsWith("/")&&!href.includes("..");
 return valid?'<a target="_blank" rel="noopener" class="'+cl+'" href="'+href+'">'+esc(label)+ic(icon,14)+'</a>':"";
};
const number=(label,val,unit="",cl="")=>'<div class="metric '+cl+'"><span>'+esc(label)+'</span><strong>'+esc(val)+(unit?'<small>'+esc(unit)+'</small>':"")+'</strong></div>';
const set=(id,html)=>{$(id).innerHTML=html};
const active=(dom,b)=>dom?.setAttribute("aria-pressed",String(!!b));
const action=(key)=>document.querySelector('[data-do="'+key+'"]');
const hide=(id,hidden)=>{$(id).hidden=hidden};
const pad=n=>String(n).padStart(2,"0");
function steps(a,b,n){return Array.from({length:n},(_,i)=>a+(b-a)*i/Math.max(1,n-1))}
function nice(v){const p=10**Math.floor(Math.log10(v));return (v>=5*p?5:v>=2*p?2:1)*p}
const ramps=Object.fromEntries(Object.entries(PTGeometry.palettes).map(([key,colors])=>[key,colors.map(PTGeometry.rgb)]));
function color(v,name="ice"){
 const ramp=ramps[name];
 const q=window.PTGeometry.clip(v)*(ramp.length-1),i=Math.min(Math.floor(q),ramp.length-2);
 return "rgb("+window.PTGeometry.mix(ramp[i],ramp[i+1],q-i).map(Math.round).join(",")+")";
}
let timer;
function toast(msg){
 const el=$("toast");
 clearTimeout(timer);el.textContent=msg;el.classList.add("show");
 timer=setTimeout(()=>el.classList.remove("show"),2700);
}
async function copy(text){
 try{await navigator.clipboard.writeText(text);toast("已复制");return}
 catch{
  const el=document.createElement("textarea");
  el.value=text;($("dialog").open?$("dialog"):document.body).append(el);
  el.select();
  const ok=document.execCommand("copy");
  el.remove();
  toast(ok?"已复制":"请选中后复制");
 }
}
function save(blob,name){
 if(!blob)return toast("无法保存当前视图");
 const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download=name;
 a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
function dialog(title,content,cl=""){
 const d=$("dialog");d.className=cl;
 d.querySelector("video")?.pause();
 d.innerHTML='<div class="bar"><h2 id="dialog-title">'+esc(title)+'</h2>'+tiny("close","关闭","cross")+'</div>'+content;
 if(!d.open)d.showModal();
 d.scrollTop=0;
}
function slider(el,value){el.value=value;el.style.setProperty("--pct",pct((value-Number(el.min))/(Number(el.max)-Number(el.min)),2))}
window.PTUI={$,esc,fmt,mm,sign,pct,ic,btn,tiny,link,number,set,hide,active,action,pad,steps,nice,color,toast,copy,save,dialog,slider};
})();
