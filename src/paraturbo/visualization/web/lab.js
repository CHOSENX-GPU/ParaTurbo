// SPDX-License-Identifier: MIT
// Keep the material coordinate and the camera independent of the selected program.
(() => {
"use strict";
const {$,ic,esc,fmt,mm,pct,btn,tiny,link,number,set,active,action,dialog,slider,save}=PTUI;
const {section,profile,meridian,motif,miniKey,rowSection}=PTPlots;
const {clip}=PTGeometry;
const {instrument,metrics,block,note,probe2d,probeRead,sci}=PTInstruments;
const option=(id,t,y)=>btn(id,t,"",y?"chosen":"",null,'aria-pressed="'+y+'"');
const clusters=[["A","拟合"],["B","造型"],["C","机构"],["D","模态"],["E","求交"]];
function create(m,ops,view){
 let frame=0,sliderFrame=0,transition=0,drag=null;
 let anchor=null,query=null;
 const amountOf=()=>m.amplitude;
 function transport(){
   if(!$("scrub"))return;
   slider($("scrub"),Math.round(amountOf()*100));
   $("transport-read").textContent=pct(amountOf(),0);
   active(action("play"),m.play);
 }
 function stop(){
   for(const id of [frame,sliderFrame,transition])cancelAnimationFrame(id);
   frame=sliderFrame=transition=0;
   m.transition=false;
 }
 function measure(){
   m.probe=null;
   if(!m.ring)return;
   const s=m.s.runtime||m.s.record.runtime;
   const v=m.probeSpan??clip(m.idx/(m.s.ns-1),.08,.92);
   const u=m.probeChord??.52;
   m.probe=s.probe(m.trial,m.amplitude,v,u,query);
   if(!m.probe&&!query)m.probe=s.probe(m.trial,m.amplitude,.51,.55);
 }
 function cue(data,smooth,reset,restore){
   stop();m.play=false;
   const old=m.trial,prev=m.amplitude,wasRing=m.ring;
   m.alt=!!(smooth&&data.paired);
   const a=m.trial=m.alt?{...data,...data.paired}:data;
   const {s}=m;
   m.family=a.family;
   m.ring=data.key.startsWith("E")&&a.instrument!=="gap";
   if(reset||!wasRing||!m.ring){query=null;m.probeSpan=null;m.probeChord=null}
   if(reset){
     m.idx=m.ring?Math.floor(s.ns/2):a.peakAt?.[2]??Math.floor(s.ns/2);
     m.amplitude=1;
   }
   if(!restore&&prev===0)m.amplitude=1;
   m.trace=a.trace;
   if(m.ring&&!wasRing&&m.view==="cascade")m.view="row";
   const runtime=s.record.runtime;
   const final=runtime.at(a,m.amplitude);
   const animate=!reset&&old&&old.motion!==a.motion&&!matchMedia("(prefers-reduced-motion: reduce)").matches&&
     !document.hidden&&m.s.record.tests.some(x=>x.key===old.key);
   function apply(delta,fast){
     s.set({...a,delta},m.mag);m.trace=rowSection(s,m.family,m.idx);
     measure();view.upload(reset,fast);
   }
   if(animate){
     // The spring is a visual handoff. Re-evaluate both parameter maps at
     // their decaying/growing strengths, including finite-angle rotations.
     const start=performance.now(),duration=440,omega=7;
     const ease=u=>(1-(1+omega*u)*Math.exp(-omega*u))/(1-(1+omega)*Math.exp(-omega));
     const p=new Float64Array(final.length),q=new Float64Array(final.length);
     apply(final,false);
     m.transition=true;
     const loop=time=>{
       const t=clip((time-start)/duration);
       if(t===1){
         m.transition=false;transition=0;
         apply(final,false);update();
         return;
       }
       const f=ease(t);
       runtime.at(old,prev*(1-f),p);runtime.at(a,m.amplitude*f,q);
       for(let k=0;k<p.length;k++)p[k]+=q[k];
       apply(p,true);
       transition=requestAnimationFrame(loop);
     };
     loop(start);
   }else apply(final,false);
 }
 function replot(fast=false){
   const s=m.s,trial=m.trial;
   const delta=s.record.runtime.at(trial,m.amplitude,s.delta);
   s.set({...trial,delta},m.mag);
   m.trace=rowSection(s,m.family,m.idx);
   measure();view.upload(false,fast);update();
 }
 function play(on){
   const partial=m.transition;
   stop();m.play=on;
   if(!m.s||!m.lab)return;
   const button=action("play");
   if(button){button.innerHTML=ic(on?"pause":"play");active(button,on)}
   if(!on){if(partial)replot();else view.request();return}
   const init=Math.acos(1-2*clip(m.amplitude)),start=performance.now();
   const tick=now=>{
     if(!m.play||!m.lab)return;
     if(!document.hidden){
       m.amplitude=.5-.5*Math.cos(init+(now-start)*Math.PI/2600);
       replot(true);
     }
     frame=requestAnimationFrame(tick);
   };
   frame=requestAnimationFrame(tick);
 }
 function setAmount(x){
   if(m.play||m.transition)play(false);
   m.amplitude=x;
   if(sliderFrame)cancelAnimationFrame(sliderFrame);
   sliderFrame=requestAnimationFrame(()=>{sliderFrame=0;replot(true);view.request(true)});
 }
 function list(){
   const {s}=m,q=s.record.tests,g=m.trial.key[0];
   const cards=q.map((a,i)=>a.key[0]===g?btn("test-"+i,a.title,"","case"+(m.i===i?" selected":""),
    '<span class="case-id">'+esc(a.key)+'</span><span>'+esc(a.title)+'</span>'+motif(a.trace,a.peak),
    'aria-pressed="'+(m.i===i)+'"'):"").join("");
   const count=q.filter(x=>x.key[0]===g).length;
   if(s.record.unitLab){
     set("options",'<div class="bar subhead"><span>单叶改型</span><small>'+q.length+'</small></div><div class="cases lab-list">'+cards+'</div>'+
       '<p class="lab-hint">按原始截面造型，保留端部延伸。回到装配页可查看端壁修剪后的原型。</p>'+
       link(s.record.assembly,"所在叶排","layers","part-return")+link("index.html","设计首页","blade","part-return"));
   }else set("options",'<div class="bar subhead"><span>方案</span><small>'+q.length+'</small></div>'+
     '<div class="groups">'+clusters.filter(([key])=>q.some(d=>d.key[0]===key)).map(([key,v])=>option("group-"+key,v,key===g)).join("")+'</div><div class="cases lab-list">'+cards+'</div>'+
     '<div class="lab-hint">'+count+' 个方案　↑ ↓ 切换</div>');
   set("meridian",'<div class="bar"><small>基准流道</small>'+tiny("flow","放大流道","expand")+'</div>'+meridian(s));
 }
 function cut(){
   const tabs=[["full","全弦"],["le","前缘"],["te","尾缘"]];
   return block("截面",'<div class="bar cut-toolbar">'+miniKey(false)+'<div class="segmented">'+
    tabs.map(([k,t])=>option("cut-"+k,t,m.zoomCut===k)).join("")+'</div></div><div id="cut">'+section(m).html+'</div>'+
    '<input type="range" min="0" max="'+(m.s.ns-1)+'" id="location" value="'+m.idx+'" aria-label="材料展向坐标">',
    '<span id="section-id">'+ops.cutLabel()+'</span>'+tiny("zoom","放大截面","expand"));
 }
 function sizes(){
   const {s}=m;
   let r=0;
   for(const p of s.levels)r+=p*p;
   return block("位移",metrics(number("最大值",fmt(s.peak),"mm","accent"),
    number("均方根",fmt(s.ceiling*Math.sqrt(r/s.levels.length)),"mm"),number("所选截面",fmt(m.trace[m.idx]),"mm")));
 }
 function snippet(){
   const a=m.trial;
   if(a.code)return a.code.replace("__amplitude__",String(m.amplitude));
   return 'import paraturbo as pt\n\nstudy = pt.study('+JSON.stringify(m.s.record.registry||"case.toml")+', row='+m.s.record.index+')\nblade = study.skin(\n    "'+
    a.key+'", amplitude='+fmt(m.amplitude,6)+(m.alt?",\n    alternate=True":"")+'\n)\nsolid = pt.cagd.Solid.approximate(blade)\npt.export.write_step(solid, "blade.step")';
 }
 function audit(){
   const a=m.trial,d=a.export,s=m.s.record,n=s.nets[a.family];
   return block("控制网",metrics(number("展向 × 弦向",n.shape.join(" × ")),number("材料坐标",fmt(m.idx/(m.s.ns-1),3)),number("幅度",pct(m.amplitude,1))))+
    block("求交",metrics(number("残差上界",sci(a.ring_m),"m"),number("最小通流比",fmt(a.b_min,6)))+note("本组固定采样点。圆环工具另算当前交点。"),"100%")+
    (a.checked?block("STEP 读回",metrics(number("独立采样点",a.checked.points.toLocaleString("en-US")),
     number("最大拟合偏差",fmt(a.checked.error*1e6,4),"μm"),number("曲面回读偏差",sci(a.checked.residual),"m"),
     number("实体体积",fmt(a.checked.volume*1e6,4),"cm³"))+note("满幅叶体经 Open CASCADE 与 Gmsh 读取。单实体，六个面，无自由边。"),"100%"):"")+
    (d?block("文件回读",metrics(number("独立采样偏差",fmt(d.holdout_m*1e6,4),"μm"),number("坐标回读偏差",sci(d.geom_m),"m"),
    number("拟合体积",fmt(d.volume*1e6,4),"cm³"),number("内积相对差",sci(d.adjoint_rel)))+
    note("STEP 为笛卡尔曲面的近似实体。相对差采用方向载荷 g = Jv。"),"100%"):"")+
    block("源文件",note(esc(s.name+" / "+s.row))+'<code class="hash">'+esc(s.sha)+'</code>');
 }
 function shape(){
   const a=m.trial;
   const modes=a.paired?'<div class="segmented families">'+option("test-"+m.i,"POD",!m.alt)+option("h1","H¹",m.alt)+'</div>':"";
   const ins='<div id="physical">'+instrument(m)+'</div>';
   const sectionView='<div id="shape-cut">'+cut()+'</div>';
   const ans='<div id="live-size">'+sizes()+'</div>';
   const wipe=block("对照",'<div class="bar wipe-row">'+option("base-only","原型",m.amplitude===0)+
    option("wipe","分屏",m.wiping)+option("trial-only","方案",m.amplitude===1&&!m.wiping)+'</div>');
   const ring=m.ring?block("圆环",'<div id="ring-viz">'+probe2d(m)+'</div><div id="obs">'+probeRead(m)+'</div>',"移动探针"):"";
   const chart=block("各截面最大位移",'<div id="height-chart">'+spanChart()+'</div>',"mm");
   return modes+ring+(m.ring?ins+ans+sectionView:sectionView+ins+ans)+
     (!a.paired&&!m.ring&&!instrument(m)?chart:"")+wipe;
 }
 function spanChart(){
   return profile([m.trace],m.idx/(m.s.ns-1),{name:"最大位移",h:98,digits:3,xRight:"s = 1",xLeft:"s = 0"});
 }
 function details(){
   set("tabs",option("tab-shape","测量",m.tab==="shape")+option("tab-audit","检查",m.tab==="audit")+option("tab-code","Python",m.tab==="code")+tiny("close-side","收起","cross","small-only"));
   set("details",m.tab==="shape"?shape():m.tab==="audit"?audit():
    block("重建当前曲面",'<pre id="lab-code">'+esc(snippet())+'</pre>'+note((m.s.record.registry?"":"使用原型的 case.toml。")+"幅度 0 对应原型，1 对应满幅。"),tiny("copy","复制 Python 代码","copy"))+block("截面",note("s 表示原始截面的材料坐标。与按流道壁面归一化的叶高可能不同。")));
   set("actions",btn("files","导出","download","primary")+tiny("snap","保存高清图","capture"));
   if($("location"))slider($("location"),m.idx);
 }
 function update(){
   transport();
   if(m.tab==="shape"){
      if($("cut"))set("cut",section(m).html);
      if($("section-id"))$("section-id").textContent=ops.cutLabel();
      if($("location"))slider($("location"),m.idx);
      if($("physical"))set("physical",instrument(m));
      if($("ring-viz")){set("ring-viz",probe2d(m));set("obs",probeRead(m))}
      if($("live-size"))set("live-size",sizes());
      if($("height-chart"))set("height-chart",spanChart());
      for(const [key,flag] of [["base-only",m.amplitude===0],["trial-only",m.amplitude===1&&!m.wiping],["wipe",m.wiping]])
         action(key)?.classList.toggle("chosen",!!flag);
   }else if(m.tab==="audit")set("details",audit());
   else if($("lab-code"))$("lab-code").textContent=snippet();
 }
 function files(){
   play(false);
   const a=m.trial,f=a.export,d=f?.directory;
   const id=esc(m.s.record.name)+"　"+esc(a.key)+(m.alt?"　H¹":"");
   dialog("导出",'<div class="content"><h3>'+id+'</h3><p>当前幅度 '+pct(m.amplitude,1)+'。截面文件含原始坐标和位移，单位 m。</p><div class="files-line">'+
    ((m.s.record.canExport??m.ws.native)?btn("native","当前 geomTurbo","download","quick"):"")+
    btn("csv","截面 CSV","download","quick")+btn("snap","高清图","capture","quick")+btn("copy","复制 Python","copy","quick")+'</div>'+
    ((m.s.record.canExport??m.ws.native)?note("当前幅度使用原始站位，导出后请在 Python 中复核。"):"")+
    (a.checked?'<h3>满幅　100%</h3><div class="files-line">'+link(a.checked.step,"STEP 实体")+link(a.checked.field,"圆环场 NPZ")+
     link("v2/parts-qa.json","读回记录")+'</div>'+note("STEP 为单叶实体，使用原始截面，含端部延伸。圆环场对应当前叶体。"):"")+
    (d?'<h3>满幅　100%</h3><p>STEP 为所选叶片。geomTurbo 包含原始流道与其余叶排。场文件包含求交点、通流比与法矢。</p><div class="files-line">'+
     link(d+"/blade.step","STEP")+link(d+"/case/geometry.geomTurbo","geomTurbo")+link(d+"/case/case.toml","case.toml")+link(d+"/rings.npz","场数据 NPZ")+link(d+"/record.json","校验记录")+'</div>':"")+
    note("在本机打开。未经许可请勿传播派生几何。")+'</div>',"filedialog");
 }
 function changeHeight(){query=null;m.probeSpan=null;measure()}
 function dispatch(cmd){
   if(cmd==="native"){
     const el=action("native");el.disabled=true;
     PTNative.exportCurrent(m.s.record,m.trial,m.amplitude).catch(e=>{console.error(e);PTUI.toast(e.message)}).finally(()=>{el.disabled=false});
   }else if(cmd.startsWith("group-")){
     const k=cmd.at(-1);play(false);
     if(m.trial.key[0]!==k)ops.cue(m.s.record.tests.findIndex(x=>x.key[0]===k));
   }else if(cmd==="h1"){play(false);ops.cue(m.i,true,false,true)}
   else if(cmd==="base-only"||cmd==="trial-only"){m.wiping=false;setAmount(cmd==="base-only"?0:1)}
   else if(cmd==="wipe"){m.wiping=!m.wiping;update();view.request()}
   else return false;
   return true;
 }
 function point(e){
    const el=e.target.closest?.("#ring-plane");
    if(!m.lab||!m.ring||!el||!m.map)return;
    const rect=el.getBoundingClientRect();
    const x=(e.clientX-rect.left)*306/rect.width,y=(e.clientY-rect.top)*170/rect.height;
    const dist=p=>(p[0]-x)**2+(p[1]-y)**2;
    const nearest=m.map.points.reduce((a,b)=>dist(a)<dist(b)?a:b);
    const patch=m.s.record.runtime.patches[m.family];
    m.probeSpan=nearest[2]/(m.s.ns-1);m.probeChord=patch.U[nearest[3]];
    query=m.map.inverse(x,y);measure();
    if(m.probe){
     m.idx=Math.round(m.probe.hits[1].a*(m.s.ns-1));update();view.request();
    }else{set("obs",probeRead(m));set("ring-viz",probe2d(m));view.request()}
 }
 document.addEventListener("pointermove",e=>{
   if(drag){setAmount(clip(drag.t+(drag.y-e.clientY)/140));return}
   if(e.target.closest?.("#ring-plane"))point(e);
 });
 document.addEventListener("pointerdown",e=>{
   if(!m.lab)return;
   if(e.target.closest?.("#ring-plane")){point(e);return}
   const box=$("stage").getBoundingClientRect();
   if(!e.target.closest?.("#stage"))return;
   const x=e.clientX-box.left,y=e.clientY-box.top;
   if(!m.grips?.some(([a,b])=>Math.hypot(x-a,y-b)<13))return;
   e.stopPropagation();play(false);drag={y:e.clientY,t:m.amplitude};
 },true);
 for(const name of ["pointerup","pointercancel","blur"])window.addEventListener(name,()=>{drag=null});
 function overlay(g,c,line,mark,label){
  if(m.lab)PTInstruments.overlay(m,g,c,line,mark,label);
 }
 return {cue,list,transport,details,update,setAmount,play,stop,replot,changeHeight,snippet,files,dispatch,overlay};
}
window.PTLab={create};
})();
