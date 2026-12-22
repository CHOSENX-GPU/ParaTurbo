// SPDX-License-Identifier: MIT
// The stage owns all canvas interaction. The inspector receives measured indices, never pixels.
(() => {
"use strict";
const {$,esc,fmt,pct,ic,btn,tiny,set,hide,active,action,toast,nice,steps,save,color}=PTUI;
const {dot,get,rot,add,sub,mul,unit,clip,norm,Camera,palette}=PTGeometry;
const tau=Math.PI*2;
function stroke(g,points,ink,w=1,dash=[]){
 g.beginPath();for(const [i,[x,y]] of points.entries())i?g.lineTo(x,y):g.moveTo(x,y);
 g.lineWidth=w;g.strokeStyle=ink;g.setLineDash(dash);g.stroke();g.setLineDash([]);
}
function mark(g,x,y,r,ink,edge,width=1){
 g.beginPath();g.arc(x,y,r,0,tau);
 if(ink){g.fillStyle=ink;g.fill()}
 if(edge){g.lineWidth=width;g.strokeStyle=edge;g.stroke()}
}
function label(g,s,x,y,ink,align="center",size=11){
 g.font=size+'px "Segoe UI","Microsoft YaHei",sans-serif';g.fillStyle=ink;g.textAlign=align;g.fillText(s,x,y);
}
function orbit(g,c,m){
 const {s}=c,R=s.radius;
 const pen=m.light?"75,77,83":"164,168,175";
 const color=a=>"rgba("+pen+","+a+")";
 if(m.view==="row"){
   const F=(t,k)=>c.project(add(s.axisCenter,[R*k*Math.cos(t),R*k*Math.sin(t),0]));
   stroke(g,steps(0,tau,256).map(t=>F(t,1.096)),color(.19),.8);
   for(let j=0;j<s.record.count;j++){
    const t=s.az+s.pitch*j;
    stroke(g,[F(t,1.082),F(t,1.111)],color(j===0?.93:.55),.85);
   }
 }else{
   const step=nice(92/c.ppm)*c.ppm,[ox,oy]=c.origin;
   for(let x=ox%step;x<c.width;x+=step)for(let y=oy%step;y<c.height;y+=step)mark(g,x,y,.75,color(.22));
 }
}
function compass(g,c,m){
 const x=c.width-56,y=c.height-87;
 const a=[[1,0,0],[0,1,0],[0,0,1]].map((e,i)=>[i,dot(e,c.eye),dot(e,c.right),-dot(e,c.up)]).sort((a,b)=>a[1]-b[1]);
 for(const [i,,u,v] of a){
  const ink=m.light?"#58595e":"#acaeb5";
  const k=23;
  stroke(g,[[x,y],[x+k*u,y+k*v]],ink,1.25);mark(g,x+k*u,y+k*v,2.2,ink);
  label(g,"XYZ"[i],x+(k+10)*u,y+(k+10)*v+3,ink,"center",10);
 }
 mark(g,x,y,2.1,m.light?"#647887":"#d8e4ef");
 const scale=nice(54/c.ppm),px=scale*c.ppm;
 const ink=m.light?"#415466":"#bed2df",b=c.height-28;
 stroke(g,[[x-px/2,b-3],[x-px/2,b],[x+px/2,b],[x+px/2,b-3]],ink,1);
 label(g,+scale.toPrecision(4)+" mm",x,b-6,ink);
}
function mount(m,handlers){
 let el=$("scene"),renderer;
 try{renderer=new PTStage(el)}catch(e){
   const cv=el.cloneNode();el.replaceWith(cv);el=cv;renderer=new PTSoftware.Software(cv);console.info("CPU renderer",e.message);
 }
 const back=$("guides"),ink=$("ink"),box=$("stage");
 let cam,frameId=0,idle=0,spinId=0,down,hoverFrame=0,hoverHit=null;
 if(renderer.gl){
  const spare=document.createElement("canvas");
  spare.id="spare";
  el.addEventListener("webglcontextlost",e=>{
   e.preventDefault();
   el.before(spare);el.style.opacity="0";
   renderer=new PTSoftware.Software(spare);el.dataset.renderer="CPU";
   if(m.s){renderer.upload(m.s);request()}
  });
  el.addEventListener("webglcontextrestored",()=>{
   try{
    const restored=new PTStage(el);
    if(m.s)restored.upload(m.s);
    renderer=restored;
    spare.remove();el.style.opacity="1";request();
   }catch{el.dataset.renderer="CPU"}
  });
 }
 const reference=document.createElement("canvas"),divider=document.createElement("div");
 reference.id="reference";divider.id="divider";
 divider.innerHTML='<span>原型</span><button type="button" aria-label="拖动对照线">‹ ›</button><span>当前</span>';
 ink.before(reference);box.appendChild(divider);
 let cached=null;
 m.divide=.5;
 function split(x){
    m.divide=clip(x,.05,.95);
    reference.style.clipPath="inset(0 "+(100-100*m.divide)+"% 0 0)";
    divider.style.left=(m.divide*100)+"%";
    if(!reference.hidden)renderer.canvas.style.clipPath="inset(0 0 0 "+(m.divide*100)+"%)";
 }
 split(.5);
 divider.onpointerdown=e=>{e.preventDefault();divider.setPointerCapture(e.pointerId)};
 divider.onpointermove=e=>{if(divider.hasPointerCapture(e.pointerId)){
  const r=box.getBoundingClientRect();split((e.clientX-r.left)/r.width);
 }};
 divider.onkeydown=e=>{if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();split(m.divide+(e.key==="ArrowLeft"?-.025:.025))}};
 reference.hidden=divider.hidden=true;
 const ctx=(el,w,h,ratio)=>{
   const a=Math.round(w*ratio),b=Math.round(h*ratio);
   if(el.width!==a||el.height!==b){el.width=a;el.height=b}
   const g=el.getContext("2d");g.setTransform(ratio,0,0,ratio,0,0);g.clearRect(0,0,w,h);return g;
 };
 function render(moving=false,force=0){
   if(!cam||$("bench").hidden)return;
   const w=box.clientWidth,h=box.clientHeight;
   if(!w||!h)return;
   const c=cam.frame(m.view,w,h),s=c.s;
   const ratio=force||Math.max(1.5,Math.min(2.5,devicePixelRatio));
   const under=ctx(back,w,h,ratio);
   if(m.dials)orbit(under,c,m);
   const wipe=m.wiping&&(m.lab||m.pair);
   reference.hidden=divider.hidden=!wipe;
   renderer.canvas.style.clipPath=wipe?"inset(0 0 0 "+(m.divide*100)+"%)":"";
   if(wipe){
     const tag=[s.record.id,m.view,w,h,m.light,m.showRow,m.hub,m.shine,m.zebra,m.grid,force,moving,...c.matrix()].join("/");
     if(tag!==cached){
       const a=s.positions,b=s.levels;
       s.positions=s.base;s.levels=new Float32Array(s.base.length/3);
       renderer.upload(s);renderer.render(c,{...m,metal:true,cut:false,rotorAngle:0},moving,force);
       reference.width=renderer.canvas.width;reference.height=renderer.canvas.height;
       reference.getContext("2d").drawImage(renderer.canvas,0,0);
       s.positions=a;s.levels=b;renderer.upload(s);
       cached=tag;
     }
   }else cached=null;
   renderer.render(c,m,moving,force);
   const g=ctx(ink,w,h,ratio);
   const loc=(side,j,kind)=>c.project(s.pos(m.family,side,j/(s.ns-1),0,kind));
   if(m.outline){
     for(const kind of ["base",...(s.target?["goal"]:[])]){
      const col=kind==="goal"?"#ffb965":m.light?"#415879":"#fbfdff";
      const seg=(k,ns,nu)=>stroke(g,ns.map((v,i)=>c.project(s.pos(m.family,k,v,nu[i],kind))),col,1,[4,3]);
      const ns=steps(0,1,s.ns),nu=steps(0,1,s.nc);
      for(const u of [0,1])seg(0,ns,ns.map(()=>u));
      for(const t of [0,1,m.idx/(s.ns-1)])for(const k of [0,1])seg(k,nu.map(()=>t),nu);
     }
   }
   handlers.overlay?.(g,c,stroke,mark,label);
   if(m.dials&&w>365&&h>330)compass(g,c,m);
   const note=$("callout");
   note.hidden=true;
   if(m.annotate&&m.cut&&!m.ring&&!down&&!m.spin&&w>=365&&h>300){
     let at=s.at(m.family,0,m.idx,0);
     for(let k=0;k<2;k++)for(let i=0;i<s.nc;i++){
       const j=s.at(m.family,k,m.idx,i);if(s.levels[j/3]>s.levels[at/3])at=j;
     }
     const v=s.levels[at/3]*s.ceiling;
     const p=c.project(get(s.positions,at)),[x,y]=p;
     const end=x>w*.52?1:-1;
     if(x>6&&x<w-6&&y>20&&y<h-38){
      let px=clip(x+end*95,80,w-80);
      const py=clip(y+(y>h*.60?1:-1)*79,73,h-58);
      if(Math.abs(py-y)<39)px=clip(x-end*135,80,w-80);
      const anchor=[px+clip(x-px,-49,49),py+(py<y?22:-22)];
      stroke(g,[[x,y],[(x+anchor[0])/2,anchor[1]],anchor],m.light?"#3b3b42ac":"#ecedf1a6",1);
      mark(g,x,y,6.5,"#17191c69","#f2f1ef8c",1);mark(g,x,y,3.1,color(v/s.ceiling,m.palette),"#ffffff",1.5);
      note.innerHTML='<span>'+esc(handlers.cutLabel())+'</span><b>'+fmt(v)+' <small>mm</small></b>';
      note.style.left=(px+box.offsetLeft)+"px";note.style.top=(py+box.offsetTop)+"px";note.hidden=false;
     }
   }
   if(hoverHit&&!down){
     mark(g,hoverHit.x,hoverHit.y,5.5,"#14181c90","#fff",1.5);
     mark(g,hoverHit.x,hoverHit.y,2.1,"#ecedef");
   }
 }
 function request(fast=false){
   if(frameId)cancelAnimationFrame(frameId);
   frameId=requestAnimationFrame(()=>{frameId=0;render(fast)});
   clearTimeout(idle);
   if(fast&&!m.spin)idle=setTimeout(()=>request(false),140);
 }
 function upload(reset=false,fast=false){
   if(!cam||reset)cam=new Camera(m.s);else cam.s=m.s;
   renderer.upload(m.s);clearProbe();
   if(fast){cancelAnimationFrame(frameId);clearTimeout(idle);render(true)}else request();
 }
 function spin(b){
  m.spin=b;active(action("spin"),b);
  cancelAnimationFrame(spinId);
  let last=performance.now();
  const tick=now=>{
   if(!m.spin)return;
   if(!document.hidden&&!$("bench").hidden){
    cam.yaw+=Math.min(80,now-last)*.00028;
    render(true);
   }
   last=now;spinId=requestAnimationFrame(tick);
  };
  if(b){clearProbe();spinId=requestAnimationFrame(tick)}else request();
 }
 function clearProbe(){
  if(hoverFrame)cancelAnimationFrame(hoverFrame);hoverFrame=0;
  hide("hover",true);hoverHit=null;
 }
 function coords(e){
  const r=el.getBoundingClientRect();
  return [e.clientX-r.left,e.clientY-r.top];
 }
 function probe(e){
   if(!cam||m.spin||m.play||m.assembly||e.pointerType==="touch"||cam.width<400)return;
  const [x,y]=coords(e);
  if(hoverFrame)return;
  hoverFrame=requestAnimationFrame(()=>{
   hoverFrame=0;if(down||!cam)return;
   const hit=PTSoftware.pick(cam,m,x,y);
   if(!hit){if(hoverHit){clearProbe();request()}return}
   const {i,k,j,row,column,f}=hit,s=m.s;
   if(hoverHit&&hoverHit.i===i&&hoverHit.j===j)return;
   const side=k?"压力面":"吸力面",h=$("hover");
   const v=s.levels[i/3]*s.ceiling,q=column/(s.nc-1);
   hoverHit=hit;
   const name=s.record.counts?(f?"静子 · ":"转子 · "):s.nf>1?f?"分流叶 · ":"主叶 · ":"";
   h.innerHTML='<span>'+name+side+' · '+esc(handlers.cutLabel(row))+'</span><b>'+fmt(v)+' mm</b><span>u '+fmt(q,3)+'　点击定位</span>';
   h.hidden=false;
   h.style.left=(box.offsetLeft+clip(x+(x>cam.width*.61?-175:20),6,cam.width-160))+"px";
   h.style.top=(box.offsetTop+clip(y-68,4,cam.height-h.offsetHeight-6))+"px";
   request();
  });
 }
 const pointers=new Map();
 const distance=()=>{const [a,b]=[...pointers.values()];return Math.hypot(a[0]-b[0],a[1]-b[1])};
 el.addEventListener("pointerdown",e=>{
   if(!cam||e.button===2)return;
   el.setPointerCapture(e.pointerId);pointers.set(e.pointerId,coords(e));clearProbe();spin(false);
   down={x:e.clientX,y:e.clientY,tilt:cam.tilt,yaw:cam.yaw,pan:cam.pan,zoom:cam.zoom,
         slide:e.shiftKey||e.button===1,moved:pointers.size>1,dist:pointers.size>1?distance():null};
   el.classList.add("drag");
 });
 el.addEventListener("pointermove",e=>{
   if(!down){if(!pointers.size)probe(e);return}
   pointers.set(e.pointerId,coords(e));
   if(pointers.size>1){
    cam.zoom=clip(down.zoom*distance()/Math.max(down.dist,1),.24,18);request(true);return;
   }
   const dx=e.clientX-down.x,dy=e.clientY-down.y;
   if(!down.moved&&Math.hypot(dx,dy)<3)return;
   down.moved=true;
   if(down.slide)cam.pan=[down.pan[0]+dx,down.pan[1]+dy];
   else{cam.yaw=down.yaw+dx*.007;cam.tilt=clip(down.tilt+dy*.006,-2.12,1.25)}
   request(true);
 });
 function release(e){
  pointers.delete(e.pointerId);
  if(!down)return;
   if(!down.moved&&e.type==="pointerup"&&m.assembly){
     handlers.pick?.(cam,...coords(e));
   }else if(!down.moved&&e.type==="pointerup"){
    const hit=PTSoftware.pick(cam,m,...coords(e));
    if(hit){
     if(hit.j&&m.view==="row")cam.yaw-=hit.j*Math.PI*2/(m.s.record.counts?.[hit.f]||m.s.record.count);
     handlers.choose(hit.row,hit.f);
    }
  }
  down=null;el.classList.remove("drag");request();
 }
 el.addEventListener("pointerup",release);el.addEventListener("pointercancel",release);
 el.addEventListener("pointerleave",()=>{if(!down&&hoverHit){clearProbe();request()}});
 el.addEventListener("wheel",e=>{
  if(!cam)return;
  e.preventDefault();clearProbe();
  const factor=clip(cam.zoom*Math.exp(-.0014*clip(e.deltaY,-360,360)),.24,18)/cam.zoom;
  const p=coords(e);cam.pan=cam.pan.map((d,i)=>d+(p[i]-cam.origin[i])*(1-factor));
  cam.zoom*=factor;request(true);
 },{passive:false});
 function reset(){
  if(cam){cam.reset(m.s);clearProbe();spin(false);request()}
 }
 el.addEventListener("dblclick",reset);
 new ResizeObserver(()=>request()).observe(box);
 function snap(){
  if(!cam)return;
  clearProbe();spin(false);
  const scale=Math.min(4,Math.max(2,2200/cam.width));
  render(false,scale);
  const w=cam.width,h=cam.height+116;
  const page=document.createElement("canvas");
  const g=ctx(page,w,h,scale);
  g.fillStyle=m.light?"#f4f4f5":"#141415";g.fillRect(0,0,w,h);
  const title=m.light?"#0b2538":"#f2faff",minor=m.light?"#335567":"#a3bbcc";
  for(const cv of [back,renderer.canvas])g.drawImage(cv,0,64,w,h-116);
  if(!reference.hidden){
   g.save();g.beginPath();g.rect(0,64,w*m.divide,h-116);g.clip();
   g.drawImage(reference,0,64,w,h-116);g.restore();
   stroke(g,[[w*m.divide,64],[w*m.divide,h-52]],"#b7b7bb",1);
  }
  g.drawImage(ink,0,64,w,h-116);
  const r=m.s.record,a=m.trial;
  const id=m.lesson?"迭代 "+a.i:a.key+" · "+a.title;
  label(g,r.name+"  /  "+r.row+"    "+id,23,30,title,"left",16);
  label(g,"ParaTurbo",w-20,29,minor,"right",15);
  label(g,m.assembly?handlers.cutLabel():handlers.cutLabel()+"    "+(m.metal?"金属":m.lesson?"目标残差":"空间位移")+"   ·   位移 ×"+m.mag,23,51,minor,"left",12);
  const ramp=g.createLinearGradient(23,0,213,0);
  const stops=palette(m.palette);
  stops.forEach((col,i)=>ramp.addColorStop(i/(stops.length-1),col));
  if(!m.metal){
   g.fillStyle=ramp;g.fillRect(23,h-40,190,6);
   label(g,"0",23,h-15,minor,"left");label(g,fmt(m.s.ceiling)+" mm",213,h-15,minor,"right");
  }
  label(g,r.sha?.slice(0,12)||"ParaTurbo",w-20,h-15,minor,"right");
  page.toBlob(b=>save(b,"paraturbo-"+r.id+"-"+(a.key||"step"+a.i)+"-"+m.view+".png"));
  request();
 }
 return {upload,request,render,reset,spin,snap,clearProbe,get renderer(){return renderer},get camera(){return cam}};
}
window.PTView={mount};
})();
