// SPDX-License-Identifier: MIT
// All instances of one family share the same vertex buffer. Phase and axial
// separation affect display transforms only, never the measured ordinates.
(() => {
"use strict";
const {$,esc,fmt,ic,tiny,btn,set,hide,active,action,slider,dialog,number,steps}=PTUI;
const {Surface,clip,unit,add,sub,mul,cross,turn,dot,norm,rot,get}=PTGeometry;
const {block,metrics,note}=PTInstruments;
const ws=ATLAS.workspace,items=ws.cases;
const tau=Math.PI*2;
const m={assembly:true,view:"row",page:"assembly",pair:false,light:false,metal:true,spin:false,play:false,flat:false,
     cut:false,annotate:false,grid:false,outline:false,zebra:false,dials:false,mag:1,idx:0,family:0,selected:0,
     hub:true,palette:"copper",shine:.08,mode:"slice",clock:0,rate:4,angle:83,separation:70,glass:false,tab:"row"};
const opt=(x,t,on)=>btn(x,t,"",on?"chosen":"",null,'aria-pressed="'+!!on+'"');
const cutLabel=()=>modeLabel()+"　"+(m.mode==="explode"?"轴向为展示间距":"原始装配位置")+"　尺寸单位 mm";
const view=PTView.mount(m,{choose(){},cutLabel,overlay,pick});
let sequence=0,animation=0,setup=0;
const fmtU=q=>q===null?"未声明":q.map(x=>fmt(x*1000,3)).join(" / ");
function modeLabel(){return {full:"整机",slice:"剖开",explode:"分解",one:"单排"}[m.mode]}
function header(){
 const page=m.s?.record.id||items[0].case;
 const tabs=[["index.html#design_"+page+"/B01","设计"],[ws.research,"弯掠"],["","装配"],["index.html#"+page+"/0","改型"],
  ["index.html#gradient/0","曲面匹配"],["index.html#catalog","机型"],["index.html#movies","视频"],["index.html#library","文档"]];
 set("header",'<a class="brand" href="index.html"><img src="assets/mark.svg" alt=""><b>ParaTurbo</b></a><nav>'+
    tabs.map(([a,t])=>a?'<a href="'+esc(a)+'">'+t+'</a>':'<span class="here">'+t+'</span>').join("")+
    '</nav><div class="utility">'+tiny("light","切换外观",m.light?"moon":"sun")+tiny("about","图例与操作","info")+'</div>'+
    '<div class="mobile-bar">'+tiny("left","机型","left")+tiny("right","叶排","right")+'</div>');
}
function library(){
 set("machine",'<div class="bar"><h3>机型</h3><small>'+items.length+'</small>'+tiny("close-side","收起","cross","small-only")+'</div>');
 set("options",items.map(x=>btn("engine-"+x.case,x.name,"","pick-engine"+(x.case===m.s.record.id?" current":""),
   '<img src="'+esc(x.poster)+'" alt=""><span><b>'+esc(x.name)+'</b><small>'+x.rows+' 排</small></span>'+ic("next",14))).join(""));
 set("meridian",'<div class="bar"><small>子午面　　z →</small>'+tiny("geometry","放大流道","expand")+'</div>'+PTPlots.meridian(m.s,238,114));
}
function extents(){
 const {s}=m,r=s.record;
 const all=r.units.filter(q=>m.mode!=="one"||q.row===m.selected);
 const zl=Math.min(...all.map(u=>u.z[0]+m.shifts[u.index])),zh=Math.max(...all.map(u=>u.z[1]+m.shifts[u.index]));
 return {L:zh-zl,R:Math.max(...all.map(q=>q.r[1])),Z:.5*(zl+zh)};
}
function assemblyFrame(c,w,h){
 const {L,R,Z}=extents();
 const lat=c.yaw+(m.mode==="one"?1.02:clip(.89-.23*L/(2*R),.56,.88));
 const az=1.55+c.tilt,cs=Math.cos(az),sn=Math.sin(az);
 const v=[Math.cos(lat)*cs,Math.cos(lat)*sn,-Math.sin(lat)];
 const U=turn([sn,-cs,0],v,m.mode==="one"?-.13:.24);
 c.eye=v;c.up=U;c.right=unit(cross(U,v));
 c.width=w;c.height=h;c.radius=Math.hypot(R,L/2);
 c.center=[0,0,Z];c.origin=[w*.483+c.pan[0],h*.502+c.pan[1]];
 const diameter=axis=>L*Math.abs(axis[2])+2*R*Math.hypot(axis[0],axis[1]);
 c.ppm=c.zoom*Math.min(.895*w/diameter(c.right),.896*h/diameter(c.up));
 if(m.mode==="slice"){
   const mid=az-1.22;
   m.sector=[Math.cos(mid),Math.sin(mid),Math.cos(m.angle*Math.PI/360)];
 }else m.sector=null;
 return c;
}
function paint(){
 const s=m.s,r=s.record;
 m.hub=m.mode!=="explode"&&m.mode!=="one";
 m.visible=r.units.map(x=>m.mode!=="one"||x.row===m.selected);
 const n=r.meta.length;
 const extra=(m.mode==="explode"?m.separation/100:0)*(s.zhi-s.zlo)/n;
 m.shifts=r.units.map(x=>extra*(x.row-.5*(n-1)));
 const max=Math.max(...r.units.map(x=>Math.abs(x.omega||0)),1);
 m.phases=r.units.map(x=>m.clock*(x.omega||0)/max);
 s.record.index=m.selected;
}
function overlay(g,c,stroke,mark,label){
 const s=m.s,{R,L,Z}=extents(),r=s.record;
 const col=m.light?"#494b51":"#b6b9c1",warm=m.light?"#b1682a":"#edbb8e";
 const degrees=Math.atan2(c.eye[1],c.eye[0]),A=m.sector?degrees-1.22+m.angle*Math.PI/360:degrees-1.25;
 if(m.glass&&m.hub){
   const path=r.walls[1],B=m.sector?A+tau-m.angle*Math.PI/180:A+2.5;
   const around=(p,t)=>c.project([p[1]*Math.cos(t),p[1]*Math.sin(t),p[0]]);
   g.save();
   for(let a of steps(A,B,11))stroke(g,path.map(p=>around(p,a)),col+"52",.7);
   for(const f of steps(0,1,8)){
    const pt=path[Math.round(f*(path.length-1))];
    stroke(g,steps(A,B,111).map(t=>around(pt,t)),col+"90",.84);
   }
   g.restore();
 }
 if(c.width<355)return;
 const interval=PTUI.nice(73/c.ppm);
 stroke(g,[[24,c.height-24],[24,c.height-20],[24+interval*c.ppm,c.height-20],[24+interval*c.ppm,c.height-24]],col,1);
 label(g,+interval.toPrecision(4)+" mm",24,c.height-31,col,"left",11);
 if(m.mode!=="one"){
  const part=r.units[m.family],az=degrees-Math.PI*.5;
  const a=[part.r[1]*Math.cos(az),part.r[1]*Math.sin(az),.5*(part.z[0]+part.z[1])+m.shifts[m.family]];
  const [x,y]=c.project(a);
  const left=x<c.width*.55?-1:1;
  const top=y<28?1:-1;
  const pX=clip(x+left*36,24,c.width-24),pY=clip(y+top*32,20,c.height-30);
  if(x>0&&y>0&&x<c.width&&y<c.height){
    stroke(g,[[x,y],[pX,pY],[pX+left*20,pY]],warm,.97);
    mark(g,x,y,3,warm,"#242429",1);
    label(g,part.name,pX+left*10,pY-6,warm,"center",12);
  }
 }
 const a=c.project([0,0,Z]),q=c.project([0,0,Z+45/c.ppm]);
 const x=c.width-70,y=c.height-25;stroke(g,[[x,y],[x+q[0]-a[0],y+q[1]-a[1]]],col,.95);
 label(g,"z",x+q[0]-a[0]+7,y+q[1]-a[1],col,"left",11);
}
function pick(c,x,y){
 if(m.mode==="one")return;
 const {s}=m;
 // Pick the frontmost visible triangle at the pointer, with the same rigid
 // transforms and the same section sector as the displayed camera.
 const hit=PTSoftware.pick(c,m,x,y);if(hit)select(s.record.units[hit.f].row,hit.f);
}
function geometry(){
 dialog("基准流道",'<div class="content">'+PTPlots.meridian(m.s,880,378)+note("z 向右，r 向上。尺寸以 mm 表示，横纵等比例。")+'</div>',"wide");
}
function details(){
 const {s}=m,r=s.record,u=r.units[m.family],a=r.meta[m.selected];
 set("tabs",opt("tab-row","叶排",m.tab==="row")+opt("tab-data","尺寸",m.tab==="data")+tiny("close-side","收起","cross","small-only"));
 const rows=r.meta.map((q,i)=>btn("row-"+i,q.name,"","unit"+(i===m.selected?" current":""),
    '<small>'+PTUI.pad(i+1)+'</small><b>'+esc(q.name)+'</b><em>'+(q.omega===null?"待定":q.omega?"转动":"静止")+'</em><span>'+q.count+(q.n===1?"":" × "+q.n)+'</span>')).join("");
 const parts=r.units.filter(b=>b.row===u.row);
 const menu=parts.length>1?'<div class="segmented">'+parts.map(p=>opt("part-"+p.index,p.family?"分流叶 "+p.family:"主叶",m.family===p.index)).join("")+'</div>':"";
 const shown=block(esc(u.name),menu+metrics(number("周期数",a.count),number("角速度",a.omega===null?"未给出":fmt(a.omega,3),"rad/s"),
    number("叶尖间隙",fmtU(u.tip),u.tip?"mm":""),number("叶根间隙",fmtU(u.hub),u.hub?"mm":"")),"前缘 / 尾缘");
 const dim=block("选中叶片",metrics(number("轴向范围",u.z.map(x=>fmt(x,2)).join(" – "),"mm"),
    number("半径范围",u.r.map(x=>fmt(x,2)).join(" – "),"mm"),number("最小叶道宽度",fmt(u.throat*1000,4),"mm"),
    number("端壁求交残差",sci(u.ssi),"m")),"修剪后")+
    block("几何来源",note("局部预览使用修剪曲面。STEP 文件对应所选叶片的原始截面，含端部延伸。分解距离和慢转不写入文件。")+
     '<code class="hash">'+esc(r.sha)+'</code>');
 const section=block("中展截面",PTPlots.section(m).html,"50%");
 const jump=ws.partsPage?'<a class="part-return" href="'+esc(ws.partsPage)+'#design_body_'+esc(r.id)+'_'+u.row+'_'+u.family+'/B11">'+ic("blade",15)+'单叶改型　'+ic("arrow",15)+'</a>':"";
 set("details",m.tab==="row"?'<div class="row-list">'+rows+'</div>'+shown+jump+section:shown+jump+dim+section);
 set("actions",'<a class="primary" target="_blank" rel="noopener" href="'+esc(u.step)+'" download>'+ic("download")+'基准 STEP</a>'+tiny("snap","保存高清图","capture"));
 const current=document.querySelector(".unit.current");
 if(current)current.scrollIntoView({block:"nearest"});
}
function sci(a){return a.toExponential(2).replace("e-"," e−")}
function refresh(){
 const r=m.s.record;
 m.s.record.index=m.selected;
 m.trial={key:"",title:modeLabel()};m.s.record.row=r.meta[m.selected].name;
 set("headline",'<h1>'+esc(r.name)+'</h1><p>'+r.meta.length+' 排　'+r.units.length+' 种叶片　'+m.s.instances.toLocaleString("en-US")+' 片</p>');
 set("camera",'<div class="segmented">'+[["slice","剖开"],["full","整机"],["explode","分解"],["one","单排"]].filter(([k])=>k!=="explode"||r.meta.length>1).map(([k,t])=>opt("mode-"+k,t,m.mode===k)).join("")+'</div>');
 set("tools",tiny("reset","复位镜头 · R","focus")+tiny("spin","环视 · O","orbit")+tiny("glass","显示机匣母线 · V","mesh")+tiny("zebra","斑马纹 · M","finish")+'<i></i>'+tiny("snap","保存图片","capture")+tiny("focus","专注模式 · F",m.focus?"shrink":"expand"));
 for(let id of ["glass","spin","zebra","focus"])active(action(id),m[id]);
 const moving=r.units.some(x=>x.omega);
 const range=m.mode==="slice"?[0,230,m.angle,"剖角"]:m.mode==="explode"?[0,235,m.separation,"间隔"]:[0,360,Math.round(360*((m.clock/tau)%1)),"相位"];
 set("transport",'<div class="dock">'+tiny("play",m.play?"暂停":"慢转",m.play?"pause":"play","play")+
  '<span class="transport-label">'+range[3]+'</span><input id="set" type="range" step="1" min="'+range[0]+'" max="'+range[1]+'" aria-label="'+range[3]+'"><b class="readout" id="number"></b><i></i>'+
  '<label class="mag"><select id="rate" aria-label="显示转速">'+[1,2,4,8,16].map(q=>'<option value="'+q+'" '+(q===m.rate?"selected":"")+'>'+q+' rpm</option>').join("")+'</select>'+ic("down",12)+'</label></div>');
 action("play").disabled=!moving;
 slider($("set"),range[2]);set("number",range[2]+(m.mode==="explode"?"%":"°"));
 set("legend",'<div class="asm-key"><i></i>选中叶排<i></i>转动<i></i>静止</div>');
 details();
 $("bench").dataset.record=r.id;$("bench").dataset.mode=m.mode;
 const hash="#"+r.id+"/"+m.selected+"/"+m.mode;
 if(location.hash!==hash)try{history.replaceState(null,"",hash)}catch{}
}
function select(j,f=null){
 m.selected=clip(j,0,m.s.record.meta.length-1);
 m.family=f??m.s.record.units.findIndex(q=>q.row===m.selected);
 paint();refresh();library();view.request();
}
function turnRotor(on){
 cancelAnimationFrame(animation);m.play=on;
 if(!m.s)return;
 if(action("play"))action("play").innerHTML=ic(on?"pause":"play");
 if(!on){view.request();return}
 let previous=performance.now();
 function step(now){
   if(!m.play)return;
   if(!document.hidden){
     m.clock=(m.clock+Math.min(now-previous,120)*m.rate*tau/60000)%tau;
     paint();view.render(true);
     if(["full","one"].includes(m.mode)){
       const v=Math.round(360*m.clock/tau);
       slider($("set"),v);set("number",v+"°");
     }
   }
   previous=now;animation=requestAnimationFrame(step);
 }
 animation=requestAnimationFrame(step);
}
async function open(id,activeRow,mode){
 if(!items.some(x=>x.case===id))id=ws.firstAssembly||items[0].case;
 const index=++sequence;turnRotor(false);view.spin(false);
 hide("busy",false);
 try{
   const key="asm_"+id;
   if(!ATLAS[key])await new Promise((ok,no)=>{
    const tag=document.createElement("script");tag.src="viewer/"+key+".js";
    tag.onload=()=>{tag.remove();ok()};tag.onerror=()=>{tag.remove();no(new Error("无法读取装配数据"))};
    document.head.appendChild(tag);
   });
   const r=await PTKernel.decode(ATLAS[key]);
   if(index!==sequence)return;
   const s=m.s=new Surface(r);
   s.instances=r.counts.reduce((a,b)=>a+b,0);
   s.assemblyFrame=assemblyFrame;
   s.set({delta:new Float32Array(s.base.length),peak:1},1);
   m.idx=(s.ns-1)>>1;
   m.mode=mode||m.mode;
   if(r.meta.length===1&&m.mode==="explode")m.mode="slice";
   if(view.renderer.canvas.dataset.renderer==="CPU")m.mode="full";
   m.selected=clip(Number(activeRow)||0,0,r.meta.length-1);
   m.family=r.units.findIndex(x=>x.row===m.selected);
   m.clock=0;
   paint();view.upload(true);
   header();library();refresh();
   hide("busy",true);document.title=r.name+" · 装配 · ParaTurbo";
 }catch(e){$("busy").textContent=e.message;console.error(e)}
}
function dispatch(cmd){
 const [k,q]=cmd.split("-");
 if(k==="engine"){dispatch("close-side");open(q);return}
 if(k==="mode"){m.mode=q;paint();view.reset();refresh();return}
 if(k==="tab"){m.tab=q;details();return}
 if(k==="part"){select(m.selected,+q);return}
 if(k==="row"){select(+q);return}
 switch(cmd){
 case "light":m.light=!m.light;document.body.classList.toggle("light",m.light);header();view.request();break;
 case "glass":case "zebra":m[cmd]=!m[cmd];active(action(cmd),m[cmd]);view.request();break;
 case "about":dialog("装配视图",'<div class="content"><p>每一排按几何文件的周期数复制，分流叶保留原相位。沿 z 轴展开时，每排额外距离为原总轴向长度除以排数，再乘以间隔百分比。</p><p>慢转保持已知角速度的符号与比例，菜单转速对应最快的叶排。未给转速时保持静止。机匣母线来自基准端壁。</p><p>展开和剖开只影响显示。点选叶片或使用方向键切换叶排，双击复位。</p></div>');break;
 case "snap":view.snap();break;
 case "geometry":geometry();break;
 case "reset":view.reset();break;
 case "play":turnRotor(!m.play);break;
 case "spin":view.spin(!m.spin);break;
 case "focus":m.focus=!m.focus;document.body.classList.toggle("focus",m.focus);refresh();break;
 case "close":$("dialog").close();break;
 case "left":case "right":document.body.dataset.side=cmd;hide("shade",false);break;
 case "close-side":document.body.dataset.side="";hide("shade",true);break;
 }
}
document.addEventListener("click",e=>{
 const b=e.target.closest("[data-do]");
 if(b)dispatch(b.dataset.do);
 if(e.target===$("shade"))dispatch("close-side");
});
document.addEventListener("input",e=>{
 const v=Number(e.target.value);
 if(e.target.id==="set"){
   if(m.mode==="slice")m.angle=v;
   else if(m.mode==="explode")m.separation=v;
   else{turnRotor(false);m.clock=v*tau/360}
   slider(e.target,v);set("number",v+(m.mode==="explode"?"%":"°"));
   paint();view.request(true);
 }else if(e.target.id==="rate")m.rate=v;
});
document.addEventListener("keydown",e=>{
 if(e.target.tagName==="INPUT"||e.target.tagName==="SELECT"||$("dialog").open)return;
 const cmd=({r:"reset",v:"glass",m:"zebra",o:"spin",f:"focus"," ":"play",Escape:"close-side"})[e.key];
 if(cmd){e.preventDefault();dispatch(cmd)}
 if(e.key==="ArrowUp"||e.key==="ArrowDown"){e.preventDefault();select(m.selected+(e.key==="ArrowUp"?-1:1))}
});
document.body.classList.add("assembly");
const [id,selected,mode]=location.hash.slice(1).split("/");
open(id,selected,["full","slice","explode","one"].includes(mode)?mode:"slice");
})();
