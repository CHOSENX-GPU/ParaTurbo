// SPDX-License-Identifier: MIT
// Two-row geometry editor. Results are looked up only at exact experimental coordinates.
(() => {
"use strict";
const {$,esc,fmt,pct,mm,sign,ic,btn,tiny,number,set,hide,active,action,dialog,toast,slider,save,copy,steps}=PTUI;
const {clip,Surface,unit,sub,get,rot,palette,add}=PTGeometry;
const {block,note,metrics,sci}=PTInstruments;
const {key}=PTRestack;
const settings=STAGES.index,stages=settings.stages,nav=settings.navigation;
const defaults={a:20,b:15,t:15,sw:.2,bw:.3,spacing:"mean"};
const m={view:"single",pair:true,play:false,spin:false,chapter:"size",light:false,idx:36,mag:1,
 showRow:-1,hub:true,dials:true,cut:false,outline:true,annotate:false,grid:false,metal:false,zebra:false,
 palette:"copper",family:0,all:false,shine:.10,zoomCut:"full",wiping:false,link:true,rotorAngle:0,rotating:false};
let d={...defaults},engine,serial=0,pending=0,rest=0,anim=0,rotor=0,frozen,amount=1;
document.body.classList.add("axial");
const choose=(i,f=m.family)=>{m.idx=clip(Math.round(i),0,m.s.ns-1);m.family=m.showRow>=0?m.showRow:f;drawCharts();view.request()};
const view=PTView.mount(m,{choose,cutLabel:(i=m.idx)=>pct(i/(m.s.ns-1),1)+" 叶高",overlay});
const fields=PTFieldView.create(m,idx=>{m.idx=idx;view.request()});
const option=(id,t,y)=>btn(id,t,"",y?"chosen":"",null,'aria-pressed="'+y+'"');
const label=(v,plus,minus)=>v?(v>0?plus:minus)+" "+Number(Math.abs(v).toFixed(2))+"°":"";
function title(){
 const a=label(d.a,"前掠","后掠");
 const b=d.b===d.t?label(d.b,"正弯","反弯"):"分端弯曲";
 return [a,b].filter(Boolean).join("　")||"原型";
}
const value=(x,n=2)=>+x.toFixed(n);
const link=(url,text,attr="")=>url?'<a href="'+esc(url)+'" '+attr+'>'+text+'</a>':"";
const reportLink=(path,text,attr)=>Object.keys(m.s.record.results||{}).length?link(m.s.record.id+"/"+path,text,attr):"";
function paths(){
 const id=m.s.record.id,k=key(d),x=k?m.s.record.results?.[k]:null;
 const dir=x?id+"/cases/"+k+"/":"";
 return {x,dir,k};
}
function header(){
 const choices=stages.map(y=>option("machine-"+y.id,y.name,y.id===m.s?.record.id)).join("");
 const home=nav.home||"#";
 set("header",link(home,'<img src="assets/mark.svg" alt=""><b>ParaTurbo</b>','class="brand"')+
  '<nav>'+[["#design_rotor67/B01","设计"],["","弯掠"],["assembly","装配"],["#rotor67/0","改型"],["#gradient/0","曲面匹配"],["#catalog","机型"],["#movies","视频"],["#library","文档"]].map(([q,t])=>q&&nav.home?link(q==="assembly"?home.replace("index.html","assembly.html"):home+q,t):!q?'<span class="here">'+t+'</span>':"").join("")+'</nav>'+
  '<div class="utility">'+tiny("info","参数与符号","info")+tiny("light",m.light?"深色外观":"浅色外观",m.light?"moon":"sun")+'</div>'+
  '<div class="mobile-bar">'+tiny("left","参数","left")+tiny("right","测量","right")+'</div>');
 set("machine",'<div class="segmented">'+choices+'</div>'+tiny("close-side","收起","cross","small-only"));
}
function knob(id,text,lo,hi,step,suffix){
 const val=d[id]*(suffix==="%"?100:1);
 return '<div class="knob" id="box-'+id+'"><div class="bar"><label for="range-'+id+'">'+text+'</label><label class="field"><input type="number" value="'+val+'" min="'+lo+'" max="'+hi+'" step="'+step+'" id="field-'+id+'" aria-label="'+text+'数值">'+suffix+'</label></div>'+
   '<input type="range" value="'+val+'" min="'+lo+'" max="'+hi+'" step="'+step+'" id="range-'+id+'" aria-label="'+text+'"></div>';
}
function controls(){
 set("options",'<div class="group-title bar"><h3>转子</h3><small id="sweep-dir"></small></div>'+
    knob("a","掠角", -30,30,.25,"°")+knob("sw","掠高",10,45,1,"%")+
    '<div class="bar group-title"><h3>静子</h3>'+btn("link","两端联动","","couple",'<i></i>两端联动')+'</div>'+
    knob("b",m.link?"弯角":"根部弯角",-25,25,.25,"°")+knob("t","尖部弯角",-25,25,.25,"°")+
    knob("bw","单端弯高",10,45,1,"%")+
    '<div class="bar group-title"><h3>轴向排距</h3>'+tiny("info","排距约束","info")+'</div><div id="policy" class="segmented"></div><div id="ar-check"></div>'+
    '<div class="bar group-title"><h3>试验矩阵</h3>'+btn("matrix","放大矩阵","","matrix-open","13 × 11 "+ic("expand",13))+'</div>'+
    '<div id="matrix"></div><div class="bar reset-row">'+btn("zero","恢复原型","compare")+btn("default","默认参数","reset")+'</div>');
 hide("box-t",m.link);active(action("link"),m.link);
 set("meridian",'<div class="bar">'+link(nav.guide,"造型方法　"+ic("book",14))+link(nav.matrix,"试验对比",'id="response"')+btn("package","文件与记录","layers")+'</div>');
 renderMatrix();
}
function grid(big){
 let out="";
 for(let b=25;b>=-25;b-=5)for(let a=-30;a<=30;a+=5){
   const tag=key({...d,a,b,t:b,sw:.2,bw:.3,spacing:d.spacing==="datum"?"mean":d.spacing});
   const trial=m.s.record.results?.[tag];
   const label=(a?((a>0?"前":"后")+"掠 "+Math.abs(a)+"°"):"转子原型")+"　"+(b?((b>0?"正":"反")+"弯 "+Math.abs(b)+"°"):"静子原型");
   out+=btn("pick:"+a+":"+b,label,"","dot"+(a===0||b===0?" axis":"")+(a===0&&b===0?" origin":"")+
       (trial?.recovery?" recovered":""),big?(a===0&&b===0?"0":"<i></i>"):"<i></i>",'data-key="'+tag+'"');
 }
 return '<div class="matrix-box"><div class="matrix-y"><span>正</span><span>弯</span><span>反</span></div><div class="matrix-grid">'+out+
  '</div><div class="matrix-x"><span>后掠</span><span>0</span><span>前掠</span></div></div>';
}
function renderMatrix(){set("matrix",grid(false))}
function sync(){
 for(const id of ["a","b","t","sw","bw"]){
   const q=value(d[id]*(id.length===2?100:1),3);
   slider($("range-"+id),q);
   if(document.activeElement!==$("field-"+id))$("field-"+id).value=q;
 }
 set("sweep-dir",d.a===0?"原型":d.a>0?"前掠":"后掠");
 set("policy",option("policy-mean","等均值",d.spacing==="mean")+option("policy-matched","逐层配距",["matched","aspect"].includes(d.spacing))+option("policy-datum","定中展",d.spacing==="datum"));
 const measured=!!m.s.record.results?.C_F05_S00;
 const enabled=!!key({...d,spacing:"matched"})&&!m.play;
 const compensated=d.spacing==="aspect";
 set("ar-check",measured?btn("compensate","逐层配距并控制展弦比","","couple",'<i></i>补偿展弦比',('aria-pressed="'+compensated+'" '+(enabled?"":"disabled"))) + '<em>'+(compensated?"角度已补偿":"限矩阵点")+'</em>':"");
 const {k}=paths();
 if($("response")&&k)$("response").href=nav.matrix+"#"+[m.s.record.id,d.a,d.b,d.spacing==="aspect"?"C":d.spacing==="matched"?"L":"M"].join("/");
 if($("response")&&!k)$("response").href=nav.matrix+"#"+m.s.record.id;
 for(const el of document.querySelectorAll(".matrix-grid .live"))el.classList.remove("live");
 if(k)for(const el of document.querySelectorAll('[data-key="'+k+'"]'))el.classList.add("live");
}
function headline(){
 const r=m.s.record;
 set("headline",'<h1>'+title()+'</h1><p>'+esc(r.name)+'　转子 '+r.counts[0]+' 片　静子 '+r.counts[1]+' 片</p>');
 set("camera",'<div class="segmented">'+[["single","叶对"],["cascade","叶列"],["row","整级"]].map(([k,t])=>option("view-"+k,t,k===m.view)).join("")+'</div>');
}
function toolbar(){
 set("tools",tiny("reset","复位镜头 · R","focus")+tiny("spin","环视 · O","orbit")+tiny("outline","原型轮廓 · B","compare")+
  tiny("wipe","分屏对照 · W","layers")+tiny("grid","参数线 · G","mesh")+tiny("material","材质 · M","finish")+'<i></i>'+
  tiny("snap","保存图片","capture")+tiny("focus","专注模式 · F",m.focus?"shrink":"expand"));
 for(const k of ["spin","outline","grid","focus"])active(action(k),m[k]);
 active(action("wipe"),m.wiping);
 set("transport",'<div class="dock">'+tiny("play","播放改型 · 空格",m.play?"pause":"play","play")+
   '<span class="transport-label">原型</span><input id="progress" aria-label="改型进度" type="range" min="0" max="1000"><b class="readout" id="morph"></b><i></i>'+
   (m.view==="row"?tiny("rotate","慢转转子",m.rotating?"pause":"rotor")+
    '<label class="mag"><select id="speed" aria-label="动画转速">'+[2,5,10,20].map(v=>'<option value="'+v+'" '+((m.rate||5)===v?"selected":"")+'>'+v+' rpm</option>').join("")+'</select>'+ic("down",14)+'</label>':
   '<label class="mag"><select id="mag" aria-label="显示倍率">'+[1,2,3,5].map(v=>'<option value="'+v+'" '+(m.mag===v?"selected":"")+'>'+(v===1?"实际":"放大")+" ×"+v+'</option>').join("")+'</select>'+ic("down",14)+'</label>')+'</div>');
 set("tabs",option("tab-size","尺寸",m.chapter==="size")+option("tab-section","叶型",m.chapter==="section")+(nav.fields?option("tab-field","几何场",m.chapter==="field"):"")+option("tab-audit","核对",m.chapter==="audit")+tiny("close-side","收起","cross","small-only"));
 set("actions",btn("download","导出 geomTurbo","download","primary")+tiny("package","文件与记录","layers"));
 slider($("progress"),amount*1000);set("morph",pct(amount,0));
}
const xy=points=>points.map(p=>p.map(v=>v.toFixed(2)).join(",")).join("L");
const stroke=(p,cl)=>'<path class="'+cl+'" d="M'+xy(p)+'"/>';
const labelAt=(x,y,v,anchor="start")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+esc(v)+'</text>';
function stack(){
 const [A,B]=m.active.curves;
 const n=A.length,scale=110/Math.max(1,Math.ceil(Math.max(...A.map(v=>Math.abs(v.dz)),...B.map(v=>Math.abs(v.arc)))));
 const X=k=>151+k*scale,Y=i=>9+(n-1-i)*126/(n-1);
 let art=steps(0,n-1,5).map(v=>stroke([[9,Y(v)],[297,Y(v)]],"mesh")).join("");
 for(const x of [41,151,261])art+=stroke([[x,7],[x,136]],x===151?"zero":"mesh");
 const dot=(x,c)=>'<circle cx="'+x+'" cy="'+Y(m.idx)+'" r="3.2" fill="'+c+'"/>';
 art+=stroke(A.map((p,i)=>[X(p.dz),Y(i)]),"r-path")+stroke(B.map((p,i)=>[X(p.arc),Y(i)]),"s-path")+
    stroke([[10,Y(m.idx)],[296,Y(m.idx)]],"guide-edge")+dot(X(A[m.idx].dz),"var(--peach)")+dot(X(B[m.idx].arc),"var(--sky)");
 const max=+fmt(110/scale,1);
 return '<svg class="plot section-hit" viewBox="0 0 302 160" aria-label="积叠位移分布，上端为叶尖">'+art+
    labelAt(41,154,"−"+max,"middle")+labelAt(151,154,0,"middle")+labelAt(261,154,"+"+max,"middle")+'</svg>';
}
function passage(){
 const {s,mag}=m;
 const [hub,tip]=s.record.walls;
 const k=Math.min(287/(hub.at(-1)[0]-hub[0][0]),128/(Math.max(...tip.map(v=>v[1]))-Math.min(...hub.map(v=>v[1]))));
 const cx=(hub[0][0]+hub.at(-1)[0])*.5,cy=(Math.max(...tip.map(v=>v[1]))+Math.min(...hub.map(v=>v[1])))*.5;
 const F=([z,r])=>[151+k*(z-cx),76-k*(r-cy)];
 let art=[hub,tip].map(a=>stroke(a.map(F),"wall")).join("");
 for(const f of [0,1]){
   const outline=(delta)=>{
     const p=(i,j)=>{
        const q=s.at(f,0,i,j),x=get(s.base,q),v=get(s.delta,q);
        const [a,b,z]=delta?add(x,v):x;return F([z,Math.hypot(a,b)]);
     };
     const seq=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
     return [...seq(s.ns,i=>p(i,0)),...seq(s.nc,j=>p(s.ns-1,j)),...seq(s.ns,i=>p(s.ns-1-i,s.nc-1)),...seq(s.nc,j=>p(0,s.nc-1-j)),p(0,0)];
   };
   art+=stroke(outline(true),f?"s-body":"r-body")+stroke(outline(false),"base");
 }
 const step=PTUI.nice(50/k);
 return '<svg viewBox="0 0 302 166" class="plot">'+art+stroke([[6,156],[6,159],[6+step*k,159],[6+step*k,156]],"ruler")+labelAt(11+step*k,162,step+" mm")+labelAt(296,162,"z →","end")+'</svg>';
}
function drawCharts(){
 const {x,dir,k}=paths(),{s,active:q}=m;
 const A=q.curves[0][m.idx],B=q.curves[1][m.idx];
 const sub=x?(x.reader?"细网回读":x.ok?"已回读":"另有加密版"):"待回读";
 if(m.chapter==="field")fields.show(k);
 else if(m.chapter==="section"){
   const pick='<div class="segmented">'+option("row-0","转子",m.family===0)+option("row-1","静子",m.family===1)+'</div>';
   set("details",block("截面",pick+sectionPlot()+'<input id="eta" type="range" aria-label="叶高" min="0" max="'+(s.ns-1)+'">',pct(m.idx/(s.ns-1),1))+
     block("积叠位移",stack(), "mm")+metrics(number("轴向 Δz",sign(A.dz,4),"mm"),number("周向 rΔθ",sign(B.arc,4),"mm"))+
     note("截面以原型弦线为横轴，纵横等比例。色图和曲线使用实际位移。"));
   slider($("eta"),m.idx);
 }else if(m.chapter==="audit"){
   const basis=m.s.record;
   const R=basis.rows[0],S=basis.rows[1];
   set("details",block("原型",metrics(...basis.rows.map((z,i)=>number(i?"静子角速度":"转子角速度",z.omega==null?"待定":fmt(z.omega,3),"rad/s")),
     number("转子叶尖间隙",mm(R.tipGap?.[0]||0,3),"mm"),number("静子叶根间隙",mm(S.hubGap?.[0]||0,3),"mm"))+
    (R.rpm===0&&R.omega?note("几何文件的转速字段为 0。计算工况按 case.toml 的角速度设置。"):""))+
   (x?block("几何回读",metrics(number("坐标误差",sci(x.read),"m"),number("往返误差",sci(x.inv),"m"),
     number("端壁求交残差",sci(x.ssi),"m"),number("平均排距变化",sign(x.delta,4),"μm"),number("最大局部排距变化",fmt(x.dist,4),"mm"),
     number("转子展弦比变化",sign(x.ar[0],4),"%"),number("静子展弦比变化",sign(x.ar[1],4),"%"))+
     note((x.dense?"排距取 2,049 个叶高，展弦比用 233 点积分，轴向区间按每侧 257 × 513 点估算。":"两排分别检查 9 个叶高，最小排距取 129 个叶高。")+(x.warn.some(v=>v)?"前缘曲率有提示，详见记录。":""))+
     (x.reader?note("原始截面保持不变。网格工具将每侧弦向分辨率从 128 加密到 256 后，二阶导数检查通过。"):"")+
     (x.corr?note("两排增加周向剪切。转子 "+sign(x.corr.slopes_rad_m[0],6)+" rad/m，静子 "+sign(x.corr.slopes_rad_m[1],6)+" rad/m。"):"")+
     (x.recovery?note("原文件的延伸段二阶导数检查超限。加密静子后通过，独立对照最大差 "+fmt(x.max_um,3)+" μm。"):"")+
     '<div class="files-line">'+(x.reader?link(dir+"reader256.json","加密回读",'target="_blank"'):"")+link(dir+"check.json","初次回读 "+ic("outward",13),'target="_blank"')+'</div>',sub):
     block("自定参数",note("请导出并重新读入，检查端壁、喉道和排距。参数不在预计算矩阵内。")))+
     block("来源",note("原型 SHA-256")+'<code class="hash">'+esc(s.record.sha)+'</code>'+note("仅限本机研究使用。几何核对不包含流场验证。")));
 }else{
   const vals=x?metrics(number("平均排距",fmt(x.gap,4),"mm"),number("最小同叶高排距",fmt(x.min,4),"mm"),number(x.dense?"型面轴向区间":"边缘轴向区间",fmt(x.plane,4),"mm"),x.dense?number("区间中点 z",fmt(x.middle,4),"mm"):"",
    number("转子最小喉道",fmt(x.throat[0],3),"mm"),number("静子最小喉道",fmt(x.throat[1],3),"mm")):
    metrics(number("最小同叶高排距",fmt(Math.min(...q.gap),3),"mm"),number("边缘轴向区间",fmt(q.plane,3),"mm"));
   set("details",block("积叠位移",'<div class="dual-key"><span>转子　Δz</span><span>静子　rΔθ</span></div>'+stack()+
    '<div class="bar data-row"><small>'+pct(m.idx/(s.ns-1),1)+' 叶高</small><b>'+sign(A.dz,3)+'</b><b>'+sign(B.arc,3)+'</b></div>',"mm")+
    block("子午面",passage(), "z, r　/　mm")+
    block("排距与喉道",vals+(q.plane<=0?note("没有空余的平直级间接口，请调整掠角或掠高。"):x?.recovery?note("本组有加密交换文件，详见核对。"):""),x?sub:"预览 · 41 截面"));
 }
 action("download").disabled=q.plane<=0||Math.min(...q.gap)<=0;
}
function sectionPlot(){
 return '<div class="bar cut-toolbar">'+PTPlots.miniKey(false)+'<div class="segmented">'+[["full","全弦"],["le","前缘"],["te","尾缘"]].map(([k,t])=>option("cut-"+k,t,m.zoomCut===k)).join("")+'</div></div>'+PTPlots.section(m).html;
}
function overlay(g,c,line,mark,text){
 if(m.view==="row"||m.wiping||c.width<375||!m.active)return;
 const {s}=m;
 for(const f of [0,1]){
   const xy=(k,i,j,base=false)=>c.project(get(base?s.base:s.positions,s.at(f,k,i,j)));
   const ink=f?(m.light?"#32547a":"#acd3fb"):(m.light?"#945529":"#f6c18d");
   if(m.outline&&f!==m.family){
     for(const j of [0,s.nc-1])line(g,Array.from({length:s.ns},(_,i)=>xy(0,i,j,true)),m.light?"#292e33":"#e3e4e9",1,[4,3]);
     for(const j of [0,1])for(const i of [0,s.ns-1])line(g,Array.from({length:s.nc},(_,n)=>xy(j,i,n,true)),m.light?"#292e33":"#e3e4e9",1,[4,3]);
   }
   if(m.view==="single"){
     const [x,y]=xy(0,s.ns-1,Math.floor(s.nc*.5)),tx=x+(f?20:-20),ty=y-30;
     if(ty>10&&ty<c.height-14){
       line(g,[[x,y],[tx,ty+3]],ink,.9);mark(g,x,y,2,ink);
       text(g,f?"静子":"转子",tx,ty,ink,"center",12);
     }
   }
 }
}
function corrected(law){
 const {results}=m.s.record;
 if(law.spacing!=="aspect")return law;
 const data=results[key(law)]?.corr;
 if(data)return {...law,correction:data};
 if(law.intermediate&&amount>0&&amount<1&&frozen.spacing==="aspect"){
   const f=results[key(frozen)]?.corr;
   if(f)return {...law,correction:{...f,offset_m:f.offset_m*amount,slopes_rad_m:f.slopes_rad_m.map(x=>x*amount)}};
 }
 return law;
}
function redraw(fast=false,initial=false){
 pending=0;clearTimeout(rest);
 const q=engine.preview(corrected(d),m.active?.delta);
 const s=m.s;
 m.active=q;m.trial={delta:q.delta,peak:q.peak||1,key:key(d)||"custom",title:title()};
 s.set(m.trial,m.mag);
 view.upload(initial,fast);
 if(fast&&!m.play)rest=setTimeout(()=>view.request(),140);
 sync();headline();drawCharts();
 slider($("progress"),amount*1000);set("morph",pct(amount,0));
 const bars=($("scene").dataset.renderer==="WebGL2"?['#595b61,#986c4a,#efbb87','#595b61,#5878a2,#afdcf5']:[palette(m.palette).join(",")]);
 set("legend",m.metal?"":'<small>位移　mm</small>'+bars.map((g,j)=>'<div class="key-row"><span>'+(j?"S":"R")+'</span><i style="background:linear-gradient(90deg,'+g+')"></i></div>').join("")+'<div class="bar"><small>0</small><small>'+fmt(s.peak,3)+'</small></div>');
 const form=[m.s.record.id,...[d.a,d.b,d.t,d.sw,d.bw].map(q=>value(q,5)),d.spacing].join("/");
 if(!m.play){try{history.replaceState(null,"","#"+form)}catch{}}
 $("bench").dataset.record=s.record.id;$("bench").dataset.program=key(d)||"custom";
}
function request(){if(!pending)pending=requestAnimationFrame(()=>redraw(true))}
function stop(){
 if(anim)cancelAnimationFrame(anim);anim=0;
 if(m.play){m.play=false;action("play").innerHTML=ic("play");redraw()}
}
function pose(t){
 amount=t;
 const amp=x=>t===1?x:Math.atan(Math.tan(x*Math.PI/180)*t)*180/Math.PI;
 d={...frozen,a:amp(frozen.a),b:amp(frozen.b),t:amp(frozen.t),intermediate:t>0&&t<1};
}
function animate(){
 if(m.play){stop();return}
 if(!amount&&!frozen.a&&!frozen.b&&!frozen.t)frozen={...defaults};
 m.play=true;action("play").innerHTML=ic("pause");
 const init=Math.acos(1-2*amount),start=performance.now();
 const tick=time=>{
   if(!m.play)return;
   if(!document.hidden){pose(.5-.5*Math.cos(init+.00115*(time-start)));redraw(true)}
   anim=requestAnimationFrame(tick);
 };
 anim=requestAnimationFrame(tick);
}
function spinRotor(on){
 cancelAnimationFrame(rotor);m.rotating=on;
 m.rotorAngle=0;
 if(!on){view.request();return}
 let t=performance.now();
 const tick=now=>{
  if(!m.rotating)return;
  const omega=m.s.record.rows[0].omega;
  if(!document.hidden){m.rotorAngle+=(now-t)*Math.PI/30000*(m.rate||5)*Math.sign(omega||1);view.render(true)}
  t=now;rotor=requestAnimationFrame(tick);
 };
 rotor=requestAnimationFrame(tick);
}
function change(p,continuous=false){
 stop();d={...d,...p,intermediate:false};
 if(d.spacing==="aspect"&&!key(d)){d.spacing="matched";toast("当前参数在矩阵外，保留逐层配距，关闭展弦比补偿")}
 amount=1;frozen={...d};
 if(continuous)request();else redraw();
}
function chooseMatrix(a,b){
 m.link=true;controls();change({a,b,t:b,sw:.2,bw:.3,spacing:d.spacing==="datum"?"mean":d.spacing});
}
function readHash(){
 const [k,a,b,t,w,h,s]=location.hash.slice(1).split("/");
 const choice=stages.find(x=>x.id===k)||stages[0];
 const values=[a,b,t,w,h].map(Number);
 if(values.every(Number.isFinite)&&Math.abs(a)<=30&&Math.abs(b)<=25&&Math.abs(t)<=25&&w>=.1&&w<=.45&&h>=.1&&h<=.45&&["mean","datum","matched","aspect"].includes(s)){
   d={a:+a,b:+b,t:+t,sw:+w,bw:+h,spacing:s};m.link=d.b===d.t;
 }
 frozen={...d};return choice.id;
}
async function open(id){
 const token=++serial;
 stop();spinRotor(false);view.spin(false);
 hide("busy",false);
 try{
   const store=await PTRestack.load(id);if(token!==serial)return;
   engine=store;m.active=null;m.s=new Surface(engine.d);
   const s=m.s,j=s.at(0,0,20,80),az=Math.atan2(s.base[j+1],s.base[j]);
   s.axes={eye:[-Math.sin(az),Math.cos(az),0],up:[Math.cos(az),Math.sin(az),0]};s.az=az;
   m.rotorAngle=0;
   header();controls();toolbar();redraw(false,true);
   hide("busy",true);
 }catch(error){$("busy").textContent=error.message;console.error(error)}
}
function info(){
 dialog("弯掠定义",'<div class="content sheet"><h3>转子　轴向掠</h3><p>沿 +z 流动。正值表示叶尖相对中展向上游移动，负值表示后掠。掠高从叶尖向内计。</p>'+
  '<h3>静子　周向弯</h3><p>正弯时两端朝吸力面移动，反弯朝压力面移动。两端可分开调节。角度按原型参考高度上的增量斜率换算。</p>'+
  '<h3>排距</h3><p>等均值保持平均轴向排距。逐层配距对静子施加相同的轴向位移。定中展只移动掠高范围内的转子截面。</p>'+
  '<p>补偿展弦比仅用于矩阵点。它会调节两排的周向角度斜率，改变安装角和金属角。曲线显示指定的弯掠量，三维叶片含补偿。</p><p>位移作用于原始测点。预览按 41 个相对叶高绘制，预设方案的核对值取自文件回读。</p>'+
  link(nav.guide,"算法与例题 "+ic("outward",14),'target="_blank"')+'</div>',"filedialog");
}
function showGrid(){
 dialog("弯掠组合",'<div class="content"><h3>'+esc(m.s.record.name)+'</h3><p>横向为转子掠角，纵向为静子弯角。相邻两点相差 5°。每次选取会恢复 20% 掠高和 30% 单端弯高。</p>'+
   grid(true)+'<div class="bar"><span id="pick-name">选择一组角度</span>'+link($("response")?.href,"比较各组指标 ↗")+reportLink("matrix.csv","下载矩阵 "+ic("download",14),'download')+'</div></div>',"pick-dialog");
}
function parameters(){
 const x=m.s.record.rows;
 return {publish:false,confidential:true,parent_sha256:m.s.record.sha,axis:"+Z",length_unit:"m",angular_speed_unit:"rad/s",
   omega_rad_s:x.map(q=>q.omega),sweep_deg:d.a,bow_deg:d.b,tip_bow_deg:d.t,sweep_span:d.sw,bow_span:d.bw,spacing:d.spacing==="aspect"?"matched":d.spacing,correction:corrected(d).correction};
}
function code(){
 return 'from paraturbo.design import StageStacking, StackingLaw\nimport paraturbo as pt\n\nsrc = pt.read("case.toml")\nstage = StageStacking(src)\nlaw = StackingLaw(\n    sweep_deg='+d.a+', bow_deg='+d.b+',\n    tip_bow_deg='+d.t+',\n    sweep_span='+d.sw+', bow_span='+d.bw+',\n    spacing="'+(d.spacing==="aspect"?"matched":d.spacing)+'",\n)\nnew = stage.apply(law'+(d.spacing==="aspect"?", correction=stage.compensate(law)":"")+')\npt.export.write_case(new, "derived")';
}
function packageDialog(){
 stop();
 const {x,k,dir}=paths(),id=m.s.record.id;
 dialog("几何文件",'<div class="content sheet"><h3>'+esc(m.s.record.name+"　"+title())+'</h3>'+
   '<p>'+(x?esc(k)+"　坐标与源文件同为米。":"自定参数由浏览器计算，尚未独立回读。")+'</p><div class="files-line">'+
   btn("download","geomTurbo","download","quick")+btn("parameters","参数 JSON","download","quick")+
   (x?link(dir+"case.toml","工况清单",'download')+link(dir+"check.json","核对记录",'target="_blank"'):"")+'</div>'+
   (x?.recovery?'<p>原始转接的静叶延伸段触发二阶导数检查。可另取保留全部原站位的加密文件。</p>'+btn("exchange","加密版 geomTurbo","download","quick")+link(dir+"exchange/check.json","加密版核对记录",'target="_blank"'):"")+
   (m.s.record.rows[0].rpm===0&&m.s.record.rows[0].omega?'<p>原几何的转速字段为零，工况按清单设置。转子角速度 '+fmt(m.s.record.rows[0].omega,6)+' rad/s。</p>':"")+
   '<div class="bar"><h3>从原型复现</h3>'+tiny("code","复制代码","copy")+'</div><pre>'+esc(code())+'</pre>'+
   '<div class="files-line">'+reportLink("matrix.csv","试验矩阵 CSV",'download')+reportLink("summary.json","全组结果",'target="_blank"')+
   (nav.fields?link(id+"/angles.csv","金属角 CSV","download")+(x?link(dir+"section_fields.npz","几何场 NPZ","download"):""):"")+
   link(nav.guide,"方法与误差",'target="_blank"')+link(nav.verify,"复核与批量取件",'target="_blank"')+'</div>'+note("仅限本机使用。几何检查独立于网格质量和 CFD 收敛。")+'</div>',"filedialog");
}
window.PTBlocks=Object.create(null);
const blockCache=new Map();
async function blockBytes(key){
 if(!/^[a-f0-9]{64}$/.test(key))throw new Error("无效的文件索引");
 if(blockCache.has(key))return blockCache.get(key);
 if(!PTBlocks[key])await new Promise((ok,no)=>{
   const el=document.createElement("script");el.src="blocks/"+key+".js";
   el.onload=()=>{el.remove();ok()};el.onerror=()=>{el.remove();no(new Error("数据文件不完整"))};document.head.appendChild(el);
 });
 const bytes=PTKernel.binary(PTBlocks[key]);delete PTBlocks[key];
 const unpacked=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
 if(blockCache.size>8)blockCache.delete(blockCache.keys().next().value);
 blockCache.set(key,unpacked);
 return unpacked;
}
async function download(extra=false){
 stop();if(pending){cancelAnimationFrame(pending);redraw()}
 if(action("download").disabled){toast("请先检查轴向间距");return}
 const {x,k,dir}=paths(),id=m.s.record.id;
 if(x?.parts){
    const stem=id+"_"+k+(extra?"_exchange":"");
    try{
      const parts=await Promise.all((extra?x.extra:x.parts).map(blockBytes));
      const blob=new Blob(parts,{type:"application/octet-stream"});
      if(crypto?.subtle){
        const check=await crypto.subtle.digest("SHA-256",await blob.arrayBuffer());
        const hash=Array.from(new Uint8Array(check),v=>v.toString(16).padStart(2,"0")).join("");
        if(hash!==(extra?x.other:x.hash))throw new Error("文件校验失败");
      }
      save(blob,stem+".geomTurbo");
    }catch(error){toast(error.message);console.error(error)}
 }else{
    const body=engine.export(corrected(d));
    const label=[d.a,d.b,d.t,d.sw,d.bw].map(q=>value(q,4)).join("_");
    save(new Blob([body],{type:"application/octet-stream"}),id+"_"+(k||label+"_"+d.spacing)+".geomTurbo");
 }
}
function dispatch(cmd){
 const [kind,q]=cmd.split("-");
 if(kind==="machine"){open(q);return}
 if(m.chapter==="field"&&fields.dispatch(cmd,paths().k))return;
 if(cmd.startsWith("pick:")){
    const [,a,b]=cmd.split(":");if($("dialog").open)$("dialog").close();
    chooseMatrix(Number(a),Number(b));return;
 }
 if(kind==="view"){stop();spinRotor(false);view.spin(false);m.view=q;m.mag=1;view.reset();headline();toolbar();redraw();return}
 if(kind==="policy"){change({spacing:q});renderMatrix();sync();return}
 if(kind==="tab"){m.chapter=q;m.cut=q==="section"||q==="field";toolbar();drawCharts();view.request();return}
 if(kind==="row"){choose(m.idx,Number(q));return}
 if(kind==="cut"){m.zoomCut=q;drawCharts();return}
 switch(cmd){
 case "compensate":change({spacing:d.spacing==="aspect"?"matched":"aspect"});renderMatrix();sync();break;
 case "default":m.link=true;controls();change(defaults);break;
 case "zero":stop();pose(0);redraw();break;
 case "play":animate();break;
 case "link":m.link=!m.link;controls();change(m.link?{t:d.b}:{});break;
 case "light":m.light=!m.light;document.body.classList.toggle("light",m.light);header();view.request();break;
 case "matrix":showGrid();break;
 case "package":packageDialog();break;
 case "parameters":save(new Blob([JSON.stringify(parameters(),null,2)],{type:"application/json"}),m.s.record.id+"_"+(key(d)||"custom")+".json");break;
 case "code":copy(code());break;
 case "info":info();break;
 case "download":download();break;
 case "exchange":download(true);break;
 case "wipe":m.wiping=!m.wiping;toolbar();view.request();break;
 case "close":$("dialog").close();break;
 case "left":case "right":document.body.dataset.side=cmd;hide("shade",false);break;
 case "close-side":document.body.dataset.side="";hide("shade",true);break;
 case "focus":m.focus=!m.focus;document.body.classList.toggle("focus",m.focus);toolbar();break;
 case "snap":view.snap();break;
 case "reset":view.reset();break;
 case "outline":case "grid":m[cmd]=!m[cmd];active(action(cmd),m[cmd]);view.request();break;
 case "material":m.zebra=m.metal&&!m.zebra;m.metal=m.zebra||!m.metal;redraw();break;
 case "spin":view.spin(!m.spin);break;
 case "rotate":spinRotor(!m.rotating);toolbar();break;
 }
}
document.addEventListener("click",e=>{
 const cmd=e.target.closest("[data-do]")?.dataset.do;
 if(cmd)dispatch(cmd);
 if(e.target===$("shade"))dispatch("close-side");
 if(e.target===$("dialog")){
  const b=e.target.getBoundingClientRect();
  if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)$("dialog").close();
 }
});
function adjust(field){
 const id=field.id.split("-")[1],n=clip(+field.value,+field.min,+field.max);
 if(!Number.isFinite(n))return;
 change({[id]:id.length===2?n*.01:n,...(id==="b"&&m.link?{t:n}:{})},true);
}
document.addEventListener("input",e=>{
 const field=e.target,n=Number(field.value);
 if(field.id.startsWith("range-"))adjust(field);
 if(field.id==="progress"){stop();pose(n/1000);request()}
 if(field.id==="eta")choose(n);
 if(field.id==="mag"){m.mag=n;redraw()}
 if(field.id==="speed")m.rate=n;
});
document.addEventListener("change",e=>{if(e.target.id.startsWith("field-")){adjust(e.target);e.target.blur()}});
let hit=false;
function trace(e){
 const r=document.querySelector(".section-hit")?.getBoundingClientRect();
 if(!r)return;
 choose(clip(1-((e.clientY-r.top)*160/r.height-9)/126)*(m.s.ns-1));
}
document.addEventListener("pointerdown",e=>{if(e.target.closest?.(".section-hit")){hit=true;trace(e)}});
document.addEventListener("pointermove",e=>{
 if(hit)trace(e);
 const el=e.target.closest?.(".dot");
 if(el&&$("pick-name"))$("pick-name").textContent=el.title;
});
for(const k of ["pointerup","pointercancel","blur"])window.addEventListener(k,()=>{hit=false});
document.addEventListener("keydown",e=>{
 if(["INPUT","SELECT","BUTTON"].includes(e.target.tagName)||$("dialog").open)return;
 if(e.key==="Escape"){dispatch("close-side");if(m.focus)dispatch("focus");return}
 const cmd=({r:"reset",b:"outline",o:"spin",m:"material",w:"wipe",g:"grid",f:"focus"," ":"play"})[e.key.toLowerCase()];
 if(cmd){e.preventDefault();dispatch(cmd)}
});
open(readHash());
})();
