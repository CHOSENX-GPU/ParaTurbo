// SPDX-License-Identifier: MIT
// Physical samples and overlays. The browser does not infer a flow field.
(() => {
"use strict";
const {$,esc,fmt,mm,sign,pct,number,steps,nice}=PTUI;
const {get,add,mul,sub,cross,norm,unit,clip}=PTGeometry;
const sci=x=>Number.isFinite(x)?x.toExponential(2).replace("e-"," e−"):"—";
const svg=(body,h=132)=>'<svg viewBox="0 0 306 '+h+'" class="plot instrument">'+body+'</svg>';
const path=(p,cl)=>'<path class="'+cl+'" d="M'+p.map(x=>x.map(v=>v.toFixed(2)).join(",")).join("L")+'"/>';
const txt=(x,y,t,a="start")=>'<text text-anchor="'+a+'" x="'+x+'" y="'+y+'">'+esc(t)+'</text>';
const metrics=(...vals)=>'<div class="metrics">'+vals.join("")+'</div>';
const block=(name,body,label="")=>'<section><div class="bar"><h3>'+name+'</h3><small>'+label+'</small></div>'+body+'</section>';
const note=t=>'<div class="note">'+t+'</div>';
const lerp=(a,t)=>{
 const q=t*(a.length-1),i=Math.min(a.length-2,Math.floor(q));return a[i]+(q-i)*(a[i+1]-a[i]);
};
function line(arrays,t,labelL,labelR){
 const all=arrays.flat(),a=Math.min(...all),b=Math.max(...all);
 const x=u=>5+296*u,y=v=>83-64*(v-a)/(b-a||1);
 return svg([20,52,84].map(v=>path([[5,v],[301,v]],"mesh")).join("")+
  arrays.map((r,j)=>path(r.map((v,i)=>[x(i/(r.length-1)),y(v)]),j?"goal":"live")).join("")+
  path([[x(t),14],[x(t),88]],"hair")+
  arrays.map((r,j)=>'<circle r="3" cx="'+x(t)+'" cy="'+y(lerp(r,t))+'" fill="'+(j?"var(--plot)":"var(--peach)")+'"/>').join("")+
  txt(5,106,labelL)+txt(301,106,labelR,"end")+txt(301,11,fmt(b,4),"end"),111);
}
function comb(m){
 const {s,trial:a,idx,family:f,amplitude:t}=m,p=s.record.runtime.patches[f];
 const motion=s.record.runtime.motion(a),end=a.focus==="te",span=idx/(s.ns-1);
 const pos=(k,u,which)=>s.pos(f,k,span,u,which);
 const le=pos(0,0,"base"),te=pos(0,1,"base"),o=end?te:le;
 const X=unit(sub(te,le)),Y=unit(cross(sub(s.pos(f,0,1,0,"base"),s.pos(f,0,0,0,"base")),X));
 const scale=20*252/norm(sub(te,le));
 const F=v=>{
  const q=sub(v,o);return [(end?245:61)+PTGeometry.dot(q,X)*scale,82-PTGeometry.dot(q,Y)*scale];
 };
 let layers="",bars="",peak=0;
 const N=Math.min(24,s.nc-1),r=steps(0,N,N+1).map(x=>end?s.nc-1-x:x);
 for(const version of ["base","current"])for(const side of [0,1]){
  const pol=r.map(j=>F(get(version==="base"?s.base:s.positions,s.at(f,side,idx,j))));
  layers+=path(pol,version==="base"?"base":"live");
  if(version==="base")continue;
  const other=r.map(j=>F(get(s.positions,s.at(f,1-side,idx,j))));
  for(let i=0;i<N;i++){
    const k=p.curvature(span,1-side,p.U[r[i]],motion,t)/1000;
    if(!Number.isFinite(k))continue;
    peak=Math.max(peak,k);
    const [x,y]=pol[i],pr=pol[Math.max(0,i-1)],nxt=pol[i+1];
    const dx=nxt[1]-pr[1],dy=pr[0]-nxt[0];
    const sg=Math.sign(dx*(x-other[i][0])+dy*(y-other[i][1]))||1;
    const v=sg*Math.min(k*8,60)/(Math.hypot(dx,dy)||1);
    bars+=path([[x,y],[x+v*dx,y+v*dy]],"tooth");
  }
 }
 const dx=nice(47/scale);
 return block((end?"尾缘":"前缘")+"曲率梳",svg('<defs><clipPath id="scope"><rect x="0" y="5" width="306" height="138"/></clipPath></defs>'+
  '<g clip-path="url(#scope)">'+bars+layers+'</g>'+path([[6,147],[6,150],[6+scale*dx,150],[6+scale*dx,147]],"ruler")+
  txt(12+scale*dx,153,dx+" mm")+txt(301,153,"峰值 "+fmt(peak,2)+" mm⁻¹","end"),160)+
  note("倍率相对 252 像素弦长。梳长每 1 mm⁻¹ 对应 8 像素，最长 60 像素。"),"20×");
}
function instrument(m){
 const {trial:a,amplitude:t}=m,d=a.detail;
 if(a.instrument==="spindle"){
   const [root,tip]=a.motion.ends_m.map(x=>x.map(([le,te])=>[le*1000,te*1000]));
   const curves=[0,1].map(j=>tip.map(v=>v[j]));
   const pair=(data,k)=>mmText(data.map(x=>x[k]),t);
   function mmText(v,fraction){return sign(lerp(v,fraction),4)}
   return block("端点间距",line(curves,t,"0°",fmt(180*a.motion.angle/Math.PI,1)+"°")+
     metrics(number("叶尖　前缘 / 尾缘",pair(tip,0)+" / "+pair(tip,1),"mm"),
             number("叶根　前缘 / 尾缘",pair(root,0)+" / "+pair(root,1),"mm"))+
     note("曲线取叶尖前缘与尾缘的 17 个转角。负值表示原始截面越过端壁。"),fmt(180*a.motion.angle*t/Math.PI,2)+"°");
 }
 if(a.instrument==="mode"){
   const p=d.raw_roughness_m_inv,h=d.smooth_roughness_m_inv;
   const bar=(k,v)=>'<div class="rough"><span>'+k+'</span><i style="width:'+fmt(100*v/Math.max(h,p),2)+'%"></i><b>'+fmt(v,2)+'</b></div>';
   return block("展向与弦向变化率",bar("POD",p)+bar("H¹",h)+
   note(d.snapshots+" 个扰动样本。平滑长度 "+mm(d.length_m,2)+" mm。方向相邻程度由曲面梯度衡量。"),"m⁻¹");
 }
 if(a.instrument==="gap"){
  const y=d.area_m2.map(x=>1e6*(x-d.area_m2[0]));
  return block("截面通流面积",line([y],t,"0 μm","1 μm")+
   metrics(number("间隙增量",fmt(t,3),"μm"),number("面积变化",sign(lerp(y,t),6),"mm²"),
   number("伴随内积相对差",sci(d.adjoint_rel)))+note("9 个间隙位置插值。图中位移用于标出方向，求积时移动修剪边界。"),"增量 · mm²");
 }
 if(a.instrument==="adjoint"){
   return block("目标变化",metrics(number("线性预测",sci(d.predicted)),number("重新求值",sci(d.improvement)),number("内积相对差",sci(d.adjoint_rel)))+
    note("满幅时的几何目标。量纲为 1，未引入流场。"),"100%");
 }
 if(a.instrument==="inverse"){
   return block("反求两侧相位",metrics(number("交点还原误差",sci(d.recovery_m),"m"))+
    note("通流比给出两侧张角。要定位叶片，还需中弧相位和两侧顺序。"),"100%");
 }
 if(a.instrument==="comb")return comb(m);
 if(d.midpoint_loss_m!==undefined)return block("跨展插值",metrics(number("中点半径差",mm(d.midpoint_loss_m,5),"mm")));
 if(a.instrument==="cage")return block("控制笼",note("在三维图中上下拖动高亮控制点，成组改变位移。保持其余控制点不动。"),d.lattice.length+" × "+d.lattice[0].length);
 return "";
}
function probe2d(m){
 const {s,trial:a,probe:q}=m,f=a.family;
 const points=[];
 const point=(i,j)=>{
   const u=s.at(f,0,i,j),k=s.at(f,1,i,j);
   const p=get(s.positions,u),v=get(s.positions,k);
   return [(p[2]+v[2])*.5,(Math.hypot(p[0],p[1])+Math.hypot(v[0],v[1]))*.5];
 };
 const curve=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
 const edge=[...curve(s.ns,i=>point(i,0)),...curve(s.nc,j=>point(s.ns-1,j)),...curve(s.ns,i=>point(s.ns-1-i,s.nc-1)),...curve(s.nc,j=>point(0,s.nc-1-j))];
 const x=edge.map(x=>x[0]),y=edge.map(x=>x[1]);
 const z0=(Math.min(...x)+Math.max(...x))/2,r0=(Math.min(...y)+Math.max(...y))/2;
 const k=Math.min(258/(Math.max(...x)-Math.min(...x)),145/(Math.max(...y)-Math.min(...y)));
 const pos=([z,r])=>[153+(z-z0)*k,84-(r-r0)*k];
 const lines=[];
 for(let i=0;i<s.ns;i+=4){
   const row=[];
   for(let j=0;j<s.nc;j+=8){
    const h=pos(point(i,j));row.push(h);points.push([...h,i,j]);
   }
   lines.push(path(row,"mesh"));
 }
 for(let j=0;j<s.nc;j+=16)lines.push(path(curve(s.ns,i=>pos(point(i,j))),"mesh"));
 const [cx,cy]=q?pos(q.q.map(x=>x*1000)):[-10,-10];
 m.map={inverse:(x,y)=>[(z0+(x-153)/k)/1000,(r0-(y-84)/k)/1000],points};
 return '<div id="ring-plane" aria-label="在子午面选择圆环位置">'+svg(path(edge.map(pos),"metal-area")+lines.join("")+path([[cx,3],[cx,165]],"hair")+path([[5,cy],[301,cy]],"hair")+
  '<circle cx="'+cx+'" cy="'+cy+'" class="hotspot" r="4"/>'+txt(4,11,"r ↑")+txt(301,165,"z →","end"),170)+'</div>';
}
function probeRead(m){
 const q=m.probe;
 if(!q)return note("此处没有两侧交点。请在叶片内部选择位置。");
 return metrics(number("z / r",mm(q.q[0],2)+" / "+mm(q.q[1],2),"mm"),number("周向通流比 b",fmt(q.b,7)),
   number("法矢　z, θ, r",q.n.map(x=>fmt(x,3)).join("   ")),number("求交残差",sci(q.residual),"m"));
}
function overlay(m,g,c,stroke,mark,label){
 const {s,trial:a,probe:q,amplitude:t}=m;
 const gold=m.light?"#b36318":"#ffcf83",gray=m.light?"#515860":"#f6f7f9",blue=m.light?"#325692":"#9ac8ff";
 if(a.instrument==="spindle"){
  const p=a.motion,lo=p.point.map(x=>1000*x),d=p.axis;
  const ends=[-.12,1.12].map(h=>c.project(add(lo,mul(d,h*norm(sub(s.pos(0,0,1,.5),s.pos(0,0,0,.5)))))));
  stroke(g,ends,"#08090c99",4);stroke(g,ends,gold,1.5,[6,3]);
  for(const [x,y] of ends)mark(g,x,y,4,"#1f1f22",gold,1.5);
 }
 m.grips=[];
 if(a.instrument==="cage"){
  const L=a.detail.lattice,buf=[],f=a.family;
  for(let i=0;i<L.length;i++){
    const row=[];
    for(let j=0;j<L[0].length;j++){
      const u=Math.acos(1-2*j/(L[0].length-1))/Math.PI;
      const p=c.project(s.pos(f,0,i/(L.length-1),u));
      row.push(p);
    }
    buf.push(row);stroke(g,row,gray,.75,[4,3]);
  }
  for(let j=0;j<L[0].length;j++)stroke(g,buf.map(r=>r[j]),gray,.75,[4,3]);
  buf.forEach((row,i)=>row.forEach(([x,y],j)=>{
   const hot=L[i][j].some(x=>x!==0);
   if(hot)m.grips.push([x,y]);
   mark(g,x,y,hot?5:2,hot?gold:"#18191c",hot?"#19191c":gray,1.2);
  }));
 }
 if(!q||!m.ring)return;
 const [z,r]=q.q.map(x=>1000*x);
 const proj=angle=>c.project([r*Math.cos(angle),r*Math.sin(angle),z]);
 const start=Math.atan2(c.eye[1],c.eye[0])-Math.PI/2;
 const arc=from=>steps(from,from+Math.PI,221).map(proj);
 stroke(g,arc(start+Math.PI),gold,.85,[4,5]);
 g.save();g.shadowBlur=10;g.shadowColor=gold;
 stroke(g,arc(start),gold,1.8);g.restore();
 const [p,v]=q.hits.map(h=>h.zrt[2]),phi=(p+v)*.5;
 const sn=Math.sin(phi),cs=Math.cos(phi);
 const [nz,nt,nr]=q.n;
 const normal=[-nt*sn+nr*cs,nt*cs+nr*sn,nz];
 const base=[r*cs,r*sn,z],O=c.project(base);
 const dir=unit(cross(normal,[0,0,1])),other=cross(normal,dir);
 const square=[[-1,-1],[-1,1],[1,1],[1,-1],[-1,-1]].map(([a,b])=>c.project(add(base,mul(add(mul(dir,a),mul(other,b)),19/c.ppm))));
 stroke(g,square,blue,.9);g.fillStyle=blue+"32";g.fill();
 const end=c.project(add(base,mul(normal,56/c.ppm)));
 stroke(g,[O,end],blue,2);
 const theta=Math.atan2(end[1]-O[1],end[0]-O[0]);
 for(const a of [theta-.46,theta+.46])stroke(g,[end,[end[0]-7*Math.cos(a),end[1]-7*Math.sin(a)]],blue,2);
 label(g,"n",end[0]+5,end[1]-5,blue);
 for(const [i,h] of [p,v].entries()){
   const [x,y]=proj(h),side=i?1:-1,col=i?gold:gray;
   mark(g,x,y,3.8,col,"#151519",1.3);
   stroke(g,[[x,y],[x+19*side,y-22],[x+34*side,y-22]],col,1);
   label(g,i?"SS":"PS",x+34*side,y-28,col);
 }
}
window.PTInstruments={instrument,overlay,metrics,block,note,probe2d,probeRead,sci};
})();
