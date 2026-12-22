// SPDX-License-Identifier: MIT
// Orthographic scientific charts. Cross-sections and meridians use one scale for both axes.
(() => {
"use strict";
const {dot,sub,add,mul,unit,norm,get,cross,clip,palette}=PTGeometry;
const {$,esc,fmt,mm,pct,steps,nice,color,ic}=PTUI;
const xy=p=>p.map(x=>Number(x).toFixed(2)).join(",");
const path=(pts,close=false)=>"M"+pts.map(xy).join("L")+(close?"Z":"");
const stroke=(pts,cl="",tail="")=>'<path class="'+cl+'" d="'+path(pts)+'" '+tail+'/>';
const text=(x,y,label,anchor="start",cl="")=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cl+'">'+esc(label)+'</text>';
const circle=(x,y,r,cl)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" class="'+cl+'"/>';
const svg=(w,h,title,body,id="",cl="")=>'<svg viewBox="0 0 '+w+' '+h+'" role="img" aria-label="'+esc(title)+'" '+(id?'id="'+id+'"':"")+' class="plot '+cl+'"><title>'+esc(title)+'</title>'+body+'</svg>';
const fill=(p,cl)=>'<path d="'+path(p,true)+'" class="'+cl+'"/>';
function bounds(pts){
 let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
 for(const [x,y] of pts){x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y)}
 return {x0,x1,y0,y1,cx:(x0+x1)/2,cy:(y0+y1)/2,w:Math.max(1e-9,x1-x0),h:Math.max(1e-9,y1-y0)};
}
function bar(x,y,s,label){
 return stroke([[x,y-2],[x,y+2],[x,y],[x+s,y],[x+s,y-2],[x+s,y+2]],"ruler")+text(x+s+6,y+3,label);
}
function section(m,w=306,h=146){
 const {s,idx,family:f,zoomCut:mode}=m;
 const at=(k,j,u)=>s.at(f,k,clip(j,0,s.ns-1),u);
 const node=(i)=>get(s.base,i);
 const le=node(at(0,idx,0)),te=node(at(0,idx,s.nc-1));
 const ex=unit(sub(te,le));
 const v=sub(node(at(0,idx+1,0)),node(at(0,idx-1,0)));
 const ey=unit(cross(v,ex));
 let worst=0,where=0;
 const sectionCurves=[];
 for(const points of [s.base,s.positions,...(s.target?[s.goal]:[])]){
  const pts=[];
  for(let k=0;k<2;k++)for(let j=0;j<s.nc;j++){
    const i=at(k,idx,k?s.nc-1-j:j);
    const p=sub(get(points,i),le),r=s.levels[i/3]*s.ceiling;
    if(r>worst){worst=r;where=pts.length}
    pts.push([dot(p,ex),dot(p,ey)]);
  }
  pts.push(pts[0]);sectionCurves.push(pts);
 }
 const ref=sectionCurves[0],trial=sectionCurves[1],end=mode==="te";
 const edges=mode==="le"||end;
 const sel=end?s.nc-1:0;
 const all=sectionCurves.flat(),box=bounds(all);
 let scale=Math.min((w-27)/box.w,(h-58)/box.h);
 let center=[box.cx,box.cy];
 if(edges){
   const focus=sectionCurves.flatMap(points=>points.filter((p,j)=>{
     const u=(j<s.nc?j:Math.max(0,2*s.nc-j-1))/(s.nc-1);
     return end?u>=.94:u<=.06;
   }));
   const r=bounds(focus);
   scale=Math.min((w-44)/r.w,(h-53)/r.h);
   center=[r.cx,r.cy];
 }
 const F=p=>[w/2+(p[0]-center[0])*scale,h/2-4-(p[1]-center[1])*scale];
 const px=nice(58/scale),dx=scale*px;
 const [ox,oy]=F([0,0]);
 let grid="";
 for(let x=((ox%dx)+dx)%dx;x<w;x+=dx)grid+=stroke([[x,19],[x,h-24]],"mesh");
 for(let y=19+(((oy-19)%dx)+dx)%dx;y<=h-24;y+=dx)grid+=stroke([[5,y],[w-5,y]],"mesh");
 const [ref2,current,goal]=sectionCurves.map(q=>q.map(F));
 const a=F(ref[where]),b=F(trial[where]);
 const svgId=w>500?"big-cut":"small-cut";
 const over=edges&&Math.hypot(a[0]-b[0],a[1]-b[1])>6&&where===sel?
   stroke([a,b],"beam")+circle(...a,2.8,"base-dot")+circle(...b,2.8,"mark-dot"):"";
 const art='<defs><clipPath id="'+svgId+'"><rect x="3" y="17" width="'+(w-6)+'" height="'+(h-39)+'"/></clipPath></defs>'+
   grid+'<g clip-path="url(#'+svgId+')">'+fill(current,"tint")+stroke(ref2,"base")+
   stroke(current,"live")+(goal?stroke(goal,"goal"):"")+over+'</g>'+
   text(5,12,!edges?"LE":end?"尾缘 · TE":"前缘 · LE")+
   text(w-5,12,edges?"局部等比例":"TE","end")+
   bar(6,h-10,dx,+px.toPrecision(5)+" mm")+text(w-4,h-7,"位移 ×"+m.mag,"end",m.mag>1?"amber":"");
 return {html:svg(w,h,"基准弦方向正投影，横纵等比例",art),worst};
}
function meridian(s,w=200,h=84){
 const r=s.record;
 if(!r.walls?.length||!r.rows?.length)return "";
 const box=bounds([...r.walls.flat(),...r.rows.flatMap(q=>q[3])]);
 const k=Math.min((w-12)/box.w,(h-24)/box.h);
 const F=([z,r])=>[w/2+(z-box.cx)*k,h/2-9-(r-box.cy)*k];
 const ink=r.rows.map(([i,j,,points])=>fill(points.map(F),i===r.index?j?"splitter":"row-active":"row-other")).join("");
 const walls=r.walls.map(v=>stroke(v.map(F),"wall")).join("");
 const sc=nice(Math.min(88,w*.24)/k);
 return svg(w,h,"基准子午投影，当前叶排以绿色标出",ink+walls+bar(5,h-7,sc*k,+sc.toPrecision(4)+" mm")+text(w-4,h-4,"z →","end"));
}
function profile(arrays,marker,opt={}){
 const {w=306,h=110,limit=null,fromZero=true,digits=2,id="profile",short=false,target="span",xRight="100%",xLeft="0",name="展向分布"}=opt;
 const all=arrays.flat().filter(Number.isFinite);
 if(!all.length)return "";
 const max=Math.max(...all,limit??-Infinity),min=Math.min(...all,limit??Infinity,fromZero?0:Infinity);
 const range=Math.max(max-min,1e-9);
 const l=short?1:4,r=short?1:5,t=short?2:19,b=short?2:21;
 const k=(h-b-t)/range,F=x=>l+(w-l-r)*x,Y=v=>h-b-(v-min)*k;
 const curve=a=>a.map((v,i)=>[F(i/Math.max(a.length-1,1)),Y(v)]);
 const pos=F(clip(marker));
 let content="";
 if(!short){
   for(const q of [0,.5,1])content+=stroke([[l,Y(min+q*range)],[w-r,Y(min+q*range)]],"mesh");
   for(const q of [.25,.5,.75])content+=stroke([[F(q),t],[F(q),h-b]],"mesh");
   content+=text(l,11,fmt(max,digits))+text(l,h-5,xLeft)+text(w-r,h-5,xRight,"end");
   if(!fromZero)content+=text(w-r,11,"min "+fmt(min,digits),"end");
 }
 if(limit!=null)content+=stroke([[l,Y(limit)],[w-r,Y(limit)]],"threshold");
 for(const [i,a] of arrays.entries()){
   const pts=curve(a),main=i===arrays.length-1;
   if(main)content+=fill([[l,h-b],...pts,[w-r,h-b]],"tint");
   content+=stroke(pts,main?"live":opt.second==="train"?"goal":"base");
 }
 const ind=arrays.at(-1);
 const y=Y(ind[Math.round(clip(marker)*(ind.length-1))]);
 const head=(x,y)=>'<g class="head" transform="translate('+x+' 0)">'+
   stroke([[0,t-3],[0,h-b+2]],"hair")+circle(0,y,5.2,"halo-dot")+circle(0,y,3,"mark-dot")+'</g>';
 content+=head(pos,y);
 const safe=!short?'<rect class="hot" width="'+w+'" height="'+h+'" data-plot="'+target+'" data-left="'+l+'" data-width="'+(w-l-r)+'"/>':"";
 return svg(w,h,name,content+safe,id);
}
function motif(values,peak){
 if(!values?.length)return "";
 const pts=values.map((v,i)=>[1+28*i/(values.length-1),13-11*v/Math.max(peak,1e-12)]);
 return svg(30,15,"展向最大位移",fill([[1,14],...pts,[29,14]],"motif-fill")+stroke(pts,"motif-line"),"","motif");
}
function chip(type,label){return '<span class="key '+type+'">'+esc(label)+'</span>'}
function miniKey(goal){return '<div class="keys">'+chip("dashed","基准")+chip("solid","当前")+(goal?chip("orange","目标"):"")+'</div>'}
function convergence(m,w=306,h=127){
 const records=m.s.record.tests,idx=m.i;
 const hold=records.map(a=>a.holdout_m*1000),train=records.map(a=>a.train_m*1000);
 return profile([train,hold],idx/(hold.length-1),{id:"converge",second:"train",target:"step",h,w,xRight:"迭代 "+(hold.length-1),digits:3,name:"训练与留出采样 RMS，单位毫米"});
}
function rowSection(s,f,idx){
 const vals=[];
 for(let j=0;j<s.ns;j++){
  let r=0;
  for(let k=0;k<2;k++)for(let i=0;i<s.nc;i++)r=Math.max(r,s.levels[s.at(f,k,j,i)/3]*s.ceiling);
  vals.push(r);
 }
 return vals;
}
window.PTPlots={section,profile,meridian,motif,chip,miniKey,convergence,rowSection};
})();
