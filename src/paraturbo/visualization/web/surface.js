// SPDX-License-Identifier: MIT
// Orthographic camera, indexed blade skins and flat caps. Coordinates are in mm.
(() => {
"use strict";
const pi = Math.PI, tau = pi * 2, clip = (x,a=0,b=1) => Math.max(a, Math.min(b,x));
const add=(a,b)=>a.map((x,i)=>x+b[i]), sub=(a,b)=>a.map((x,i)=>x-b[i]);
const mul=(a,x)=>a.map(k=>k*x), mix=(a,b,t)=>a.map((v,i)=>v*(1-t)+b[i]*t);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const norm=a=>Math.hypot(...a), unit=a=>mul(a,1/(norm(a)||1));
const rot=(a,t)=>[a[0]*Math.cos(t)-a[1]*Math.sin(t),a[0]*Math.sin(t)+a[1]*Math.cos(t),a[2]];
const turn=(v,axis,t)=>add(add(mul(v,Math.cos(t)),mul(cross(axis,v),Math.sin(t))),mul(axis,dot(axis,v)*(1-Math.cos(t))));
const get=(v,k)=>[v[k],v[k+1],v[k+2]];
const mean=arr=>mul(arr.reduce((a,b)=>add(a,b),[0,0,0]),1/arr.length);
const smooth=t=>t*t*t*(t*(t*6-15)+10);
const palettes={
 copper:["#493b3c","#7b4737","#ae5834","#db793e","#f4ac69","#ffe5b6"],
 ice:["#283454","#314d83","#446eb3","#6994d1","#9abfea","#d2ebff"],
 mist:["#38445e","#576781","#758ca2","#9baeb3","#d3c6a8","#ffddab"],
 spectrum:["#375da8","#238eb7","#28c7c3","#96ebcc","#ffe594","#ff803c"]
};
function palette(name){return palettes[name]||palettes.ice}
function rgb(hex){return [1,3,5].map(i=>parseInt(hex.slice(i,i+2),16))}

class Surface {
 constructor(record) {
  this.record=record;
  const decode=data=>{
   const s=atob(data), a=new Uint8Array(s.length);
   for(let i=0;i<s.length;i++)a[i]=s.charCodeAt(i);
   return new Float32Array(a.buffer);
  };
  this.decode=decode;
  [this.nf,,this.ns,this.nc]=record.shape;
  this.base=ArrayBuffer.isView(record.xyz)?record.xyz:decode(record.xyz);
  this.target=record.target?decode(record.target):null;
  this.pitch=tau/record.count;
  this.center=mean(Array.from({length:this.ns},(_,s)=>this.centerOf(s)));
  const root=this.centerOf(0),tip=this.centerOf(this.ns-1);
  const up=unit(sub(tip,root));
  const le=this.pos(0,0,.5,0,"base"),te=this.pos(0,0,.5,1,"base");
  this.axes={up,eye:unit(cross(sub(te,le),up))};
  this.az=Math.atan2(this.center[1],this.center[0]);
  // View the broad side for either stagger convention. No RPM inference.
  const tangent=[-Math.sin(this.az),Math.cos(this.az),0];
  this.facing=dot(tangent,this.axes.eye)*this.axes.eye[2]>0?-1:1;
  this.hubRatio=Math.hypot(root[0],root[1])/Math.max(1e-8,Math.hypot(tip[0],tip[1]));
  this.radius=0;this.zlo=Infinity;this.zhi=-Infinity;
  for(let i=0;i<this.base.length;i+=3){
    this.radius=Math.max(this.radius,Math.hypot(this.base[i],this.base[i+1]));
    this.zlo=Math.min(this.zlo,this.base[i+2]);this.zhi=Math.max(this.zhi,this.base[i+2]);
  }
  this.axisCenter=[0,0,(this.zhi+this.zlo)/2];
  this.hub=this.hubSkin(record.walls?.[0]);
 }
 // A cropped surface of revolution, with no assumed shaft, spinner or disk.
 hubSkin(wall){
  if(!wall?.length)return null;
  // Crop in arc length. An axial bounding box would include a radial diffuser.
  const arc=[0];
  for(let j=1;j<wall.length;j++)arc.push(arc[j-1]+norm(sub(wall[j],wall[j-1])));
  function nearest(p){
   const zr=[p[2],Math.hypot(p[0],p[1])];
   let best=Infinity,location=0;
   for(let j=1;j<wall.length;j++){
    const a=wall[j-1],b=wall[j],v=sub(b,a),d=sub(zr,a);
    const t=clip((d[0]*v[0]+d[1]*v[1])/Math.max(1e-15,v[0]**2+v[1]**2));
    const dist=norm(sub(zr,mix(a,b,t)));
    if(dist<best){best=dist;location=arc[j-1]+t*(arc[j]-arc[j-1])}
   }
   return location;
  }
  function sample(q){
   const i=Math.max(1,arc.findIndex(x=>x>=q));
   return mix(wall[i-1],wall[i],clip((q-arc[i-1])/Math.max(1e-12,arc[i]-arc[i-1])));
  }
  const ends=[];
  for(let f=0;f<this.nf;f++)for(const u of [0,1])ends.push(nearest(this.pos(f,0,0,u,"base")));
  const a=Math.min(...ends),b=Math.max(...ends);
  const pad=(b-a)*.08,lo=Math.max(0,a-pad),hi=Math.min(arc.at(-1),b+pad);
  if(hi<=lo)return null;
  const track=this.record.allRows?wall:[sample(lo),...wall.filter((p,i)=>arc[i]>lo&&arc[i]<hi),sample(hi)];
  if(track.length<2)return null;
  const data=[],faces=[],steps=240;
  for(let j=0;j<track.length;j++){
   const [z,r]=track[j],prev=track[Math.max(0,j-1)],next=track[Math.min(track.length-1,j+1)];
   for(let i=0;i<steps;i++){
    const x=Math.cos(tau*i/steps),y=Math.sin(tau*i/steps);
    const dz=next[0]-prev[0],dr=next[1]-prev[1];
    data.push(r*x,r*y,z,...unit([dz*x,dz*y,-dr]),0,j/(track.length-1),i/steps);
    const a=j*steps+i,b=j*steps+(i+1)%steps;
    if(j)faces.push(a,b,b-steps,b-steps,a-steps,a);
   }
  }
  return {data:new Float32Array(data),faces:new Uint32Array(faces),rings:track.length,steps};
 }
 at(f,k,s,u){return 3*(((f*2+k)*this.ns+s)*this.nc+u)}
 centerOf(s) {
  const points=[];
  for(let u=0;u<this.nc;u++)points.push(get(this.base,this.at(0,0,s,u)));
  return mean(points);
 }
 pos(f,k,s,u,kind="current"){
  const a=clip(s)*(this.ns-1),b=clip(u)*(this.nc-1);
  const j=Math.min(Math.floor(a),this.ns-2),i=Math.min(Math.floor(b),this.nc-2);
  const data=kind==="base"?this.base:kind==="goal"?this.goal:this.positions;
  const row=v=>mix(get(data,this.at(f,k,v,i)),get(data,this.at(f,k,v,i+1)),b-i);
  return mix(row(j),row(j+1),a-j);
 }
 set(trial,mag,amount=1){
  if(this.trial!==trial){
   this.trial=trial;this.delta=ArrayBuffer.isView(trial.delta)?trial.delta:this.decode(trial.delta);
   const a=this.delta,b=this.target;
   this.peakIndex=0;
   this.peak=0;this.levels??=new Float32Array(a.length/3);
   this.ceiling=this.record.ceiling||trial.peak||1;
   this.envelope=Array.from({length:this.ns},()=>0);
   for(let i=0;i<a.length;i+=3){
    const r=b?Math.hypot(a[i]-b[i],a[i+1]-b[i+1],a[i+2]-b[i+2]):Math.hypot(a[i],a[i+1],a[i+2]);
    this.levels[i/3]=r/this.ceiling;
    const s=Math.floor(i/(3*this.nc))%this.ns;
    this.envelope[s]=Math.max(this.envelope[s],r);
    if(r>this.peak){this.peakIndex=i;this.peak=r}
   }
   if(b)this.goal=this.base.map((q,i)=>q+mag*b[i]);
  }
  this.mag=mag;this.amount=amount;
  this.positions??=new Float64Array(this.base.length);
  for(let i=0;i<this.base.length;i++)this.positions[i]=this.base[i]+mag*amount*this.delta[i];
  if(this.target)this.goal=this.base.map((q,i)=>q+mag*this.target[i]);
 }
 skin(f) {
  const {ns,nc,positions:p,levels:v}=this;
  // Fixed topology, streamed positions and normals. Keep all end caps.
  this.meshes??=[];
  let mesh=this.meshes[f],build=!mesh;
  if(!mesh){
   const vertices=2*ns*nc+4*nc+2*ns,quads=2*(ns-1)*(nc-1)+2*(nc-1)+ns-1;
   mesh=this.meshes[f]={data:new Float32Array(vertices*9),faces:new Uint32Array(quads*6)};
  }
  const {data,faces}=mesh;
  let w=0,b=0;
  function pair(i,j,k,l){faces[b++]=i;faces[b++]=j;faces[b++]=k;faces[b++]=k;faces[b++]=l;faces[b++]=i}
  function vertex(i,x,y,z,s,u){
   data[w++]=p[i];data[w++]=p[i+1];data[w++]=p[i+2];
   data[w++]=x;data[w++]=y;data[w++]=z;
   data[w++]=v[i/3];data[w++]=s/(ns-1);data[w++]=u/(nc-1);
  }
  for(let k=0;k<2;k++)for(let s=0;s<ns;s++){
   let row=this.at(f,k,s,0),side=(k?-1:1)*ns*nc*3;
   for(let u=0;u<nc;u++){
    const i=row+3*u,low=s>0?i-3*nc:i,high=s<ns-1?i+3*nc:i;
    let l=u>0?i-3:i,h=u<nc-1?i+3:i;
    if((u===0||u===nc-1)&&(p[i]-p[i+side])**2+(p[i+1]-p[i+side+1])**2+(p[i+2]-p[i+side+2])**2<1e-10){
     if(u)h=l+side;else l=h+side;
    }
    const dx=p[high]-p[low],dy=p[high+1]-p[low+1],dz=p[high+2]-p[low+2];
    const a=p[h]-p[l],d=p[h+1]-p[l+1],e=p[h+2]-p[l+2];
    const x=dy*e-dz*d,y=dz*a-dx*e,z=dx*d-dy*a;
    const factor=(k?-1:1)/(Math.sqrt(x*x+y*y+z*z)||1);
    vertex(i,x*factor,y*factor,z*factor,s,u);
    if(build&&s+1<ns&&u+1<nc){
     const j=(k*ns+s)*nc+u;
     pair(j,j+nc,j+nc+1,j+1);
    }
   }
  }
  const cap=(n,location)=>{
   const j=w/9;
   for(let t=0;t<n;t++){
    const [s,u]=location(t),[s1,u1]=location(clip(t+1,0,n-1)),[s0,u0]=location(clip(t-1,0,n-1));
    const a=this.at(f,0,s,u),i=this.at(f,1,s,u);
    const direction=sub(get(p,this.at(f,0,s1,u1)),get(p,this.at(f,0,s0,u0)));
    let across=sub(get(p,a),get(p,i));
    if(norm(across)<1e-6){
      const [r,c]=location(t?n-2:1);
      across=sub(get(p,this.at(f,0,r,c)),get(p,this.at(f,1,r,c)));
    }
    const [x,y,z]=unit(cross(direction,across));
    vertex(a,x,y,z,s,u);vertex(i,x,y,z,s,u);
    const base=j+2*t;
    if(t&&build)pair(base-2,base-1,base+1,base);
   }
  };
  for(const s of [0,ns-1])cap(nc,u=>[s,u]);
  cap(ns,s=>[s,nc-1]);
  return mesh;
 }
}
class Camera{
 constructor(surface){
  this.reset(surface);
 }
 reset(surface){
  this.s=surface;
  this.yaw=0;this.tilt=0;this.zoom=1;this.pan=[0,0];this.view="row";
 }
 frame(view,width,height){
  const s=this.s,orbit=view==="row";
  if(s.assemblyFrame)return s.assemblyFrame(this,width,height);
  let cameraUp,eye,center;
  const radial=s.record.isH;
  if(orbit){
    const a=s.az+s.facing*(radial?.62:.45)+this.yaw;
    const b=clip((radial?.57:.71-.54*clip(s.hubRatio-.47)) + this.tilt,-1.5,1.53);
    const c=Math.cos(a),d=Math.sin(a);
    eye=[Math.sin(b)*c,Math.sin(b)*d,-Math.cos(b)];
    cameraUp=[Math.cos(b)*c,Math.cos(b)*d,Math.sin(b)];
    cameraUp=turn(cameraUp,eye,this.roll??s.facing*(radial?-.25:-.43));
    center=s.axisCenter;
  }else{
    eye=turn(s.axes.eye,s.axes.up,this.yaw+(s.record.counts?0:view==="cascade"?-.76:.4));
    const right=unit(cross(s.axes.up,eye));
    const lift=this.tilt+(s.record.counts?.32:radial?.16:.18);
    eye=turn(eye,right,lift);
    cameraUp=turn(turn(s.axes.up,right,lift),eye,s.record.counts?-.09:radial?-.3:.13);
    center=s.center;
  }
  this.right=unit(cross(cameraUp,eye));this.up=unit(cross(eye,this.right));
  this.eye=eye;this.center=center;this.radius=s.radius;
  const left=width*.5,cy=height*(orbit?.518:.514);
  this.origin=[left+this.pan[0],cy+this.pan[1]];
  if(orbit){
    this.ppm=Math.min(width*.925/(2*s.radius),height*.86/((radial?1.99:1.79)*s.radius));
  }else{
    const v=this.extents(view==="cascade"?[-1,0,1]:[0]);
    const k=Math.min(width*(radial?.85:.87)/v.width,height*.78/v.height);
    this.ppm=k;this.center=add(center,add(mul(this.right,v.cx),mul(this.up,v.cy)));
  }
  this.ppm*=this.zoom;
  this.width=width;this.height=height;
  return this;
 }
 extents(copies) {
  let x0=Infinity,x1=-Infinity,y0=Infinity,y1=-Infinity;
  const s=this.s;
  for(const i of copies){
   const a=-i*s.pitch,rx=rot(this.right,a),uy=rot(this.up,a);
   for(let k=0;k<s.base.length;k+=3){
    const x=s.base[k]*rx[0]+s.base[k+1]*rx[1]+s.base[k+2]*rx[2];
    const y=s.base[k]*uy[0]+s.base[k+1]*uy[1]+s.base[k+2]*uy[2];
    x0=Math.min(x0,x);x1=Math.max(x1,x);y0=Math.min(y0,y);y1=Math.max(y1,y);
   }
  }
  return {width:x1-x0,height:y1-y0,cx:(x1+x0)/2-dot(this.center,this.right),cy:(y1+y0)/2-dot(this.center,this.up)};
 }
 project(p){
  const q=sub(p,this.center);
  return [this.origin[0]+dot(q,this.right)*this.ppm,this.origin[1]-dot(q,this.up)*this.ppm,dot(q,this.eye)];
 }
 matrix(){
  const x=mul(this.right,2*this.ppm/this.width),y=mul(this.up,2*this.ppm/this.height),z=mul(this.eye,-.33/this.radius);
  const u=2*this.origin[0]/this.width-1,v=1-2*this.origin[1]/this.height;
  return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,u-dot(this.center,x),v-dot(this.center,y),-dot(this.center,z),1]);
 }
}
window.PTGeometry={Surface,Camera,unit,add,sub,mul,mix,turn,rot,get,dot,norm,cross,clip,mean,smooth,palette,palettes,rgb};
})();
