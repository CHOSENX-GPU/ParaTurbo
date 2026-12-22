// SPDX-License-Identifier: MIT
// A CPU depth buffer keeps the same triangles usable on systems without WebGL 2.
// Projecting all instances also allows occlusion-aware picking without a GPU readback.
(() => {
"use strict";
const {dot,get,rot,sub,clip,cross,unit}=PTGeometry;
const {color}=PTUI;
function copies(cam,m,f=0){
 const s=cam.s,count=s.record.counts?.[f]||s.record.count,n=m.view==="row"?count:m.view==="cascade"?Math.min(3,count):1;
 const start=m.view==="cascade"?-Math.floor(n/2):0;
 return Array.from({length:n},(_,i)=>start+i);
}
function project(p,stride,cam,j,ratio=1,store=null,phase=null,shift=0,lo=0,hi=p.length){
 const {s,center,origin,ppm}=cam;
 const angle=-(phase??j*s.pitch),right=rot(cam.right,angle),up=rot(cam.up,angle),eye=rot(cam.eye,angle);
 const x=origin[0]-dot(center,cam.right)*ppm,y=origin[1]+dot(center,cam.up)*ppm,z=-dot(center,cam.eye);
 const q=store||new Float32Array(p.length/stride*3);
 for(let k=lo,i=3*lo/stride;k<hi;k+=stride,i+=3){
   const a=p[k],b=p[k+1],c=p[k+2]+shift;
   q[i]=ratio*(x+ppm*(a*right[0]+b*right[1]+c*right[2]));
   q[i+1]=ratio*(y-ppm*(a*up[0]+b*up[1]+c*up[2]));
   q[i+2]=z+a*eye[0]+b*eye[1]+c*eye[2];
 }
 return q;
}
function pick(cam,m,x,y){
 const {s}=cam;
 const visibleSector=(data,k,phase)=>{
    if(!m.sector)return true;
    const R=Math.hypot(data[k],data[k+1]);
    const a=data[k]*Math.cos(phase)-data[k+1]*Math.sin(phase);
    const b=data[k]*Math.sin(phase)+data[k+1]*Math.cos(phase);
    return a*m.sector[0]+b*m.sector[1]<=R*m.sector[2];
 };
 let best=-Infinity,hit=null;
 const buf=new Float32Array(s.positions.length);
 const test=(p,a,b,c,j,hidden=false)=>{
  const ax=p[a],ay=p[a+1],bx=p[b],by=p[b+1],cx=p[c],cy=p[c+1];
  if(x<Math.min(ax,bx,cx)||x>Math.max(ax,bx,cx)||y<Math.min(ay,by,cy)||y>Math.max(ay,by,cy))return;
  const det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
  if(Math.abs(det)<1e-10)return;
  const t=((x-ax)*(cy-ay)-(y-ay)*(cx-ax))/det;
  const u=((y-ay)*(bx-ax)-(x-ax)*(by-ay))/det;
  if(t<0||u<0||t+u>1)return;
  const v=1-t-u,z=v*p[a+2]+t*p[b+2]+u*p[c+2];
  if(z<=best)return;
  best=z;
  if(hidden){hit=null;return}
  const i=v>=Math.max(u,t)?a:t>=u?b:c;
  const h=i/3;
  hit={i,j,f:Math.floor(h/(2*s.ns*s.nc)),k:Math.floor(h/(s.ns*s.nc))%2,
       row:Math.floor(h/s.nc)%s.ns,column:h%s.nc,z,x:p[i],y:p[i+1]};
 };
 for(let f=0;f<s.nf;f++)for(const j of copies(cam,m,f)){
  if(m.showRow>=0&&f!==m.showRow||m.visible&&!m.visible[f])continue;
  const theta=j*2*Math.PI/(s.record.counts?.[f]||s.record.count)+(m.phases?.[f]??(f?0:m.rotorAngle||0));
  const size=6*s.ns*s.nc;
  const p=project(s.positions,3,cam,j,1,buf,theta,m.shifts?.[f]||0,f*size,(f+1)*size);
  for(let a=f*size;a<(f+1)*size-3*s.nc;a+=3){
   if(m.sector&&!visibleSector(s.positions,a,theta))continue;
   if((a/3+1)%s.nc===0||Math.floor(a/(s.nc*3))%s.ns===s.ns-1)continue;
   const b=a+3*s.nc;
   test(p,a,b,b+3,j);test(p,b+3,a+3,a,j);
  }
 }
 if(hit&&s.hub&&m.hub&&m.view==="row"){
  const {data,faces}=s.hub,p=project(data,9,cam,0);
  for(let k=0;k<faces.length;k+=3)if(visibleSector(data,faces[k]*9,0))test(p,faces[k]*3,faces[k+1]*3,faces[k+2]*3,0,true);
 }
 return hit;
}
const ramps=Object.fromEntries(Object.keys(PTGeometry.palettes).map(key=>[key,Array.from({length:256},(_,k)=>color(k/255,key).slice(4,-1).split(",").map(Number))]));
class Software {
 constructor(canvas){
  this.canvas=canvas;this.ctx=canvas.getContext("2d");
  canvas.dataset.renderer="CPU";
 }
 upload(s){
  this.s=s;
  this.skins=Array.from({length:s.nf},(_,i)=>s.skin(i));
 }
 render(cam,m,moving=false,force=0){
  const {canvas,ctx,s}=this;
  const colors=ramps[m.palette];
  const ratio=force||(moving?.67:Math.min(1.75,Math.max(1.25,devicePixelRatio)));
  const w=Math.max(1,Math.round(cam.width*ratio)),h=Math.max(1,Math.round(cam.height*ratio));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  const z=new Float32Array(w*h).fill(-Infinity);
  const out=ctx.createImageData(w,h),pix=out.data;
  const draw=(skin,j,f)=>{
   const {faces,data}=skin;
   const theta=j*2*Math.PI/(s.record.counts?.[f]||s.record.count)+(m.phases?.[f]??(f?0:m.rotorAngle||0));
   const p=project(data,9,cam,j,ratio,null,theta,m.shifts?.[f]||0);
   const rgb=new Uint8ClampedArray(p.length);
   const heat=f>=0&&!m.metal&&(m.all||((j===0||m.lesson)&&f===m.family));
   const eye=rot(cam.eye,-theta),up=rot(cam.up,-theta),right=rot(cam.right,-theta);
   for(let v=0,k=0;v<data.length;v+=9,k+=3){
    let n=get(data,v+3);
    const ct=dot(eye,n),a=Math.abs(ct);
    const q=dot(n,up)*ct,t=dot(n,right)*ct;
    const band=Math.exp(-((t*2+.13+q-.16*Math.cos(m.shine))**2)/.07);
    const glint=Math.exp(-((q*2-.55)**2)/.02);
    let r=(.28+a*.13+.40*band+.27*glint+.24*(1-a)**2)*(.71+.29*data[v+7]);
    const v0=data[v+7],v1=data[v+8];
    if(f>=0&&m.zebra){
      const sn=Math.sin(m.shine+.41+.17*cam.yaw),cs=Math.cos(m.shine+.41+.17*cam.yaw),a=2*t,b=2*q,d=2*ct*ct-1;
      const phase=6.8*(.64*(a*cs+d*sn)+.28*b+.15*(-a*sn+d*cs))/Math.hypot(.64,.28,.15);
      r=.56+.50*Math.tanh(3*Math.cos(phase*2*Math.PI));
    }
    if(f<0)r*=ct>0?.82:.33;
    const c=heat?colors[clip(Math.round(255*data[v+6]),0,255)]:[195,221,247];
    if(f>=0&&m.grid&&(Math.abs(v0*16-Math.round(v0*16))<.01||Math.abs(v1*24-Math.round(v1*24))<.01))r+=.13;
     const tint=m.assembly&&f>=0?(s.record.units[f].row===m.selected?[1.15,.8,.52]:s.record.units[f].omega?[.8,.91,1]:[.86,.86,.86]):null;
     for(let i=0;i<3;i++)rgb[k+i]=Math.min(255,heat?c[i]*(m.flat?1:.9+.14*r):(.91*c[1]+.09*c[i])*r*(tint?.[i]||1));
   }
   for(let i=0;i<faces.length;i+=3){
    const a=3*faces[i],b=3*faces[i+1],c=3*faces[i+2];
    if(m.sector){
      const x=data[3*a],y=data[3*a+1],t=Math.cos(theta),u=Math.sin(theta);
      if((x*t-y*u)*m.sector[0]+(x*u+y*t)*m.sector[1]>m.sector[2]*Math.hypot(x,y))continue;
    }
    const ax=p[a],ay=p[a+1],bx=p[b],by=p[b+1],cx=p[c],cy=p[c+1];
    const x0=Math.max(0,Math.ceil(Math.min(ax,bx,cx))),x1=Math.min(w-1,Math.floor(Math.max(ax,bx,cx)));
    const y0=Math.max(0,Math.ceil(Math.min(ay,by,cy))),y1=Math.min(h-1,Math.floor(Math.max(ay,by,cy)));
    if(x0>x1||y0>y1)continue;
    const det=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax);
    if(Math.abs(det)<1e-10)continue;
    const sa=data[3*a+7],sb=data[3*b+7],sc=data[3*c+7];
    if(f>=0&&m.hub&&s.hub&&m.view==="row"&&sa+sb+sc===0)continue;
    for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
     const t=((x-ax)*(cy-ay)-(y-ay)*(cx-ax))/det;
     const u=((y-ay)*(bx-ax)-(x-ax)*(by-ay))/det;
     if(t<0||u<0||t+u>1)continue;
     const v=1-t-u,d=v*p[a+2]+t*p[b+2]+u*p[c+2],q=y*w+x;
     if(d<=z[q])continue;
     const mark=j===0&&m.cut&&f===m.family&&Math.abs(v*sa+t*sb+u*sc-m.idx/(s.ns-1))<1.15/(cam.ppm*s.radius*.56);
     z[q]=d;
     for(let k=0;k<3;k++)pix[4*q+k]=mark?255:v*rgb[a+k]+t*rgb[b+k]+u*rgb[c+k];
     pix[4*q+3]=255;
    }
   }
  };
  if(m.hub&&s.hub&&m.view==="row")draw(s.hub,0,-1);
  for(let f=0;f<this.skins.length;f++)if(!(m.showRow>=0&&f!==m.showRow)&&(!m.visible||m.visible[f])){
   for(const j of copies(cam,m,f))draw(this.skins[f],j,f);
  }
  ctx.putImageData(out,0,0);
 }
}
window.PTSoftware={Software,pick,copies};
})();
