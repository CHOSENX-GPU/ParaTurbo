// SPDX-License-Identifier: MIT
// Small Float64 tensor evaluator shared by the offline loader and analytical probes.
(() => {
"use strict";
function binary(text){
 const raw=atob(text),a=new Uint8Array(raw.length);
 for(let i=0;i<a.length;i++)a[i]=raw.charCodeAt(i);
 return a;
}
function floats(s){return new Float64Array(binary(s).buffer)}
function basis(axis,x,limit="right"){
 const p=axis.degree,t=axis.nodes,n=t.length-p-1;
 let a=p,b=n;
 while(b-a>1){
  const k=(a+b)>>1;
  if(t[k]<x||(limit==="right"&&t[k]===x))a=k;else b=k;
 }
 if(x===t[n])a=n-1;
 const w=new Float64Array(p+1),d=new Float64Array(p+1),h=new Float64Array(p+1);
 w[0]=1;
 for(let j=1;j<=p;j++){
  for(let i=j-1;i>=0;i--){
   const l=t[a+i+1-j],r=t[a+i+1],den=r-l;
   const z=w[i],g=d[i],f=j*z/den,h2=j*g/den;
   w[i+1]+=z*(x-l)/den;w[i]=z*(r-x)/den;
   d[i+1]+=f;d[i]=-f;
   h[i+1]+=h2;h[i]=-h2;
  }
 }
 return {i:a-p,w,d,h};
}
function coefficients(field,n,m){
 const out=new Float64Array(n*m*3);
 field.components.forEach((q,d)=>{
  if(!q)return;
  if(q.raw){
    const v=floats(q.raw);for(let i=0;i<v.length;i++)out[3*i+d]=v[i];
  }else if(q.sparse){
    const v=floats(q.sparse);for(let i=0;i<v.length;i+=3)out[3*(m*v[i]+v[i+1])+d]=v[i+2];
  }else{
    const x=floats(q.left),y=floats(q.right);
    for(let i=0;i<n;i++)for(let k=0;k<q.rank;k++){
     const a=x[i*q.rank+k],b=k*m,offset=i*m;
     for(let j=0;j<m;j++)out[3*(offset+j)+d]+=a*y[b+j];
    }
  }
 });
 // Shared LE coefficients are one degree of freedom, even after compression.
 for(let i=0;i<n;i++)for(let d=0;d<3;d++)out[3*((i+1)*m-1)+d]=out[3*m*i+d];
 return out;
}
function spindle(p){
 const [a,b,c]=p.axis,O=p.point;
 return (v,amount,target,offset)=>{
  const x=v[0]-O[0],y=v[1]-O[1],z=v[2]-O[2],s=Math.sin(p.angle*amount),k=2*Math.sin(p.angle*amount/2)**2;
  const i=b*z-c*y,j=c*x-a*z,l=a*y-b*x;
  target[offset]=s*i+k*(b*l-c*j);
  target[offset+1]=s*j+k*(c*i-a*l);
  target[offset+2]=s*l+k*(a*j-b*i);
 };
}
class Patch {
 constructor(spec,ns,nc){
  [this.rows,this.cols]=spec.shape;
  this.control=floats(spec.control);
  this.weights=spec.weights?floats(spec.weights):null;
  this.span={degree:spec.span.degree,nodes:floats(spec.span.knots)};
  this.chord={degree:spec.chord.degree,nodes:floats(spec.chord.knots)};
  this.end=this.chord.nodes.at(-1);
  this.S=Array.from({length:ns},(_,i)=>basis(this.span,i/(ns-1)));
  this.U=Array.from({length:nc},(_,i)=>(1-Math.cos(Math.PI*i/(nc-1)))/2);
  this.C=[this.U.map(t=>basis(this.chord,this.end-t)),this.U.map(t=>basis(this.chord,t,"left"))];
  this.base=this.grid(this.control);
 }
 grid(control){
  const ns=this.S.length,nc=this.U.length,cols=this.cols,weights=this.weights;
  const out=new Float64Array(6*ns*nc);
  for(let j=0;j<ns;j++){
   const s=this.S[j];
   for(let side=0;side<2;side++)for(let i=0;i<nc;i++){
    const t=this.C[side][i],o=3*((side*ns+j)*nc+i),base=3*(cols*s.i+t.i);
    const x0=control[base],y0=control[base+1],z0=control[base+2];
    let x=0,y=0,z=0,den=0;
    for(let a=0;a<s.w.length;a++){
     const first=cols*(a+s.i)+t.i;
     for(let b=0;b<t.w.length;b++){
       const k=first+b,r=3*k,w=s.w[a]*t.w[b]*(weights?weights[k]:1);
       den+=w;x+=w*(control[r]-x0);y+=w*(control[r+1]-y0);z+=w*(control[r+2]-z0);
     }
    }
    out[o]=x0+x/den;out[o+1]=y0+y/den;out[o+2]=z0+z/den;
   }
  }
  return out;
 }
 jet(s,u,motion,amount){
  const A=basis(this.span,s),B=basis(this.chord,u,u===1?"left":"right");
  const C=this.control,F=motion?.control;
  const y=new Float64Array(16);
  const o=3*(this.cols*A.i+B.i);
  const value=k=>C[k]+(F?amount*F[k]:0);
  const origin=[value(o),value(o+1),value(o+2)];
  for(let i=0;i<A.w.length;i++)for(let j=0;j<B.w.length;j++){
    const id=(A.i+i)*this.cols+B.i+j;
    const w=this.weights?this.weights[id]:1;
    const b=[A.w[i]*B.w[j]*w,A.d[i]*B.w[j]*w,A.w[i]*B.d[j]*w,A.w[i]*B.h[j]*w];
    for(let a=0;a<4;a++){
     y[4*a+3]+=b[a];
     for(let l=0;l<3;l++)y[4*a+l]+=b[a]*(value(3*id+l)-origin[l]);
    }
  }
  const out=[[],[],[],[]];
  for(let l=0;l<3;l++){
   const x=y[l]/y[3];out[0][l]=x+origin[l];
   for(let i=1;i<3;i++)out[i][l]=(y[4*i+l]-x*y[4*i+3])/y[3];
   out[3][l]=(y[12+l]-x*y[15]-2*y[11]*out[2][l])/y[3];
  }
  if(!motion?.axis)return out;
  const [z,r,t]=out[0],sn=Math.sin(t),cs=Math.cos(t);
  const p=[r*cs,r*sn,z],delta=[0,0,0];
  motion.rotate(p,amount,delta,0);
  const x=p[0]+delta[0],v=p[1]+delta[1],R=Math.hypot(x,v);
  let theta=Math.atan2(v,x);theta+=Math.round((t-theta)/(Math.PI*2))*Math.PI*2;
  out[0]=[z+delta[2],R,theta];
  for(let i=1;i<3;i++){
    const [dz,dr,dt]=out[i],a=dr*cs-r*dt*sn,b=dr*sn+r*dt*cs;
    motion.rotate([a+motion.point[0],b+motion.point[1],dz+motion.point[2]],amount,delta,0);
    const dx=a+delta[0],dy=b+delta[1];
    out[i]=[dz+delta[2],(x*dx+v*dy)/R,(x*dy-v*dx)/(R*R)];
  }
  return out.slice(0,3);
 }
 curvature(span,side,t,motion,amount){
   // Normal curvature of a fixed-material section in physical XYZ, in 1/m.
   // Rigid rotations preserve that curvature.
   const jet=this.jet(span,side?this.end-t:t,motion.axis?null:motion,amount);
   const r=jet[0][1],[z,x,b]=jet[2],[zz,rr,aa]=jet[3];
   const y=r*b,xx=rr-r*b*b,yy=2*x*b+r*aa;
   const speed=Math.hypot(x,y,z);
   return Math.hypot(y*zz-z*yy,z*xx-x*zz,x*yy-y*xx)/speed**3;
 }
}
function prepare(patch,program){
 if(program.axis)return {...program,rotate:spindle(program)};
 const control=coefficients(program,patch.rows,patch.cols);
 return {control,grid:patch.grid(control)};
}
function evaluate(delta,patch,motion,a,offset){
 const x=patch.base,d=motion.grid;
 if(motion.axis){
  const [u,v,w]=motion.axis,[ox,oy,oz]=motion.point;
  const k=2*Math.sin(.5*motion.angle*a)**2,s=Math.sin(motion.angle*a);
  for(let i=0;i<x.length;i+=3){
   const r=x[i+1],t=x[i+2],X=r*Math.cos(t)-ox,Y=r*Math.sin(t)-oy,Z=x[i]-oz;
   const dx=v*Z-w*Y,dy=w*X-u*Z,dz=u*Y-v*X;
   delta[offset+i]=1000*(s*dx+k*(v*dz-w*dy));
   delta[offset+i+1]=1000*(s*dy+k*(w*dx-u*dz));
   delta[offset+i+2]=1000*(s*dz+k*(u*dy-v*dx));
  }
  return;
 }
 for(let i=0;i<x.length;i+=3){
  const r=x[i+1],t=x[i+2],dr=a*d[i+1],theta=a*d[i+2];
  const c=Math.cos(t),s=Math.sin(t),sin=Math.sin(theta),cm1=-2*Math.sin(theta/2)**2;
  delta[offset+i]=1000*(dr*(c*(1+cm1)-s*sin)+r*(c*cm1-s*sin));
  delta[offset+i+1]=1000*(dr*(s*(1+cm1)+c*sin)+r*(s*cm1+c*sin));
  delta[offset+i+2]=1000*a*d[i];
 }
}
function ring(patch,motion,amount,span,chord,count,query=null){
 const xy=[patch.jet(span,chord,motion,amount)[0],patch.jet(span,patch.end-chord,motion,amount)[0]];
 const goal=query||[(xy[0][0]+xy[1][0])/2,(xy[0][1]+xy[1][1])/2];
 const hits=[];
 for(let side=0;side<2;side++){
  let a=span,b=side?patch.end-chord:chord;
  const lower=side?patch.end-1:0;
  let hit;
  for(let loop=0;loop<=24;loop++){
   const [p,s,t]=patch.jet(a,b,motion,amount);
   const x=p[0]-goal[0],y=p[1]-goal[1],det=s[0]*t[1]-s[1]*t[0],residual=Math.max(Math.abs(x),Math.abs(y));
   if(!Number.isFinite(det)||Math.abs(det)<=64*Number.EPSILON*(s[0]**2+t[0]**2+s[1]**2+t[1]**2))return null;
   if(residual<1e-15){
    hit={zrt:p,a,b,residual,iterations:loop,gradient:[(s[2]*t[1]-t[2]*s[1])/det,(s[0]*t[2]-t[0]*s[2])/det]};break;
   }
   a=Math.max(0,Math.min(1,a-(t[1]*x-t[0]*y)/det));
   b=Math.max(lower,Math.min(lower+1,b-(s[0]*y-s[1]*x)/det));
  }
  if(!hit)return null;hits.push(hit);
 }
 const [p,s]=hits,thickness=Math.abs(s.zrt[2]-p.zrt[2]);
 const b=1-thickness*count/(2*Math.PI);
 if(b<=0)return null;
 const g=[0,1].map(k=>(p.gradient[k]+s.gradient[k])*.5),n=[-goal[1]*g[0],1,-goal[1]*g[1]],norm=Math.hypot(...n);
 return {q:goal,hits,b,n:n.map(v=>v/norm),residual:Math.max(p.residual,s.residual),thickness};
}
class Runtime{
 constructor(record){
  this.record=record;
  const [nf,,ns,nc]=record.shape;
  this.patches=record.nets.map(spec=>new Patch(spec,ns,nc));
  this.base=new Float64Array(nf*ns*nc*6);
  this.patches.forEach((p,j)=>{
   const x=p.base,offset=j*x.length;
   for(let i=0;i<x.length;i+=3){
    this.base[offset+i]=x[i+1]*Math.cos(x[i+2])*1000;
    this.base[offset+i+1]=x[i+1]*Math.sin(x[i+2])*1000;
    this.base[offset+i+2]=x[i]*1000;
   }
  });
  this.cache=new Map();
 }
 motion(program){
  const id=program.motion;
  if(!this.cache.has(id)){
   if(this.cache.size>=6)this.cache.delete(this.cache.keys().next().value);
   this.cache.set(id,prepare(this.patches[program.family],id));
  }
  return this.cache.get(id);
 }
 at(program,amount,output){
  const delta=output||new Float64Array(this.base.length);
  if(output)delta.fill(0);
  const patch=this.patches[program.family];
  evaluate(delta,patch,this.motion(program),amount,patch.base.length*program.family);
  return delta;
 }
 probe(program,amount,s,u,query=null){
  return ring(this.patches[program.family],this.motion(program),amount,s,u,this.record.count,query);
 }
}
async function decode(data){
 if(data.compression!=="deflate")return data;
 const bytes=binary(data.data);
 const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));
 const raw=await new Response(stream).arrayBuffer();
 if(raw.byteLength!==data.bytes)throw new Error("文件长度不符，请重新编译");
 if(globalThis.crypto?.subtle){
    const digest=await crypto.subtle.digest("SHA-256",raw);
    if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,"0")).join("")!==data.sha256)throw new Error("文件校验失败");
 }
 return JSON.parse(new TextDecoder().decode(raw));
}
async function unpack(data){
 if(data.compression!=="deflate")return data;
 const r=await decode(data);
 r.runtime=new Runtime(r);r.xyz=r.runtime.base;return r;
}
window.PTKernel={Runtime,unpack,Patch,basis,ring,decode,floats,binary,evaluate};
})();
