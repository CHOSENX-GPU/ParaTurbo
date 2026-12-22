// SPDX-License-Identifier: MIT
// Direct counterpart of design/stacking.py. Native coordinates never use the display grid.
(() => {
"use strict";
const {floats,binary,decode}=PTKernel;
const rad=Math.PI/180;
function ramp(t){
 if(t<=0)return 0;
 if(t>=1)return t-.5;
 return t*t*t*t*(2.5+t*(t-3));
}
function law(d,frame){
 const H=frame[0].radii[1]-frame[0].radii[0],A=-H*d.sw*Math.tan(d.a*rad);
 const offset=d.spacing==="datum"?0:d.sw/7;
 const [r0,r1]=frame[1].radii;
 const B=frame[1].side*(r1-r0)*d.bw;
 const left=B*Math.tan(d.b*rad)/r0,right=B*Math.tan(d.t*rad)/r1;
 return (eta,i)=>{
   const z=i&&d.spacing!=="matched"&&d.spacing!=="aspect"?0:A*(ramp((eta-(1-d.sw))/d.sw)-offset);
   const angle=i?left*ramp((d.bw-eta)/d.bw)+right*ramp((eta-(1-d.bw))/d.bw):0;
   return [z+(i?(d.correction?.offset_m||0):0),angle];
 };
}
function wall(data,z){
 let lo=0,hi=data.length/2-1;
 if(z<data[0]||z>data[hi*2])throw new Error("轴向位移超过端壁范围");
 while(hi-lo>1){
   const j=(hi+lo)>>1;
   if(z<data[2*j])hi=j;else lo=j;
 }
 const a=lo*2,b=hi*2;
 return data[a+1]+(data[b+1]-data[a+1])*((z-data[a])/(data[b]-data[a]));
}
function map(f,x,y,z,dz,da,eta){
 if(dz===0&&da===0)return [x,y,z];
 const target=z+dz;
 if(dz!==0){
   const h=wall(f.hub,target);
   const ratio=(h+eta*(wall(f.tip,target)-h))/Math.hypot(x,y);
   x*=ratio;y*=ratio;
 }
 if(!da)return [x,y,target];
 const c=Math.cos(da),s=Math.sin(da);
 return [c*x-s*y,s*x+c*y,target];
}
class Restack{
 constructor(record){
    this.d=record;
    this.rows=record.rows.map(r=>({...r,hub:floats(r.hub),tip:floats(r.tip)}));
    record.xyz=floats(record.xyz);
    this.template=new TextDecoder("utf-8",{ignoreBOM:true}).decode(binary(record.template));
    this.layout=[];
    const line=/^[ \t]*#\s*section[^\n]*\n\s*XYZ[ \t]*\r?\n[ \t]*(\d+)[ \t]*\r?\n/gim;
    let m,n=0,j=0;
    while((m=line.exec(this.template))!==null){
      let index=m.index+m[0].length;
      for(let i=0;i<Number(m[1]);i++){
       const p=this.template.indexOf("\n",index);
       if(p<0)throw new Error("截面坐标不完整");
       const end=this.template[p-1]==="\r"?p-1:p;
       const row=this.template.slice(index,end);
       const start=index+row.search(/\S/),xyz=row.trim().split(/\s+/).map(Number);
       if(xyz.length!==3||!xyz.every(Number.isFinite))throw new Error("截面坐标格式不正确");
       const [x,y,z]=xyz,f=this.rows[j];
       const h=wall(f.hub,z),eta=(Math.hypot(x,y)-h)/(wall(f.tip,z)-h);
       this.layout.push([start,end,j,x,y,z,eta]);
       index=p+1;n++;
       if(n===f.points){n=0;j++}
      }
      line.lastIndex=index;
    }
    if(j!==2||n!==0)throw new Error("叶排点数和原文件不符");
 }
 export(d){
   const shift=law(d,this.rows),chunks=[];
   let cursor=0;
   for(const [start,end,j,x,y,z,eta] of this.layout){
     const [dz,base]=shift(eta,j);
     const da=base+(d.correction?d.correction.slopes_rad_m[j]*(z+dz-d.correction.centers_m[j]):0);
     if(!dz&&!da)continue;
     const p=map(this.rows[j],x,y,z,dz,da,eta);
     if(!p.every(Number.isFinite))throw new Error("当前输入不能生成有限坐标");
     chunks.push(this.template.slice(cursor,start),p.map(v=>v.toPrecision(17)).join(" "));
     cursor=end;
   }
   chunks.push(this.template.slice(cursor));
   return chunks.join("");
 }
 preview(d,delta){
   const {xyz:x,shape}=this.d,ns=shape[2],nc=shape[3],shift=law(d,this.rows);
   const Y=delta||new Float64Array(x.length);
   const curves=[[],[]],peaks=[0,0];
   for(let row=0;row<2;row++){
    const f=this.rows[row];
    for(let j=0;j<ns;j++){
      const eta=j/(ns-1),[dz,a]=shift(eta,row);
      const c=Math.cos(a),s=Math.sin(a);
      const shear=d.correction?.slopes_rad_m[row]||0;
      const z0=d.correction?.centers_m[row]||0;
      const offset=3*(row*2*ns+j)*nc;
      const z=x[offset+2],w=x[offset+3*(nc-1)+2];
      const R=(Math.hypot(x[offset],x[offset+1])+Math.hypot(x[offset+3*(nc-1)],x[offset+3*(nc-1)+1]))*.5;
      curves[row].push({r:R,angle:a,z,dz:dz*1000,arc:R*a,w});
      for(let side=0;side<2;side++){
       const start=offset+3*side*ns*nc;
       for(let k=start;k<start+nc*3;k+=3){
        const X=x[k],B=x[k+1],Z=x[k+2]/1e3;
        let scale=1;
        if(dz){
          const h=wall(f.hub,Z+dz),r=h+eta*(wall(f.tip,Z+dz)-h);
          // Transport the measured radial offset without snapping a surface to a wall.
          const h0=wall(f.hub,Z);
          const r0=h0+eta*(wall(f.tip,Z)-h0);
          scale=1+1000*(r-r0)/Math.hypot(X,B);
        }
        const phase=a+shear*(Z+dz-z0);
        const C=shear?Math.cos(phase):c,S=shear?Math.sin(phase):s;
        const dx=Y[k]=(X*C-B*S)*scale-X;
        const dy=Y[k+1]=(X*S+B*C)*scale-B;
        const ds=Y[k+2]=1000*dz;
        peaks[row]=Math.max(peaks[row],dx*dx+dy*dy+ds*ds);
       }
      }
    }
   }
   const plane=Math.min(...curves[1].map(q=>q.z+q.dz))-Math.max(...curves[0].map(q=>q.w+q.dz));
   const gap=curves[0].map((q,i)=>curves[1][i].z+curves[1][i].dz-q.w-q.dz);
   return {delta:Y,curves,plane,gap,peak:Math.sqrt(Math.max(...peaks))};
 }
}
function key(d){
 if(d.intermediate||!["mean","matched","aspect"].includes(d.spacing)||d.b!==d.t||d.sw!==.2||d.bw!==.3||d.a%5||d.b%5)return null;
 const num=x=>String(Math.abs(x)).padStart(2,"0");
 return (d.spacing==="aspect"&&(d.a||d.b)?"C":d.a&&d.spacing==="matched"?"L":"M")+"_"+(d.a>0?"F":d.a<0?"B":"R")+num(d.a)+"_"+(d.b>0?"P":d.b<0?"N":"S")+num(d.b);
}
async function load(id){
 if(!STAGES.index.stages.some(q=>q.id===id))throw new Error("未找到该整级");
 if(!STAGES[id])await new Promise((ok,no)=>{
    const script=document.createElement("script");script.onload=ok;script.onerror=()=>no(new Error("无法打开本机数据"));
    script.src="assets/record-"+id+".js";document.head.appendChild(script);
 });
 const data=await decode(STAGES[id]);
 return new Restack(data);
}
window.PTRestack={Restack,law,ramp,wall,key,load};
})();
