// SPDX-License-Identifier: MIT
// A program operates on the original source stations, never on pixels or on the display mesh.
(() => {
"use strict";
const {binary,floats,basis,decode}=PTKernel;
async function source(r){
 if(r.fileData)return r.fileData;
 if(!/^[a-zA-Z0-9_-]+$/.test(r.origin))throw new Error("无效的几何编号");
 const key="native_"+r.origin;
 if(!ATLAS[key])await new Promise((ok,no)=>{
    const file=document.createElement("script");file.src="viewer/"+key+".js";
    file.onload=()=>{file.remove();ok()};file.onerror=()=>{file.remove();no(new Error("找不到原型文件"))};
    document.head.appendChild(file);
 });
 const data=await decode(ATLAS[key]);
 if(!data||data.sha!==r.sha)throw new Error("原型摘要与当前几何不符");
 r.fileData=data;return data;
}
function gridAt(patch,series){
 const native=Object.create(patch);
 native.S=Array.from(floats(series.span),v=>basis(patch.span,v));
 const pressure=floats(series.pressure),suction=floats(series.suction);
 if(pressure.length!==suction.length)throw new Error("两侧弦向节点数不一致");
 native.U=pressure;
 native.C=[Array.from(suction,v=>basis(patch.chord,patch.end-v)),Array.from(pressure,v=>basis(patch.chord,v,"left"))];
 return native;
}
function replace(r,packet,a,amount){
 const text=new TextDecoder("utf-8",{ignoreBOM:true}).decode(binary(packet.template));
 if(amount===0)return text;
 if(!Number.isFinite(amount))throw new Error("请输入有效幅度");
 const motion=r.runtime.motion(a),patch=r.runtime.patches[a.family];
 const sample=packet.samples[a.family],native=gridAt(patch,sample);
 const n=native.U.length,ns=native.S.length,target=packet.first+a.family;
 const travel=new Float64Array(6*ns*n);
 if(!motion.axis&&!sample.native){
   native.base=native.grid(patch.control);
   PTKernel.evaluate(travel,native,{grid:native.grid(motion.control)},amount,0);
 }
 const sides=Array.from(text.matchAll(/^[ \t]*(suction|pressure)\s*?\n\s*SECTIONAL\s*?\n\s*(\d+)[ \t]*\r?\n/gim));
 let cursor=0,records=0;
 const chunks=[],scale=packet.scale;
 let expected=0;
 const xyzFrom=([z,r,t])=>[r*Math.cos(t),r*Math.sin(t),z];
 for(let h=2*target;h<2*target+2;h++){
   const head=sides[h];
   if(!head||Number(head[2])!==ns)throw new Error("原始截面数量不匹配");
   const side=head[1].toLowerCase()==="suction"?0:1;
   const line=/^[ \t]*#\s*section[^\n]*\n\s*XYZ[ \t]*\r?\n[ \t]*(\d+)[ \t]*\r?\n/gim;
   line.lastIndex=head.index+head[0].length;
   for(let j=0;j<ns;j++){
     const table=line.exec(text);
     const fractions=sample.native?floats(sample.native[1-side][j]):null;
     const points=fractions?.length??n;
     expected+=points;
     if(!table||Number(table[1])!==points||table.index>=(sides[h+1]?.index??text.length))throw new Error("截面点数不符");
     for(let i=0;i<points;i++){
       const offset=3*((side*ns+j)*n+i);
       const start=line.lastIndex,lf=text.indexOf("\n",start);
       if(lf<0)throw new Error("文件在截面内结束");
       line.lastIndex=lf+1;
       const stop=text[lf-1]==="\r"?lf-1:lf,old=text.slice(start,stop);
       const xyz=old.trim().split(/\s+/).map(v=>Number(v)*scale);
       if(xyz.length!==3||!xyz.every(Number.isFinite))throw new Error("需要三维坐标");
       if(motion.axis)motion.rotate(xyz,amount,travel,offset);
       else if(fractions){
         const w=side?fractions[i]:patch.end-fractions[i],s=floats(sample.span)[j];
         const ref=xyzFrom(patch.jet(s,w,null,0)[0]),value=xyzFrom(patch.jet(s,w,motion,amount)[0]);
         for(let k=0;k<3;k++)travel[offset+k]=1000*(value[k]-ref[k]);
       }
       const y=xyz.map((v,k)=>(v+travel[offset+k]*(motion.axis?1:.001))/scale);
       if(!y.every(Number.isFinite))throw new Error("无效的改型坐标");
       if(travel[offset]||travel[offset+1]||travel[offset+2]){
         chunks.push(text.slice(cursor,start+old.search(/\S/)),y.map(v=>v.toPrecision(17)).join(" "));
         cursor=stop;
       }
       records++;
     }
   }
 }
 if(records!==expected)throw new Error("几何记录数量不符");
 chunks.push(text.slice(cursor));return chunks.join("");
}
async function exportCurrent(record,a,amount){
 const data=await source(record);
 const text=replace(record,data,a,amount);
 const name=record.origin+"_"+a.key+"_"+Math.round(amount*10000)+".geomTurbo";
 PTUI.save(new Blob([text],{type:"application/octet-stream"}),name);
}
window.PTNative={source,gridAt,replace,exportCurrent};
})();
