// SPDX-License-Identifier: MIT
// A small orthographic renderer. Shadows and reflections never enter engineering readouts.
(() => {
"use strict";
const {unit,add,sub,mul,dot,cross,rot,get,clip,Camera}=window.PTGeometry;
const vertex=`#version 300 es
precision highp float;
layout(location=0) in vec3 pos;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 attr;
uniform mat4 vp;
uniform mat4 lightView;
uniform float pitch;
uniform float phase;
uniform float shiftZ;
uniform int firstInstance;
flat out int blade;
out vec3 world;
out vec3 nn;
out vec3 channels;
out vec3 shadeCoord;
vec3 spin(vec3 p,vec2 turn){
 return vec3(p.x*turn.x-p.y*turn.y,p.x*turn.y+p.y*turn.x,p.z);
}
void main(){
 blade=firstInstance+gl_InstanceID;
 float angle=pitch*float(blade)+phase;
 vec2 turn=vec2(cos(angle),sin(angle));
 world=spin(pos,turn); nn=spin(normal,turn); channels=attr;
 world.z+=shiftZ;
 shadeCoord=(lightView*vec4(world,1.)).xyz*.5+.5;
 gl_Position=vp*vec4(world,1.);
}`;
const fragment=`#version 300 es
precision highp float;
precision highp sampler2DShadow;
in vec3 world;
in vec3 nn;
in vec3 channels;
in vec3 shadeCoord;
uniform sampler2DShadow shadowMap;
uniform mat3 frame;
uniform vec3 sun;
uniform float emphasis;
uniform float repeatColor;
uniform float pairSide;
uniform float assembly;
uniform vec3 sector;
flat in int blade;
uniform float metal;
uniform float lit;
uniform float grid;
uniform float shine;
uniform float whiteRoom;
uniform float hub;
uniform float cap;
uniform float cut;
uniform float cutWidth;
uniform float guide;
uniform vec3 pivot;
uniform float invRadius;
uniform vec3 ramp[6];
uniform float flatColor;
out vec4 color;
float gauss(float x,float d){return exp(-x*x/(d*d));}
float band(float x,float w,float a){return 1.-smoothstep(w-a,w+a,abs(x));}
vec3 env(vec3 r){
 float u=r.x,w=r.y,t=r.z;
 float k=.82*u+.54*w;
 vec3 a=vec3(.018,.027,.047)+vec3(.042,.067,.089)*(w*.5+.5);
 a+=vec3(.22,.29,.40)*gauss(u-.13*w+.34,.53);
 a+=vec3(1.14,1.15,1.13)*band(k+.45-.14*t,.16,.14)*(.92+.25*w);
 a+=vec3(.68,.88,1.)*1.3*gauss(w+.21*u-.68,.085)*smoothstep(-.75,.16,t);
 a+=vec3(.34,.54,.72)*.62*band(u-.18*w-.68,.16,.10)*(1.-smoothstep(.25,.96,w));
 a+=vec3(.56,.74,1.)*1.33*gauss(u-.22*w-.86,.084)*(1.-smoothstep(.15,.82,t));
 a+=vec3(.92,.98,1.)*1.9*gauss(u-.42*w+.75,.086)*smoothstep(-.3,.7,w);
 a+=vec3(.96,.99,1.)*1.87*band(t+.42*w-.44,.1,.099)*smoothstep(.1,.85,u);
 a+=vec3(.75,.90,1.)*1.75*gauss(t+.80,.12);
 a+=vec3(.19,.26,.38)*gauss(w+.57,.28);
 return a;
}
vec3 palette(float v){
 vec3 a=ramp[0],b=ramp[1],c=ramp[2],d=ramp[3],e=ramp[4],f=ramp[5];
 float y=clamp(v,0.,1.)*5.;
 if(y<1.)return mix(a,b,y);if(y<2.)return mix(b,c,y-1.);
 if(y<3.)return mix(c,d,y-2.);if(y<4.)return mix(d,e,y-3.);
 return mix(e,f,y-4.);
}
float shade(vec3 n){
 if(lit<.5||any(lessThan(shadeCoord,vec3(0.)))||any(greaterThan(shadeCoord,vec3(1.))))return 1.;
 float a=abs(dot(n,sun));
 float bias=.00013+.00048*sqrt(max(0.,1.-a*a))/(.18+a);
 vec2 texel=1./vec2(textureSize(shadowMap,0));
 float v=0.;
 for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
    v+=texture(shadowMap,vec3(shadeCoord.xy+texel*vec2(x,y)*1.18,shadeCoord.z-bias));
 return .26+.74*v/9.;
}
void main(){
 vec3 eye=frame[2];
 if(sector.z<1.0&&dot(world.xy,sector.xy)>sector.z*length(world.xy))discard;
 float highlight=blade==0?emphasis:repeatColor;
 vec3 n=normalize(nn);
 if(dot(eye,n)<0.)n=-n;
 float ct=abs(dot(eye,n));
 if(cap<.5 && hub<.5 && channels.y==0.)discard;
 vec3 relative=(world-pivot)*invRadius;
 vec3 ray=normalize(eye-.63*(relative-eye*dot(relative,eye)));
 vec3 r=transpose(frame)*reflect(-ray,n);
 float c=cos(shine),s=sin(shine);
 r.xz=mat2(c,-s,s,c)*r.xz;
 float rim=pow(max(0.,1.-ct),3.);
 float k=max(0.,dot(n,sun));
 float l=shade(n);
 vec3 light=env(r)*(.20+.73*ct+.61*rim)*(.67+.33*k);
 light+=vec3(.06,.09,.12)*(.22+max(0.,dot(n,frame[1])))+.092*k;
 light+=vec3(.27,.47,.58)*rim;
 vec3 surf=light*1.76*(.085+.915*l);
 vec3 silver=pow(max(surf,vec3(0.)),vec3(.92));
 silver=silver/(.77+silver*.49);
 silver=mix(silver,vec3(dot(silver,vec3(.28,.60,.12))),.76);
 silver+=vec3(.017,.022,.03)*(1.-silver);
 float u=min(channels.z,1.-channels.z);
 float eta=min(channels.y,1.-channels.y);
 float line=min(eta/max(fwidth(channels.y),.0001),u/max(fwidth(channels.z),.0001));
 float edge=1.-smoothstep(.0,1.55,line);
 silver*=.66+.34*smoothstep(.0,.20,channels.y);
 silver+=vec3(.61,.635,.67)*edge*(.17+.31*ct);
 silver*=mix(1.,.92,whiteRoom);
 vec3 q=palette(channels.x);
 vec3 heat=mix(q*(.88+.09*ct+.05*k)*(.94+.06*l)+.06*silver+.015*rim,q,flatColor);
 if(pairSide!=0.){
   float x=clamp(channels.x,0.,1.);
   vec3 tone=pairSide>0.?mix(vec3(.15,.37,.68),vec3(.72,.89,1.),x):mix(vec3(.65,.26,.11),vec3(1.,.81,.5),x);
   vec3 neutral=vec3(.08)+.73*silver;
   heat=mix(neutral,tone*(.82+.09*ct)+.15*silver,smoothstep(.005,.73,pow(x,.75)));
 }
 vec3 outRgb=mix(silver,heat,highlight*(1.-min(metal,1.)));
 if(assembly!=0.&&hub<.5){
   vec3 brushed=.84*silver+.014;
   vec3 color=assembly>1.5?vec3(1.17,.83,.55):assembly>.5?vec3(.80,.90,1.):vec3(.89,.88,.91);
   outRgb=mix(brushed*color,vec3(.96,.89,.78),.04*step(1.5,assembly));
   outRgb+=.12*edge;
 }
 if(metal>1.5&&hub<.5){
   // Parallel reflected stripes reveal normal discontinuities in the sampled surface.
   float phase=6.8*dot(r,normalize(vec3(.64,.28,.15)));
   float wave=cos(phase*6.283185307);
   float width=clamp(fwidth(phase)*3.14,.022,1.);
   float stripe=mix(smoothstep(-width,width,wave),.5,smoothstep(.23,.5,fwidth(phase)));
   outRgb=mix(vec3(.057,.061,.071),vec3(.936,.936,.942),stripe);
 }
 if(hub>.5){
   float outside=dot(normalize(nn),eye)>0.?1.:.38;
   outRgb=(silver*.84+.04)*outside;
   outRgb+=vec3(.62,.78,.95)*.64*(1.-smoothstep(.0,1.7,eta/max(fwidth(channels.y),.0001)));
 }else if(grid>.001){
   vec2 lines=channels.yz*vec2(16.,24.);
   vec2 d=abs(fract(lines-.5)-.5)/max(fwidth(lines),vec2(1e-5));
   outRgb=mix(outRgb,vec3(.82,.97,1.),grid*.4*(1.-smoothstep(.12,1.,min(d.x,d.y))));
 }
 float rate=fwidth(channels.y);
 if(guide>.5 && blade==0 && abs(cut-channels.y)<=cutWidth && rate>.000001){
   float dist=abs(cut-channels.y)/max(.000001,rate);
   outRgb*=1.-.35*(1.-smoothstep(.65,3.2,dist));
   outRgb=mix(outRgb,vec3(.99,1.,1.),1.-smoothstep(.24,1.55,dist));
 }
 color=vec4(outRgb,1.);
}`;
const depth=`#version 300 es
precision highp float;
uniform vec3 sector;
in vec3 world;
void main(){
 if(sector.z<1.0&&dot(world.xy,sector.xy)>sector.z*length(world.xy))discard;
}`;
// Dragging changes only the index list. End sections and both edges stay
// fixed. Snapshots always use the full tessellation, regardless of zoom.
// A 10 x 21 skin costs 818 triangles per blade including its three caps.
// A 6 x 13 skin costs 298. Limit the moving overview to about 0.55M
// triangles on large assemblies. A selected single row keeps its detail.
const overviewBudget=550000;
const dense=s=>s.record.allRows&&s.instances*818>overviewBudget;
function dragIndices(s,f,mesh,detail,overview=false){
 const ix=[];
 const quad=(a,b,c,d)=>ix.push(a,b,c,c,d,a);
 const seq=(n,count)=>Array.from({length:Math.min(count,n)},(_,i)=>Math.round(i*(n-1)/(Math.min(count,n)-1)));
 if(f<0){
   const rings=seq(mesh.rings,32),step=3;
   for(let j=1;j<rings.length;j++)for(let i=0;i<mesh.steps;i+=step){
     const x=rings[j]*mesh.steps,y=rings[j-1]*mesh.steps,b=(i+step)%mesh.steps;
     quad(x+i,x+b,y+b,y+i);
   }
 }else{
   const {ns,nc}=s,span=seq(ns,detail?22:overview?6:10),chord=seq(nc,detail?49:overview?13:21);
   for(let k=0;k<2;k++)for(let j=1;j<span.length;j++)for(let i=1;i<chord.length;i++){
      const x=(k*ns+span[j-1])*nc,y=(k*ns+span[j])*nc;
      quad(x+chord[i-1],y+chord[i-1],y+chord[i],x+chord[i]);
   }
   let offset=2*ns*nc;
   for(const ids of [chord,chord,span]){
      for(let i=1;i<ids.length;i++){
       const a=offset+ids[i-1]*2,b=offset+ids[i]*2;
       quad(a,a+1,b+1,b);
      }
      offset+=2*(ids.at(-1)+1);
   }
 }
 return ix;
}
class Stage {
 constructor(canvas){
  this.canvas=canvas;
  const gl=this.gl=canvas.getContext("webgl2",{alpha:true,antialias:true,preserveDrawingBuffer:true,premultipliedAlpha:false});
  if(!gl)throw new Error("WebGL 2 unavailable");
  const program=(vs,fs)=>{
   const object=gl.createProgram(),uniforms=new Map();
   for(const [type,text] of [[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){
    const shader=gl.createShader(type);gl.shaderSource(shader,text);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(object,shader);gl.deleteShader(shader);
   }
   gl.linkProgram(object);
   if(!gl.getProgramParameter(object,gl.LINK_STATUS))throw new Error(gl.getProgramInfoLog(object));
   return {object,u:k=>{
    if(!uniforms.has(k))uniforms.set(k,gl.getUniformLocation(object,k));
    return uniforms.get(k);
   }};
  };
  this.main=program(vertex,fragment);this.sun=program(vertex,depth);
  this.mapSize=Math.min(2048,gl.getParameter(gl.MAX_TEXTURE_SIZE));
  this.map=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,this.map);
  gl.texImage2D(gl.TEXTURE_2D,0,gl.DEPTH_COMPONENT24,this.mapSize,this.mapSize,0,gl.DEPTH_COMPONENT,gl.UNSIGNED_INT,null);
  for(const [key,x] of [[gl.TEXTURE_COMPARE_MODE,gl.COMPARE_REF_TO_TEXTURE],[gl.TEXTURE_COMPARE_FUNC,gl.LEQUAL],
   [gl.TEXTURE_MAG_FILTER,gl.LINEAR],[gl.TEXTURE_MIN_FILTER,gl.LINEAR],
   [gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE],[gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE]])gl.texParameteri(gl.TEXTURE_2D,key,x);
  this.fbo=gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER,this.fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.DEPTH_ATTACHMENT,gl.TEXTURE_2D,this.map,0);
  gl.drawBuffers([gl.NONE]);gl.readBuffer(gl.NONE);
  this.hasShadow=gl.checkFramebufferStatus(gl.FRAMEBUFFER)===gl.FRAMEBUFFER_COMPLETE;
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);
  gl.enable(gl.DEPTH_TEST);gl.depthFunc(gl.LESS);gl.clearColor(0,0,0,0);
  this.objects=[];this.canvas.dataset.renderer="WebGL2";
 }
 upload(surface){
  const gl=this.gl;
  this.snapshot=null;
  if(this.surface===surface){
   for(const o of this.objects)if(o.f>=0){
     gl.bindBuffer(gl.ARRAY_BUFFER,o.p);
     gl.bufferSubData(gl.ARRAY_BUFFER,0,surface.skin(o.f).data);
   }
   return;
  }
  this.surface=surface;
  for(const o of this.objects){gl.deleteBuffer(o.p);gl.deleteBuffer(o.t);gl.deleteVertexArray(o.vao)}
  this.objects=[];
  for(let f=surface.hub?-1:0;f<surface.nf;f++){
   const mesh=f===-1?surface.hub:surface.skin(f),{data,faces}=mesh;
   const p=gl.createBuffer(),t=gl.createBuffer(),vao=gl.createVertexArray();
   gl.bindVertexArray(vao);
   gl.bindBuffer(gl.ARRAY_BUFFER,p);gl.bufferData(gl.ARRAY_BUFFER,data,f===-1?gl.STATIC_DRAW:gl.DYNAMIC_DRAW);
   for(let i=0;i<3;i++){gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,36,i*12)}
   const coarse=dragIndices(surface,f,mesh,false),fine=f<0?[]:dragIndices(surface,f,mesh,true);
   const small=f>=0&&dense(surface)?dragIndices(surface,f,mesh,false,true):[];
   const ix=new Uint32Array(faces.length+coarse.length+fine.length+small.length);
   ix.set(faces);ix.set(coarse,faces.length);ix.set(fine,faces.length+coarse.length);
   ix.set(small,ix.length-small.length);
   gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,t);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,ix,gl.STATIC_DRAW);
   this.objects.push({p,t,vao,n:faces.length,f,coarse:coarse.length,fine:fine.length,small:small.length});
  }
  gl.bindVertexArray(null);
 }
 render(cam,state,moving=false,force=0){
  const gl=this.gl,canvas=this.canvas,S=this.surface;
  const ratio=force||(moving?Math.min(1.25,devicePixelRatio):Math.min(2.5,Math.max(1.5,devicePixelRatio)));
  const w=Math.max(1,Math.round(cam.width*ratio)),h=Math.max(1,Math.round(cam.height*ratio));
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  const v=state.view,n=v==="row"?S.record.count:v==="cascade"?Math.min(S.record.count,3):1;
  const start=v==="cascade"?-Math.floor(n/2):0;
  const key=[w,h,v,n,cam.yaw,cam.tilt,cam.zoom,...cam.pan,state.family,state.hub,state.all,
    state.metal,state.zebra,state.palette,state.flat,state.grid,state.shine,state.light,
    state.cut,state.lesson,moving,state.showRow,state.rotorAngle].join("|");
  if(!force&&!moving&&key===this.snapshot&&!S.record.counts){
   if(this.lastCut===state.idx||!state.cut)return;
   // A shared cap and skin can cover the same MSAA sample at an end seam.
   // Replay both in the original order whenever a cut touches either end.
   if(Math.min(this.lastCut,state.idx)>0&&Math.max(this.lastCut,state.idx)<S.ns-1){
    this.repaintCut(state);
    this.lastCut=state.idx;
    return;
   }
  }
  this.snapshot=force?null:key;this.lastCut=state.idx;
  const light=unit(add(add(mul(cam.right,-.47),mul(cam.up,.71)),mul(cam.eye,.62)));
  const sun=new Camera(S);sun.eye=light;sun.right=unit(cross(cam.up,light));sun.up=unit(cross(light,sun.right));
  sun.center=v==="row"?S.axisCenter:cam.center;sun.origin=[.5,.5];sun.width=1;sun.height=1;
  sun.ppm=1/(S.record.allRows?2.4*cam.radius:v==="row"?2.23*S.radius:Math.max(cam.width,cam.height)/cam.ppm*1.35);
  const lightView=sun.matrix();
  const shadow=this.hasShadow&&!moving&&n>1;
  const draw=(p,lit)=>{
   gl.uniform3fv(p.u("sector"),state.sector||[0,0,2]);
   gl.uniform1f(p.u("pitch"),S.pitch);
   for(const obj of this.objects){
    const hub=obj.f<0;
    if(!hub&&state.visible&&!state.visible[obj.f])continue;
    if(!hub&&state.showRow>=0&&obj.f!==state.showRow)continue;
    const count=S.record.counts?.[obj.f]||S.record.count;
    gl.uniform1f(p.u("pitch"),Math.PI*2/count);
    gl.uniform1f(p.u("phase"),state.phases?.[obj.f]??(obj.f===0?(state.rotorAngle||0):0));
    gl.uniform1f(p.u("shiftZ"),state.shifts?.[obj.f]||0);
    if(hub&&(state.hub===false||v!=="row"))continue;
    if(lit)gl.uniform1f(p.u("hub"),hub?1:0);
    gl.bindVertexArray(obj.vao);
    gl.uniform1i(p.u("firstInstance"),hub?0:start);
    if(lit){
     const part=S.record.units?.[obj.f];
     const level=part?(part.row===state.selected?2:part.omega?1:-1):0;
     gl.uniform1f(p.u("assembly"),level);
     gl.uniform1f(p.u("pairSide"),state.pair&&!hub?(obj.f?1:-1):0);
     const active=!hub&&(!S.record.isH||obj.f===state.family);
     gl.uniform1f(p.u("emphasis"),(state.all||active)?1:0);
     gl.uniform1f(p.u("repeatColor"),(state.all||(active&&state.lesson))?1:0);
     gl.uniform1f(p.u("guide"),!hub&&obj.f===state.family&&state.cut?1:0);
    }
    const reduced=(moving||S.record.allRows&&S.instances>420&&cam.zoom<1.55)&&!force;
    const detail=reduced&&!hub&&(v!=="row"||!moving&&S.record.allRows);
    const overview=reduced&&moving&&obj.small&&cam.zoom<1.55&&state.mode!=="one"&&
      state.selected!==S.record.units[obj.f].row;
    const length=overview?obj.small:reduced?detail?obj.fine:obj.coarse:obj.n;
    const offset=overview?(obj.n+obj.coarse+obj.fine)*4:reduced?(obj.n+(detail?obj.coarse:0))*4:0;
    gl.drawElementsInstanced(gl.TRIANGLES,length,gl.UNSIGNED_INT,offset,hub?1:v==="row"?count:n);
   }
  };
  if(shadow){
   gl.bindTexture(gl.TEXTURE_2D,null);
   gl.bindFramebuffer(gl.FRAMEBUFFER,this.fbo);gl.viewport(0,0,this.mapSize,this.mapSize);
   gl.clear(gl.DEPTH_BUFFER_BIT);const p=this.sun;gl.useProgram(p.object);gl.uniformMatrix4fv(p.u("vp"),false,lightView);
   draw(p,false);
  }
  const p=this.main;
  gl.bindFramebuffer(gl.FRAMEBUFFER,null);gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  gl.useProgram(p.object);gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.map);
  gl.uniform1i(p.u("shadowMap"),0);
  gl.uniformMatrix4fv(p.u("vp"),false,cam.matrix());
  gl.uniformMatrix4fv(p.u("lightView"),false,lightView);
  gl.uniformMatrix3fv(p.u("frame"),false,[...cam.right,...cam.up,...cam.eye]);
  gl.uniform3fv(p.u("sun"),light);
  gl.uniform3fv(p.u("pivot"),S.axisCenter);
  gl.uniform1f(p.u("invRadius"),.78/S.radius);
  gl.uniform3fv(p.u("ramp[0]"),PTGeometry.palette(state.palette).flatMap(PTGeometry.rgb).map(v=>v/255));
  gl.uniform1f(p.u("flatColor"),state.flat?1:0);
  gl.uniform1f(p.u("cap"),S.hub&&state.hub!==false&&v==="row"?0:1);
  gl.uniform1f(p.u("cut"),(state.idx||0)/(S.ns-1));
  gl.uniform1f(p.u("cutWidth"),1/(S.ns-1));
  for(const [k,x] of Object.entries({metal:state.zebra?2:state.metal?1:0,lit:shadow?1:0,grid:state.grid?1:0,
   shine:state.shine+.41+.17*cam.yaw,whiteRoom:state.light?1:0}))gl.uniform1f(p.u(k),x);
  draw(p,true);
  gl.bindVertexArray(null);
 }
 // The preserved depth buffer already resolves every occluder. Only the
 // adjacent triangle strips can contain either the old or the new cut.
 repaintCut(state){
  const {gl,main:p,surface:s}=this;
  const obj=this.objects.find(o=>o.f===state.family);
  if(!obj)return;
  gl.useProgram(p.object);gl.bindVertexArray(obj.vao);
  gl.uniform1f(p.u("cut"),state.idx/(s.ns-1));
  gl.uniform1i(p.u("firstInstance"),0);
  gl.uniform1f(p.u("hub"),0);gl.uniform1f(p.u("emphasis"),1);gl.uniform1f(p.u("guide"),1);
  gl.depthFunc(gl.EQUAL);gl.depthMask(false);
  const strip=6*(s.nc-1),rows=s.ns-1;
  for(const idx of [this.lastCut,state.idx]){
   const begin=Math.max(idx-2,0),end=Math.min(idx+2,rows);
   for(let k=0;k<2;k++)gl.drawElements(gl.TRIANGLES,strip*(end-begin),gl.UNSIGNED_INT,4*strip*(k*rows+begin));
   gl.drawElements(gl.TRIANGLES,6*(end-begin),gl.UNSIGNED_INT,4*(2*s.ns*strip+6*begin));
  }
  gl.depthMask(true);gl.depthFunc(gl.LESS);gl.bindVertexArray(null);
 }
}
window.PTStage=Stage;
})();
