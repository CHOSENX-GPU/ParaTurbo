// SPDX-License-Identifier: MIT
// Compact inspector for a replayable modification or constrained surface fit.
(() => {
"use strict";
const {$,esc,fmt,mm,sign,pct,ic,btn,tiny,link,number,set,hide,active,action,pad,toast,dialog,slider,save}=PTUI;
const {section,profile,meridian,motif,chip,miniKey,convergence,rowSection}=PTPlots;
function create(m,ops){
 const ws=m.ws;
 const option=(cmd,label,on)=>btn(cmd,label,"",on?"chosen":"",null,'aria-pressed="'+on+'"');
 const warn=w=>w.includes("spike")?"前缘曲率突变":w.includes("contraction")?"通道收缩超限":w;
 const metrics=(...vals)=>'<div class="metrics">'+vals.join("")+'</div>';
 const title=(name,post="")=>'<div class="bar"><h3>'+esc(name)+'</h3>'+post+'</div>';
 const note=(html,cl="")=>'<div class="note '+cl+'">'+html+'</div>';
 const root=(name,content,tail="")=>'<section>'+title(name,tail)+content+'</section>';
 function cutLabel(row=m.idx){
  if(!m.s)return "";
  if(m.lab)return "s = "+fmt(row/(m.s.ns-1),3);
  return m.s.record.isH?"截面 "+(row+1)+" / "+m.s.ns:pct(row/(m.s.ns-1),1).replace(".0%","%")+" 叶高";
 }
 function verdict(){
  const a=m.trial,r=m.s.record,key=r.id+"/"+a.key+(m.alt?"_smooth":"");
  const check=ws.verified?.[key];
  const good=check?.verified||!!check?.recovery||a.zipcheck;
  const valid=a.checks??a.valid??a.zipcheck;
  const complete=m.lesson?r.verified_steps||a.valid:valid;
  return {check,key,good,complete};
 }
 function filings(){
  const {check:v,key}=verdict(),a=m.trial,r=m.s.record;
  if(!v)return a.files||r.files||[];
  const folder="qualification/"+key+"/";
  const dir=v.recovery?v.recovery.directory+"/":folder;
  const proof=v.recovery?v.recovery.file:r.id+"_"+key.split("/")[1]+".json";
  const files=[[folder+"result.json",v.recovery?"原始检查":"检查明细"]];
  if(v.recovery)files.push([dir+"result.json","加密复核"]);
  if(v.verified||v.recovery)files.push([dir+proof,"独立检查"],[dir+"case.toml","工况清单"],[dir+"geometry.geomTurbo","geomTurbo"]);
  return files;
 }
 function filesDialog(){
  if(m.lab)return ops.lab.files();
  const r=m.s.record,a=m.trial;
  const baseline=ws.cases.find(c=>c.case===(r.origin||r.id));
  const files=filings(),dir=a.source||r.source;
  const npz=a.npz||(dir&&!m.lesson&&a.key?dir+"/"+a.key+".npz":null);
  const links=files.map(([href,label])=>link(href,label)).join("");
  const caption=m.lesson?"当前视图记录第 "+a.i+" 步。下载的几何对应最后一次接受的迭代。":"当前三维视图仅用于显示。研究计算使用双精度坐标。";
  dialog("导出",'<div class="content"><h3>'+esc(r.name+" · "+(a.key||"目标匹配"))+'</h3><p>'+caption+'</p>'+
   '<div class="links">'+btn("snap","保存当前视图 PNG","capture")+btn("csv","截面坐标 CSV","download")+
   (npz?link(npz,"完整坐标 NPZ"):"")+links+'</div>'+
   (baseline?.solids?.length?btn("solid-"+baseline.case,"基准叶片 STEP","layers","solid-link",'<span>基准叶片 STEP</span><small>'+baseline.solids.length+' 个实体</small>'+ic("next",15)):"")+
   (r.sha?'<p>输入几何 SHA-256</p><code class="hash">'+esc(r.sha)+'</code>':"")+
   (ws.confidential?'<p>仅限本机研究。请勿公开原始数据、几何或衍生结果。</p>':"")+
   '<p>CSV 来自显示阵列，单位 m。包含基准坐标和真实位移，不受画面放大倍率影响。</p></div>');
 }
 function solids(cid){
  const machine=ws.cases.find(c=>c.case===cid);
  if(!machine?.solids?.length)return;
  const body=machine.solids;
  const gap=body.filter(a=>a.change!=null);
  const rows=body.map((q,i)=>{
   const count=body.filter(a=>a.row===q.row).length;
   return '<tr><td>'+esc(q.label)+(count>1?(q.family?' 分流叶':' 主叶'):'')+'</td>'+
    '<td>'+q.poles.slice(0,2).join(" × ")+'</td><td>'+fmt(q.volume*1e6,4)+'</td><td>'+fmt(q.fit*1e6,4)+'</td>'+
    '<td>'+link(q.file,"STEP","download")+'</td></tr>';
  }).join("");
  const note=gap.length?'<div class="sheet-note"><h3>间隙增加 1 μm</h3><p>'+gap.map(q=>esc(q.label)+(gap.length>1?(q.family?" 分流叶":" 主叶"):"")+"，名义间隙 "+fmt(q.gap_m*1e3,4)+" mm，固定控制面的开口面积增加 "+fmt(q.change*1e6,5)+" mm²。").join("<br>")+'</p></div>':"";
  const worst=k=>Math.max(...body.map(v=>v[k]));
  const e=v=>v.toExponential(2);
  dialog(machine.name+"　基准叶片",'<div class="content sheet"><p>每份文件对应一片基准叶片，单位 mm。每个实体含 6 个面、12 条共边和 8 个顶点。</p>'+
   '<div class="table-wrap"><table><thead><tr><th>叶排</th><th>控制网</th><th>体积 / cm³</th><th>形状误差 / μm</th><th>文件</th></tr></thead><tbody>'+rows+'</tbody></table></div>'+
   '<div class="sheet-note"><h3>文件精度</h3><p>形状误差取曲面拟合后的独立采样最大值。用 Open CASCADE 读回 STEP 后，对照拟合曲面，最大坐标偏差为 '+e(worst("occ"))+' m。用 Gmsh 读回并按节点区间积分，体积最大相对差为 '+e(worst("roundtrip"))+'。</p></div>'+
   '<div class="sheet-note"><h3>交点和导数</h3><p>圆环求交最大残差 '+e(worst("ring"))+' m，物理切面最大残差 '+e(worst("trim"))+' m。沿变化方向、随机载荷的正反向内积相对误差分别为 '+e(worst("direction"))+' 和 '+e(worst("random"))+'。'+(worst("random")>=1e-14?"随机载荷有超过 10⁻¹⁴ 的记录。":"")+'</p></div>'+note+
   '<div class="files-line">'+[["cad","STEP 读回"],["cad_holdout","形状误差"],["volume","体积复算"],["rings","圆环求交"],["trims","物理切面"],["faces","间隙试验"]].map(([path,t])=>link("v2/"+path+".json",t)).join("")+'</div></div>',"wide");
 }
 function exportCut(){
  const {s,idx,family}=m;
  const rows=["side,section,u_index,x_m,y_m,z_m,dx_m,dy_m,dz_m"+(s.target?",target_dx_m,target_dy_m,target_dz_m":"")];
  for(let k=0;k<2;k++)for(let i=0;i<s.nc;i++){
    const q=s.at(family,k,idx,i);
    const fields=[...s.base.subarray(q,q+3),...s.delta.subarray(q,q+3),...(s.target?s.target.subarray(q,q+3):[])];
    rows.push([k?"pressure":"suction",idx,i,...fields.map(x=>x/1e3)].join(","));
  }
  save(new Blob([rows.join("\n")+"\n"],{type:"text/csv"}),s.record.id+"-"+(m.trial.key||"k"+m.i)+"-f"+family+"-s"+idx+".csv");
 }
 function list(){
  const {s}=m,r=s.record,q=r.tests;
  const chosen=ws.cases.find(c=>c.case===(r.origin||r.id));
  const name=r.label||r.name;
  set("machine",btn("chooser","选择机型","","picker",'<span class="round-icon">'+ic("rotor",22)+'</span><span><b>'+esc(name)+'</b><small>'+
   esc(r.row)+"　"+(r.isH?r.count+" 组主叶与分流叶":r.count+" 片")+'</small></span>'+ic("select",15))+
   tiny("close-side","收起","cross","small-only"));
  if(m.lab)return ops.lab.list();
  if(m.lesson){
    const a=q[m.i],base=q[0].holdout_m;
    set("options",'<div class="bar subhead"><span>留出集误差</span><small>RMS · mm</small></div><div class="progress-call">'+
      '<b>'+mm(a.holdout_m)+'</b><span>↓ '+pct(1-a.holdout_m/base)+'</span></div>'+convergence(m,217,125)+
      '<div class="keys">'+chip("orange","训练")+chip("solid","留出")+'</div>'+
      '<div class="bar subhead"><span>设计变量</span><small>'+a.physical.length+' 个</small></div>'+
      '<div class="params">'+a.physical.map((v,i)=>{
       const dt=r.controls?.[i],num=dt?v*dt.factor:i<3?v*1e3:v*180/Math.PI;
       const name=dt?.name||((i<3?"掠":"弯")+" · "+["根","中","尖"][i%3]);
       const unit=dt?.unit||(i<3?"mm":"°");
       return '<div><span>'+esc(name)+'</span><b>'+sign(num,4)+' <small>'+esc(unit)+'</small></b></div>'+
         '<div class="rail"><i style="width:'+pct(Math.abs(a.x[i]-.5))+';left:'+pct(Math.min(a.x[i],.5))+'"></i></div>';
      }).join("")+'</div>');
  }else{
   const scripts=q.map((a,i)=>{
    const v=a.trace||[];
    return btn("test-"+i,a.title,"","case"+(m.i===i?" selected":""),
      '<span class="case-id">'+esc(a.key)+'</span><span>'+esc(a.title)+'</span>'+(v.length?motif(v,a.peak):ic("next",13)),
      'aria-pressed="'+(m.i===i)+'"');
   }).join("");
   set("options",'<div class="bar subhead"><span>改型</span><small>'+q.length+'</small></div><div class="cases">'+scripts+'</div>');
  }
  set("meridian",m.lesson?'<div class="note">'+esc(r.target_note||"拟合规定的三维位移场。颜色对应当前曲面到规定目标的残差。")+'</div>':
   (r.walls?.length?'<button data-do="flow" class="flow" title="查看基准子午投影"><div class="bar"><span>子午面</span>'+ic("expand",14)+'</div>'+meridian(s,214,87)+'</button>':""));
 }
 function viewport(){
  const {s,trial:a}=m,r=s.record;
  const title=m.lesson?"曲面匹配":a.title;
  const caption=m.lesson?"第 "+m.i+" 次迭代，留出集 RMS 为 "+mm(a.holdout_m)+" mm":a.caption;
  set("headline",'<div class="top-name">'+esc(r.name+"　"+r.row)+'</div><h1>'+esc(title)+'</h1><p>'+esc(caption)+'</p>');
  set("camera",'<div class="segmented">'+[["row","整排"],["cascade","三叶"],["single","单叶"]].filter(([k])=>k==="single"||r.count>1&&(k!=="cascade"||r.count>=3)).map(([k,v])=>option("view-"+k,v,m.view===k)).join("")+'</div>');
  set("tools",tiny("reset","复位镜头 · R","focus")+tiny("spin","环视 · O","orbit")+tiny("outline","基准轮廓 · B","compare")+
   tiny("grid","参数线 · G","mesh")+tiny("finish",m.zebra?"返回位移图 · M":m.metal?"查看斑马纹 · M":"查看金属表面 · M","finish")+'<i></i>'+tiny("display","显示选项","tune")+tiny("snap","保存高分辨率图片","capture")+
   tiny("focus",m.focus?"退出专注模式 · F":"专注模式 · F",m.focus?"shrink":"expand"));
  for(const id of ["outline","spin","grid","focus"])active(action(id),m[id]);
  const t=m.lesson?"残差":"位移";
  set("legend",'<div class="bar"><span>'+t+' <em>mm</em></span></div>'+
    '<div class="spectral" style="background:linear-gradient(90deg,'+PTGeometry.palette(m.palette).join(",")+')"></div><div class="bar"><small>0</small><small>'+fmt(s.ceiling/2,3)+'</small><small>'+fmt(s.ceiling,3)+'</small></div>');
  hide("legend",m.metal);
  const n=m.lab?101:m.lesson?r.tests.length:s.ns;
  const mode=m.lab?"幅度":m.lesson?"迭代":"叶高";
  const select='<label class="mag" title="显示倍率，读数保留实际值"><select id="mag" aria-label="显示位移放大倍率">'+[1,3,5,10,20].map(k=>'<option value="'+k+'" '+(k===m.mag?"selected":"")+'>'+(k===1?"实际 ":"放大 ")+"×"+k+'</option>').join("")+'</select>'+ic("down",14)+'</label>';
  set("transport",'<div class="dock">'+tiny("play","播放或暂停 · 空格",m.play?"pause":"play","play")+
   '<span class="transport-label">'+mode+'</span>'+tiny("minus","上一"+(m.lesson?"步":"截面"),"prev","step")+
   '<input type="range" aria-label="'+mode+'" id="scrub" min="0" max="'+(n-1)+'" step="1">'+
   tiny("plus","下一"+(m.lesson?"步":"截面"),"next","step")+
   '<b class="readout" id="transport-read"></b><i></i>'+select+'</div>');
  transport();
 }
 function transport(){
  if(m.lab)return ops.lab.transport();
  const i=m.lesson?m.i:m.idx;
  slider($("scrub"),i);
  $("transport-read").textContent=m.lesson?pad(i)+" / "+pad(m.s.record.tests.length-1):
    m.s.record.isH?(m.idx+1)+" / "+m.s.ns:pct(i/(m.s.ns-1),1);
  active(action("play"),m.play);
 }
 function geometry(){
   const a=m.trial,s=m.s,r=s.record;
   if(m.lesson){
    return root("匹配误差",metrics(number("最大残差",fmt(a.error),"mm","accent"),number("训练 RMS",mm(a.train_m),"mm"),
       number("最小喉道宽度",mm(a.min_throat_m,3),"mm"),number("内段最小厚度",mm(a.min_stock_m,3),"mm")),"<small>显示网格</small>");
   }
   const pair=r.isH?[number("间距下界",fmt(a.low,3),"mm"),number("间距上界",fmt(a.up,3),"mm")]:
    [number("最小喉道宽度",fmt(a.throat,3),"mm"),number("内段最小厚度",fmt(a.stock,3),"mm")];
   return root("尺寸",metrics(number("峰值位移",fmt(a.peak),"mm","accent"),number("均方根位移",fmt(a.rms),"mm"),...pair),"");
 }
 function quality(){
   const a=m.trial,r=m.s.record,{complete,good,check:v}=verdict();
   const warnList=a.warnings||[];
   const ok=complete?"几何检查通过":complete===false?"检查未通过":"未执行几何检查";
   const msg=good?v?.recovery?"加密后通过":"文件已复核":"";
   const t=complete===false?"warn":complete?"ok":"info";
   const alerts=warnList.length?'<span class="alarm">'+ic("warn",14)+esc(warn(warnList[0]))+(warnList.length>1?' 等 '+warnList.length+' 项':"")+'</span>':"";
   return btn("tab-audit","查看检查明细","","quality",'<span class="vline '+t+'">'+ic(t,15)+esc(ok)+
     (msg?'<small> · '+msg+'</small>':"")+'</span>'+alerts+ic("next",15));
 }
 function shape(){
   const a=m.trial,s=m.s;
   const tabs='<div class="segmented compact">'+[["full","全弦"],["le","前缘"],["te","尾缘"]].map(([k,v])=>option("cut-"+k,v,m.zoomCut===k)).join("")+'</div>';
   const family=s.nf>1?'<div class="segmented families">'+Array.from({length:s.nf},(_,f)=>option("part-"+f,s.record.families?.[f]||(f?"分流叶":"主叶"),m.family===f)).join("")+'</div>':"";
   const ad=a.revised?'<div class="segmented families">'+option("original","原方案",!m.alt)+option("similarity","前缘相似缩放",m.alt)+'</div>':"";
   const cut=section(m);
   const sl=m.lesson?'<input type="range" min="0" max="'+(s.ns-1)+'" id="location" value="'+m.idx+'" aria-label="观察叶高">':"";
   const reading='<div class="bar line-info"><small>截面'+(m.lesson?"最大残差":"最大位移")+'</small><button data-do="peak" title="跳到本叶体的位移峰值"><strong id="section-worst">'+fmt(cut.worst)+' mm</strong>'+ic("guide",13)+'</button></div>';
   const fig=family+ad+'<div class="bar cut-toolbar">'+miniKey(m.lesson)+tabs+'</div><div id="cut">'+cut.html+'</div>'+sl+reading;
   const caption='<span class="value" id="section-id">'+esc(cutLabel())+'</span>'+tiny("zoom","放大等比例截面","expand");
   const envelope=profile([m.trace],m.idx/(s.ns-1),{name:"逐截面最大值",h:104,digits:3,xRight:s.record.isH?"截面 "+s.ns:"叶尖",xLeft:s.record.isH?"截面 1":"叶根"});
   return root("截面",fig,caption)+geometry()+root(m.lesson?"沿叶高的残差":"各截面最大位移",envelope,'<small>mm</small>')+quality();
 }
 function diagnostic(){
   const a=m.trial,s=m.s,r=s.record;
   const {complete,check:v}=verdict();
   const status=complete?"几何检查通过":complete===false?"几何检查未通过":"检查状态待确认";
   const msg=(a.warnings||[]).map(w=>'<p class="alarm">'+ic("warn",14)+esc(warn(w))+'</p>').join("");
   let html=root(status,msg+note(r.isH?"按原始截面检查周向偏移、半径和逆变换。":
     "此处只检查几何。气动性能需另做流场计算或试验。"));
   if(a.comparison){
     const q=a.comparison;
     html+=root("前缘相似缩放",'<div class="segmented families">'+option("original","原方案",!m.alt)+option("similarity","相似缩放",m.alt)+'</div>'+
       metrics(number("原改型新增",q.old.length,"处"),number("缩放后新增",q.new.length,"处"))+
       note("相对基准新增的越线截面。两种方案的最大坐标差为 "+fmt(q.delta_um,2)+" μm。切换后要同时复查厚度和喉道。"));
   }
   if(a.curve&&a.reference){
     const names={spike:["前缘曲率突变指标","无量纲"],throat:["几何喉道","mm"],stock:["内段最小厚度","mm"],nose:["前缘半径","mm"],area:["截面面积","mm²"]};
     const k=m.curve,vs=a.curve[k],base=a.reference[k],limit=k==="spike"?.5:null;
     const plot=profile([base,vs],m.idx/(s.ns-1),{h:144,limit,fromZero:k==="spike",digits:k==="nose"?4:3,id:"audit-chart",name:names[k][0]});
     const j=Math.round(m.idx/(s.ns-1)*(vs.length-1));
     const pick='<select class="choice" id="metric" aria-label="检查量">'+Object.entries(names).filter(([k])=>a.curve[k]?.length).map(([key,p])=>'<option value="'+key+'" '+(key===k?"selected":"")+'>'+p[0]+" · "+p[1]+'</option>').join("")+'</select>';
     const added=vs.map((v,i)=>v>.5&&base[i]<=.5?i:-1).filter(i=>i>=0);
     html+=root("展向分布",pick+miniKey(false)+plot+
       '<div class="bar line-info"><small>最近采样 η '+fmt(j/(vs.length-1),4)+'</small><b>'+fmt(base[j])+' → '+fmt(vs[j])+'</b></div>'+
       (k==="spike"?note("橙线为 0.5 提示线。相对基准新增 "+added.length+" 处，当前共 "+vs.filter(v=>v>.5).length+" 处超过提示线。"):""),"<small>"+vs.length+" 截面</small>");
   }
   if(r.isH)html+=root("主叶与分流叶间距",metrics(number("下界",fmt(a.low),"mm"),number("上界",fmt(a.up),"mm"))+
     note("离散叶片曲面之间的距离界。两侧阵列沿相同的周期复制。")+
     note("半径漂移 "+a.dr.toExponential(2)+" m，逆变换残差 "+a.inverse.toExponential(2)+" m。"));
   if(v)html+=root("导出误差",
      metrics(number("原始最大偏差",fmt(v.physical_max_m*1e6,3),"μm"),number("误差上限",fmt(v.physical_limit_m*1e6,1),"μm"))+
      (v.recovery?note("原采样超限。加密到 "+v.recovery.n+" 点后最大误差 "+fmt(v.recovery.error*1e6,3)+" μm。已保留两次结果。","alarm"):note("通过 "+v.gates_passed+" 项外部检查。物理切面 RMS "+fmt(v.physical_rms_m*1e6,4)+" μm。"))+
      (v.new_warnings_back?.length?note("重拟合后出现新增提示。请对照源文件和检查明细。","alarm"):""));
   if(m.lesson)html+=root("训练与留出",note(esc(r.test_note||"训练采用 17 个叶高和 41 个弦向点。留出采用交错的 32 个叶高和 83 个弦向点。颜色来自另一套显示网格。"))+convergence(m));
   return html+root("采样",note(s.nf+" 个叶体 × 2 个叶面 × "+s.ns+" 个截面 × "+s.nc+" 个弦向点。"+(r.isH?"":"内段厚度按弦向参数 5% 至 95% 统计。")+"显示倍率不影响读数。"));
 }
 function snippet(){
   if(m.lab)return ops.lab.snippet();
  const r=m.s.record,a=m.trial;
  if(a.code)return a.code;
  if(r.code)return r.code;
  if(m.lesson||r.isH)return "";
  return 'import paraturbo as pt\n\nmachine = pt.load("case.toml")\nL = pt.law\nrow = '+JSON.stringify(r.row)+'\nchanged = (\n    pt.modify(machine, row=row)\n    .'+a.call.replace(/\)\.(?=[a-z])/g,")\n    .")+'\n    .build()\n)\nreport = pt.check(changed, row=row)\nprint(report.valid, report.warnings)';
 }
 function code(){
   const s=m.s,r=s.record,a=m.trial,txt=snippet();
   const explanation=r.code_note||"输入改型前的基准工况。当前代码仅改变指定叶排，尺寸按 SI 制传入。";
   const parts=txt?root("Python",'<pre tabindex="0"><code>'+esc(txt)+'</code></pre>'+note(esc(explanation)),tiny("copy","复制代码","copy")):"";
   return parts+root("基准文件",note(esc(r.name+" · "+r.row))+
    note(esc(r.source_note||"曲面和结果来自本地 Python 计算。"))+
    (r.sha?'<code class="hash">'+esc(r.sha)+'</code>':"")+(ws.confidential?note("仅本机使用。未公开数据及其衍生结果请勿上传。"):""))+
    (a.call?root("调用参数",'<pre>'+esc(a.call)+'</pre>'):"");
 }
 function details(){
  if(m.lab)return ops.lab.details();
  const r=m.s.record;
  set("tabs",option("tab-shape","测量",m.tab==="shape")+option("tab-audit","检查",m.tab==="audit")+option("tab-code","Python",m.tab==="code")+tiny("close-side","收起","cross","small-only"));
  set("details",m.tab==="audit"?diagnostic():m.tab==="code"?code():shape());
  set("actions",btn("files","导出","download","primary")+(ws.documents?.length?tiny("library","文档","book"):""));
  if($("location"))slider($("location"),m.idx);
 }
 function updateCut(){
   if(m.lab)return ops.lab.update();
   if(m.tab==="shape"){
     const cut=section(m);
     $("section-id").textContent=cutLabel();
     $("section-worst").textContent=fmt(cut.worst)+" mm";
     set("cut",cut.html);
     const tr=m.trace,i=m.idx,ratio=i/(tr.length-1);
     const group=document.querySelector("#profile .head");
     if(group){
       group.setAttribute("transform","translate("+(4+297*ratio)+" 0)");
       group.querySelectorAll("circle").forEach(c=>c.setAttribute("cy",83-64*tr[i]/Math.max(1e-10,Math.max(...tr))));
     }
     if($("location"))slider($("location"),m.idx);
   }
   if(m.tab==="audit")details();
   transport();
 }
 function flow(){
   dialog("基准子午投影",'<div class="content">'+meridian(m.s,785,356)+note("z 向右，r 向上，坐标单位 mm，横纵等比例。青色标出选中叶排，橙色标出分流叶。")+'</div>',"wide");
 }
 function zoom(){
  const x=section(m,840,367);
  dialog("截面对照 · "+cutLabel(),'<div class="content"><div class="bar">'+miniKey(m.lesson)+'<div class="segmented">'+[["full","全弦"],["le","前缘"],["te","尾缘"]].map(([k,v])=>option("cut-"+k,v,m.zoomCut===k)).join("")+'</div></div>'+x.html+
   note("最大"+(m.lesson?"目标残差":"三维位移")+" "+fmt(x.worst)+" mm。基准弦向正投影，横纵等比例。三维距离包括出平面分量。")+'</div>',"wide cut-dialog");
 }
 function display(){
  const check=(k,label,extra="")=>btn("toggle-"+k,label,"","setting",'<span>'+label+(extra?"<small>"+extra+"</small>":"")+'</span><span class="toggle"></span>','aria-pressed="'+m[k]+'"');
  const style='<div class="segmented wide-seg">'+option("style-active","选中",!m.all&&!m.metal)+option("style-all","整排",m.all&&!m.metal)+option("style-metal","金属",m.metal&&!m.zebra)+option("style-zebra","斑马纹",m.zebra)+'</div>';
  const ramps='<div class="ramps">'+[["ice","蓝晶"],["copper","铜"],["mist","砂岩"],["spectrum","多色"]].map(([key,t])=>btn("palette-"+key,t,"","ramp",'<i style="background:linear-gradient(90deg,'+PTGeometry.palette(key).join(",")+')"></i>'+t,'aria-pressed="'+(m.palette===key)+'"')).join("")+'</div>';
  dialog("显示",'<div class="content">'+style+ramps+check("flat","纯色标","关闭颜色上的金属反光")+
    check("cut","截面线")+check("annotate","截面最大值标注")+check("outline","基准轮廓","前后两侧的轮廓均可见")+
    check("grid","曲面参数线")+
    (m.s.hub?check("hub","轮毂","在整排中显示基准轮毂的旋转面"):"")+
    check("dials","坐标轴、比例尺和节距")+
    '<label class="setting">反射光方向<input type="range" id="shine" min="-3.14" max="3.14" value="'+m.shine+'" step=".01"></label>'+
    note("使用 "+esc($("scene").dataset.renderer)+" 渲染。放大不改变测量值。")+'</div>',"visual-settings");
  slider($("shine"),m.shine);
 }
 return {cutLabel,list,viewport,details,transport,updateCut,verdict,filesDialog,solids,exportCut,flow,zoom,display,snippet};
}
window.PTPanels={create};
})();
