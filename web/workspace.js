/* Keep the numerical state and event handlers in the shared viewer. */
function workspace() {
  const $=id=>document.getElementById(id), q=selector=>document.querySelector(selector);
  const make=(tag,cls,html="")=>{
    const node=document.createElement(tag);node.className=cls;node.innerHTML=html;return node;
  };
  const bi=(cn,en)=>'<span class="zh">'+cn+'</span><span class="en">'+en+'</span>';
  const header=q(".hdr"), side=q(".sidebar"), right=q(".right"), stage=q(".stage");
  const nav=q(".seg");
  $("lessonMode").innerHTML=bi("案例","Examples");
  $("editMode").innerHTML=bi("设计","Design");
  const openPane=id=>{
    if($("editPanel").hidden) $("editMode").click();
    q('[data-pane="'+id+'"]').click();
    right.scrollTop=0;
    if(matchMedia("(max-width:960px)").matches)right.scrollIntoView({block:"start"});
  };
  for(const [id,cn,en] of [["derivatives","检查","Inspect"],["opt","优化","Optimize"]]){
    const btn=make("button","",bi(cn,en));
    btn.dataset.workspace=id;btn.onclick=()=>openPane(id);nav.append(btn);
  }
  const syncNav=()=>{
    const mode=$("editPanel").hidden?"lesson":q(".tabs .chosen")?.dataset.pane;
    $("editMode").classList.toggle("chosen",mode==="controls"||mode==="custom");
    for(const b of nav.querySelectorAll("[data-workspace]"))b.classList.toggle("chosen",b.dataset.workspace===mode);
    document.body.dataset.mode=mode;
    if(mode!=="lesson"){
      const titles={controls:bi("叶片改型","Blade design"),derivatives:bi("灵敏度与检查","Sensitivity"),opt:bi("优化设计","Optimization"),custom:bi("组合改型","Custom design")};
      if(heading.innerHTML!==titles[mode])heading.innerHTML=titles[mode];
    }
  };
  $("editMode").addEventListener("click",()=>openPane("controls"));
  nav.addEventListener("click",syncNav);
  q(".tabs").addEventListener("click",syncNav);
  new MutationObserver(syncNav).observe($("editPanel"),{attributes:true,attributeFilter:["hidden"]});
  const files=make("details","fileMenu",'<summary>'+bi("文件","File")+' ⌄</summary>');
  const menu=make("div","menu");
  for(const id of ["load","save","exportStep","pngBtn","csv","book"])menu.append($(id));
  files.append(menu);
  header.append(files,$("export"));
  document.addEventListener("click",event=>{if(!files.querySelector("summary").contains(event.target))files.open=false;});
  const title=make("div","viewTitle");
  stage.append(title);
  const switcher=make("div","viewModes");
  for(const [key,cn,en] of [["base","原型","Base"],["edited","改型","Edited"],["overlay","叠加","Overlay"],["split","分屏","Split"]]){
    const btn=make("button","",bi(cn,en));btn.dataset.view=key;
    btn.onclick=()=>window.dispatchEvent(new CustomEvent("pt-view",{detail:key}));
    switcher.append(btn);
  }
  stage.append(switcher);
  const controls=make("div","cameraBar");
  for(const btn of document.querySelectorAll("[data-cam],#reset,#vecBtn,#wallsBtn"))controls.append(btn);
  stage.append(controls);
  const info=make("div","rowInfo",'<div class="groupLabel">'+bi("叶排与叶身","Row and blade")+'</div>');
  const speed=make("div","shaft");
  info.append($("body"),speed);
  side.prepend($("importOpen"));
  side.insertBefore(info,q(".guideLink"));
  const meta=make("div","machineMeta");
  meta.append($("viewScope"),$("fieldMode"),$("gain"));
  info.append(meta);
  $("fieldMode").value="disp";

  const shortcuts=make("div","shortcuts");
  shortcuts.append($("undoBtn"),$("redoBtn"));
  side.append(shortcuts);
  const heading=make("div","workTitle");
  right.prepend(heading);
  const metrics=make("div","keyMetrics");
  $("metrics").before(metrics);
  const extra=make("details","audit",'<summary>'+bi("详细核验","Verification details")+'</summary>');
  $("vstatusList").before(extra);extra.append($("vstatusList"));
  const curve=make("details","spanLaw",'<summary>'+bi("展向分布","Span law")+'</summary>');
  q(".curve-box").before(curve);curve.append(q(".curve-box"));
  const go=make("button","goDesign",bi("开始改型","Edit this machine")+"  →");
  go.onclick=()=>openPane("controls");
  $("lessonInfo").append(go);
  const label=make("div","sectionControls");
  for (const id of ["axisA","axisB"])$(id).setAttribute("aria-label",id==="axisA"?"Control A":"Control B");
  const hint=make("p","inputHint",bi("先改型，再以当前叶面为目标，从原型出发求解。","Edit the blade first. The solver starts from the original and fits the current surface."));
  $("objective").after(hint);
  $("objective").addEventListener("change",()=>hint.hidden=$("objective").value!=="shape");
  for(const id of ["axisA","axisB","sampleSize","surrModel"])
    $(id).addEventListener("change",()=>$("surrOut").replaceChildren());
  $("minimum").addEventListener("input",()=>$("paretoWrap").replaceChildren());
  const restore=make("button","returnView",bi("返回三维视图","Back to 3D"));
  restore.onclick=()=>stage.scrollIntoView({block:"center"});
  right.append(restore);

  $("filelinks").parentElement.before(make("p","formatNote",bi("ZIP 含端壁、叶型与工况清单。","The ZIP contains endwalls, blade sections and operating data.")));
  label.append($("scan"),$("span"),$("fraction"));
  q(".plot-card:last-child .between").after(label);
  const waiting=make("div","waiting",bi("正在计算叶面…","Computing surface…"));
  stage.append(waiting);
  let previous="";
  const view=({active,editing,compare,splitView,outline,live,current,custom})=>{
    const sel=$("body").selectedOptions[0];
    const key=$("change").selectedOptions[0]?.textContent || active;
    const code=sel?.value.split("/")[0]||"";
    const name=key.replace(/\.(geomturbo|zip)$/i,"")+(key.replaceAll(" ","").endsWith(code)?"":" · "+code);
    if(title.textContent!==name)title.textContent=name;
    const choice=splitView?"split":compare?"base":outline?"overlay":"edited";
    for(const b of switcher.children)b.classList.toggle("selected",b.dataset.view===choice);
    const row=sel?.value.split("/")[0],data=D.lessons[active];
    const count=data.geometry.rows.find(r=>r[0]===row)?.[1],rpm=speeds[active]?.[row];
    const detail=(rpm==null?"—":(rpm>0?"+":"")+rpm)+" rpm   ·   "+count+(document.documentElement.lang==="en"?" sectors":" 个周期");
    if(speed.textContent!==detail)speed.textContent=detail;
    const token=name+editing+document.documentElement.lang;
    if(token!==previous){
      previous=token;
      heading.innerHTML=editing?bi("叶片改型","Blade design"):"";
      if(!editing)heading.textContent=data.title;
      syncNav();
    }
    waiting.hidden=!!live||!editing;
    if(!editing||!live)return;
    if(!current&&!custom){metrics.replaceChildren();return;}
    if(metrics.source===live)return;
    metrics.source=live;
    const diff=live.xyz.flat(2);
    const base=live.base.flat(2);
    const peak=1000*Math.max(...diff.map((pt,i)=>Math.hypot(...pt.map((x,k)=>x-base[i][k]))));
    metrics.innerHTML='<span>'+bi("最大位移","Peak displacement")+'</span><b>'+peak.toFixed(3)+' mm</b><span>'+bi("位移 RMS","RMS displacement")+'</span><b>'+Math.sqrt(live.mse).toFixed(3)+' mm</b>';
  };
  const layout=()=>{
    if(matchMedia("(max-width: 960px)").matches){
      nav.after($("importOpen"));stage.after(info);
    }else{
      side.prepend($("importOpen"));side.insertBefore(info,q(".guideLink"));
    }
  };
  new MutationObserver(()=>window.dispatchEvent(new Event("resize"))).observe(document.documentElement,{attributes:true,attributeFilter:["lang"]});
  layout();matchMedia("(max-width: 960px)").addEventListener("change",layout);
  return view;
}
