// SPDX-License-Identifier: MIT
// Secondary routes share a selection and never create competing WebGL contexts.
(() => {
"use strict";
const {$,esc,fmt,mm,sign,pct,ic,btn,tiny,link,number,set,hide,active,action,pad,steps,toast,dialog}=PTUI;
function create(m,ops){
 const {ws}=m;
 const all=ws.cases||[],labs=ws.labs||[];
 const studies=ws.studies||[];
 const movieList=()=>m.live?.videos?.length?m.live.videos:ws.videos||[];
 function header(){
  const name=m.page||"work",curr=name==="work"&&m.lesson?"match":name==="work"&&m.lab?"lab":name;
  const tabs=[...(labs.length?[["lab","设计","blade"]]:[]),...(ws.research?[["study","弯掠","rotor"]]:[]),...(ws.assembly?[["assembly","装配","layers"]]:[]),...(all.length?[["work","改型","blade"]]:[]),...(studies.length?[["match","曲面匹配","grad"]]:[]),
   ...(all.length>1?[["catalog","机型","tiles"]]:[]),...(movieList().length?[["movies","视频","film"]]:[]),
   ...(ws.documents?.length?[["library","文档","book"]]:[])];
  const nav=tabs.map(([id,t,k])=>btn("nav-"+id,t,"",id===curr?"here":"","<span>"+(id==="lab"&&ws.parts?"单叶改型":t)+"</span>",id===curr?'aria-current="page"':"")).join("");
  const live=ws.progress?btn("history","查看计算记录","clock","history","<span>记录</span>"):"";
  const icon=document.querySelector('link[rel="icon"]').getAttribute("href");
  set("header",btn(labs.length?"nav-lab":"nav-work","ParaTurbo","","brand",'<img src="'+esc(icon)+'" alt="" width="33" height="33"><b>ParaTurbo</b>')+
   '<nav aria-label="工作区">'+nav+'</nav><div class="utility">'+live+tiny("search","快速查找 · Ctrl K","search")+
   tiny("theme",m.light?"深色外观":"浅色外观",m.light?"moon":"sun")+tiny("help","视图帮助 · ?","info")+'</div>'+
   '<div class="mobile-bar">'+tiny("left","机型与方案","left")+tiny("right","截面与读数","right")+'</div>');
 }
 function history(){
   const rec=m.live;
   const totals=ws.verified?'<div class="note">轴流交换初次通过 '+Object.values(ws.verified).filter(x=>x.verified).length+' / '+Object.keys(ws.verified).length+
     '，加密复核通过 '+Object.values(ws.verified).filter(x=>x.recovery).length+' 组。轨迹含初始点，共 '+ws.iterations+' 个已检查状态。</div>':"";
   let content=totals;
   if(rec){
     content+='<div class="event-list">'+rec.events.map(q=>'<div class="event"><time>'+esc(q.when.slice(5,16).replace("T"," "))+'</time><i class="'+esc(q.state)+'"></i><span>'+esc(q.title)+'</span></div>').join("")+'</div>';
   }
  const old=$("dialog").open?$("dialog").scrollTop:0;
  dialog("计算记录",'<div class="content">'+(ws.progress?link(ws.progress,"完整验证记录"):"")+'<p>本地记录每 8 秒自动检查更新。'+(rec?.updated?"最近写入 "+esc(rec.updated.slice(0,19).replace("T"," ")):"")+'</p>'+content+'</div>',"history-dialog");
  $("dialog").scrollTop=old;
 }
 function subscribe(){
   if(!ws.feed||!/^[a-zA-Z0-9_-]+\/[a-zA-Z0-9_-]+\.js$/.test(ws.feed))return;
   window.ptUpdate=d=>{
     const changed=m.live&&m.live.updated!==d.updated;
     m.live=d;
     if(changed){
      if($("dialog").open&&$("dialog").classList.contains("history-dialog"))history();
      else if(m.page==="movies")collection("movies");
      else if(d.events?.length)toast(d.events[0].title);
     }
   };
   let queued=false;
   function run(){
    if(queued||document.hidden)return;
    queued=true;
    const js=document.createElement("script");js.src=ws.feed+"?v="+Date.now();
    js.onload=js.onerror=()=>{js.remove();queued=false};document.head.appendChild(js);
   }
   run();setInterval(run,8000);
   document.addEventListener("visibilitychange",()=>{if(!document.hidden)run()});
 }
 function selectCard(c,study=false){
   const id=study?c.id:c.case;
   const sub=study?c.caption:(c.isH?"离心叶轮":c.rows+" 排")+" · "+c.row+" · "+c.count+(c.isH?" 组":" 片");
   const img=c.thumbnail?'<img src="'+esc(c.thumbnail)+'" alt="">':'<span class="round-icon">'+ic("rotor",30)+'</span>';
   const chosen=(m.s?.record.id===id);
   return btn("choose-"+id,c.name,"","choose"+(chosen?" selected":""),
    img+'<span><b>'+esc(c.label||c.name)+'</b><small>'+esc(sub)+'</small></span>'+ic(chosen?"check":"next",15));
 }
 function chooser(){
  const items=m.lesson?studies:m.lab?labs:all;
  dialog(m.lesson?"曲面匹配":"选择压气机",'<div class="pick-list">'+items.map(c=>selectCard(c,m.lesson||m.lab)).join("")+'</div>',"chooser");
 }
 function search(){
  dialog("快速查找",'<div class="query">'+ic("search",20)+'<input id="query" autocomplete="off" placeholder="输入机型、方案编号或关键词" aria-label="查找机型与方案"><kbd>Esc</kbd></div><div class="results" id="results"></div>',"search");
  const input=$("query");
  function update(){
    const words=input.value.toLowerCase().trim().split(/\s+/);
    const rows=[];
    for(const c of [...labs,...all]){
      for(const [i,q] of c.choices.entries()){
       const title=c.name+"  /  "+q.key+"  "+q.title;
       if(!words.every(w=>(title+" "+(c.id||c.case)).toLowerCase().includes(w)))continue;
       rows.push(btn("jump-"+(c.id||c.case)+"!"+i,title,"blade","result",'<span>'+esc(title)+'</span><small>'+fmt(q.peak,3)+' mm</small>'));
      }
    }
    for(const v of studies)if(words.every(w=>(v.name+" "+v.label+" 梯度 匹配").toLowerCase().includes(w)))rows.push(btn("choose-"+v.id,v.label||v.name,"grad","result"));
    set("results",rows.join("")||'<p class="note">没有匹配项</p>');
    let pos=0;const buttons=$("results").querySelectorAll("button");
    buttons[0]?.classList.add("selected");
    input.onkeydown=e=>{
      if(e.key==="Enter"){e.preventDefault();buttons[pos]?.click()}
      if(["ArrowDown","ArrowUp"].includes(e.key)&&buttons.length){
        e.preventDefault();buttons[pos].classList.remove("selected");pos=(pos+(e.key==="ArrowDown"?1:-1)+buttons.length)%buttons.length;
        buttons[pos].classList.add("selected");buttons[pos].scrollIntoView({block:"nearest"});
      }
    };
  }
  input.oninput=update;update();input.focus();
 }
 function film(id){
  const v=movieList().find(x=>x.id===id);
  if(!v||!/^[a-zA-Z0-9_-]+$/.test(id))return;
  const page=ws.cinema?.[id],chapters=page?.chapters||[];
  const track=chapters.map(([time,name],i)=>'<button type="button" data-jump="'+i+'"><small>'+Math.floor(time/60)+':'+pad(time%60)+'</small>'+esc(name)+'</button>').join("");
  const related=(page?.related||[]).filter(([url])=>!/^(?:[a-z]+:|[\\/])/i.test(url)).map(([url,label])=>'<a href="'+esc(url)+'" target="_blank" rel="noopener">'+esc(label)+ic("outward",14)+'</a>').join("");
  dialog(v.name,'<video controls playsinline autoplay poster="videos/'+id+'.jpg" src="videos/'+id+'.mp4"></video>'+
   (track?'<div class="chapters" aria-label="章节">'+track+'</div>':"")+
   '<div class="content"><div class="links">'+related+'<a href="videos/'+id+'.mp4" download>下载影片'+ic("download",14)+'</a></div><p>'+esc(v.desc)+'</p></div>',"cinema");
  const el=$("dialog").querySelector("video");
  const marks=Array.from($("dialog").querySelectorAll("[data-jump]"));
  for(const [i,mark] of marks.entries())mark.onclick=()=>{
    el.currentTime=chapters[i][0];
    el.play().catch(()=>toast("请按播放键继续"));
  };
  const highlight=()=>{
    const current=chapters.findLastIndex(([time])=>time<=el.currentTime);
    for(const [i,mark] of marks.entries())mark.setAttribute("aria-current",String(i===current));
  };
  el.addEventListener("timeupdate",highlight);highlight();
  el.onerror=()=>{if(el.isConnected&&$("dialog").open)toast("请用系统播放器打开原始影片")};
 }
 function collection(name){
  m.page=name;ops.stop();header();hide("bench",true);hide("collection",false);
  const docs=ws.documents||[];
  const title={catalog:"机型",movies:"视频",library:"文档"}[name];
  const strap={catalog:ws.summary||all.length+ " 台压气机，"+[...all,...labs].reduce((n,c)=>n+c.choices.length,0)+" 个方案",movies:movieList().length+" 部影片",library:"使用手册与算例"}[name];
  let main="";
  if(name==="catalog"){
   main='<div class="catalog">'+all.map(c=>{
    const text=c.isH?"主叶与分流叶":c.rows+" 排 · "+c.count+" 片";
    const icon=c.poster?'<img src="'+esc(c.poster)+'" alt="'+esc(c.name)+' 的叶排">':ic("rotor",70);
    const match=c.matched?btn("choose-match_"+c.case,"曲面匹配","grad","quick","曲面匹配"):"";
    const cad=c.solids?.length?btn("solid-"+c.case,"基准叶片 STEP","layers","quick","STEP 文件"):"";
    const lab=labs.find(x=>x.origin===c.case);
    const assembly=ws.assembly?'<a class="quick" href="'+esc(ws.assembly)+'#'+esc(c.case)+'">'+ic("layers",15)+'装配</a>':"";
    const extra=(match||cad||lab||assembly)?'<footer>'+(lab?btn('jump-'+c.case+'!0','原始改型','blade','quick','改型'):'')+assembly+match+cad+'</footer>':"";
    return '<article>'+btn("jump-"+(lab?lab.id+"!B01":c.case+"!0"),c.name,"","showcase",'<div class="plate">'+icon+'<small>'+esc(c.row)+'</small></div><h2>'+esc(c.name)+ic("arrow",17)+'</h2><p>'+esc(text+" · "+((lab?.choices.length||0)+c.choices.length)+" 个方案")+'</p>')+extra+'</article>';
   }).join("")+'</div>';
  }else if(name==="movies"){
    main='<div class="films">'+movieList().map((v,i)=>btn("movie-"+v.id,v.name,"","film",
      '<div><img src="videos/'+esc(v.id)+'.jpg" alt=""><span>'+ic("play",23)+'</span></div>'+
      '<h2><small>'+pad(i+1)+'</small>'+esc(v.name)+'</h2><p>'+esc(v.desc)+'</p>')).join("")+'</div>';
  }else{
    main='<div class="docs">'+docs.map((d,i)=>'<a href="'+esc(d.path)+'" target="_blank" rel="noopener"><small>'+pad(i+1)+'</small><span><h2>'+esc(d.title)+'</h2><p>'+esc(d.caption)+'</p></span>'+ic("outward",21)+'</a>').join("")+'</div>';
  }
  set("collection",'<div class="collection-inner"><div class="collection-header"><div><h1>'+title+'</h1><p>'+esc(strap)+'</p></div>'+btn("back","返回","prev","outline")+'</div>'+main+'</div>');
  $("collection").scrollTop=0;
 }
 function help(){
  const shortcuts=[["拖动","旋转视角"],["滚轮或双指","缩放"],["Shift + 拖动","平移"],["点击叶片","定位最近可见采样点"],["双击或 R","恢复初始视角"],["Space","播放或暂停"],["← / →",m.lab?"改型幅度增减 5%":"逐截面或逐步查看"],["↑ / ↓","改型方案"],["1 / 2 / 3","整排、三叶、单叶"],["O / B / G","环视、轮廓、参数线"],...(m.lab?[["W","原型和当前方案分屏"]]:[]),["F","专注模式"],["Ctrl K","搜索机型与方案"]];
  dialog("视图帮助",'<div class="content">'+shortcuts.map(([k,v])=>'<div class="shortcut"><span>'+v+'</span><kbd>'+k+'</kbd></div>').join("")+
   '<p>选中叶片显示颜色，邻叶采用相同的周期几何。切换显示选项，可为整排着色。数值按未放大的三维坐标计算，图中截面为正投影。</p>'+
   (ws.confidential?'<p>仅供本地研究，禁止公开。'+(ws.classic?link(ws.classic,"第一版展示台"):"")+'</p>':"")+'</div>');
 }
 return {header,subscribe,history,chooser,search,collection,film,help};
}
window.PTGallery={create};
})();
