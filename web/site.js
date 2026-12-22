/* Browser transport for the existing viewer. Python owns all numerical operations. */
window.browserEngine = (() => {
  const el = id => document.getElementById(id);
  const lang = () => document.documentElement.lang === 'en';
  const say = (cn,en) => lang() ? en : cn;
  let worker, serial=0, initialized=false, install, file, model;
  const pending=new Map();
  function status(text, error=false){
    el('engineStatus').textContent=text;
    el('engineStatus').classList.toggle('error',error);
  }
  function boot(){
    if(worker) return;
    worker=new Worker("worker.js");
    worker.onmessage=({data})=>{
      const job=pending.get(data.id);
      if(!job)return;
      pending.delete(data.id);
      document.body.classList.toggle('inFlight',pending.size>0);
      if(data.error) {
        job.reject(Error(data.error));
        status(data.error,true);
        return;
      }
      initialized=true;
      if(!pending.size && job.action!=='preview')status(say('浏览器内计算','Running locally'));
      if(data.points){
        const points=data.points;
        let offset=0;
        const side=()=>Array.from({length:33},()=>[points[offset++],points[offset++],points[offset++]]);
        job.resolve({xyz:Array.from({length:13},()=>[side(),side()])});
      }else job.resolve(data.value);
    };
    worker.onerror=e=>{
      const err=Error(e.message || 'Worker unavailable');
      for(const job of pending.values())job.reject(err);
      pending.clear();
      worker.terminate();worker=null;initialized=false;document.body.classList.remove('inFlight');status(err.message,true);
    };
  }
  function run(action,payload,buffer){
    boot();
    if(!initialized)status(say('准备本地内核…','Preparing engine…'));
    else if(!['sample','preview'].includes(action))status(say('计算中…','Computing…'));
    return new Promise((resolve,reject)=>{
      const id=++serial;
      pending.set(id,{resolve,reject,action});
      if(action!=='preview')document.body.classList.add('inFlight');
      worker.postMessage({id,action,payload,file:buffer},buffer?[buffer]:[]);
    });
  }
  function select(key){
    const local=key==='local';
    for(const id of ['book','csv','useLesson','assets']) if(el(id))el(id).hidden=local;
    el('lessonMode').disabled=local;
    document.body.classList.toggle('localGeometry',local);
    if(!local) {
      el('csv').href=key+'.zip';
      el('csv').download=key+'.zip';
      el('csv').textContent='ZIP';
      el('filelinks').innerHTML='<a href="'+key+'.zip" download>'+key+'.zip</a>';
    }
  }
  async function load(f){
    if(!f)return;
    file=f;model=null;
    el('useGeometry').disabled=true;
    el('geometryFile').textContent=f.name;
    const info=el('importInfo');
    if(!/\.(geomturbo|zip)$/i.test(f.name)||f.size>64*1024**2){
      info.textContent=say('请选择 64 MiB 以内的 .geomTurbo 或 .zip 文件。','Choose .geomTurbo or .zip, up to 64 MiB.');return;
    }
    info.textContent=initialized?say('正在检查文件与坐标…','Checking geometry…'):
      say('首次加载计算内核，文件留在本机…','Loading the engine. Your file stays on this device…');
    try{
      const buffer=await f.arrayBuffer();
      if(file!==f)return;
      const result=await run('import',{kind:/\.zip$/i.test(f.name)?'zip':'geomturbo',name:'local'},buffer);
      if(file!==f)return;
      model={...result,label:f.name};
      info.replaceChildren();
      const title=document.createElement('b');
      title.textContent=say('叶排 · 周期数 · 叶身 · 转速','Row · sectors · bodies · speed');
      info.append(title);
      for(const [row,count,bodies] of result.geometry.rows){
        const item=document.createElement('div');
        item.textContent=[row,count,bodies.length,(result.rpm[row]??'—')+' rpm'].join('   ·   ');
        info.append(item);
      }
      el('useGeometry').disabled=false;
    }catch(err){
      if(file!==f)return;
      const tips=[
        [/BadZipFile|not a zip/i, '无法读取 ZIP，请重新压缩几何文件夹。','Invalid ZIP. Compress the geometry folder again.'],
        [/checksum|SHA-256/i, '校验值与文件不符。请恢复原件，或按格式说明建立自己的新几何。','Checksum mismatch. Restore the template or follow the guide for new geometry.'],
        [/geometry.toml|CSV set/i, '请检查 geometry.toml 及每排 CSV 文件名。','Check geometry.toml and the CSV filename for every row.'],
        [/UNITS-FACTOR/i, '请声明有效的长度换算系数 UNITS-FACTOR。','Specify a positive UNITS-FACTOR.'],
        [/SECTIONAL/i, '需要 pressure 和 suction 两侧的 SECTIONAL XYZ 坐标。','Supply SECTIONAL XYZ points on both sides.']
      ];
      const hint=tips.find(([pattern])=>pattern.test(err.message));
      info.textContent=hint?say(hint[1],hint[2]):err.message;
      status(say('导入失败','Import failed'),true);
    }
  }
  function mount(callback){
    install=callback;
    el('change').insertAdjacentHTML('afterend','<button id="importOpen" class="accent">＋ <span class="zh">导入几何</span><span class="en">Import</span></button>');
    document.body.insertAdjacentHTML('beforeend',`
      <dialog id="importBox">
        <form method="dialog"><button aria-label="Close">×</button></form>
        <h2 class="zh">导入几何</h2><h2 class="en">Import geometry</h2>
        <p class="zh">文件留在浏览器内。请先保存当前设计，新导入会替换上一次导入。</p>
        <p class="en">Files stay in this browser. Save your design before replacing an import.</p>
        <label id="dropArea"><input type="file" id="geometryInput" accept=".zip,.geomTurbo" hidden>
          <strong id="geometryFile"><span class="zh">选择文件，或拖放到这里</span><span class="en">Choose a file or drop it here</span></strong>
          <small>SECTIONAL .geomTurbo &nbsp; / &nbsp; CSV + geometry.toml (.zip) · 64 MiB</small>
        </label>
        <p class="zh">轴线 +Z，原点 (0, 0, 0)。CSV 使用米；geomTurbo 需声明 UNITS-FACTOR。单个 CSV、STEP 和设计 JSON 不能作为几何导入。</p>
        <p class="en">Use +Z at the origin. CSV uses metres. geomTurbo requires UNITS-FACTOR. Single CSV files, STEP and design JSON are not geometry inputs.</p>
        <a href="formats.html" target="_blank" rel="noopener"><span class="zh">查看格式、单位和完整示例 ↗</span><span class="en">Format guide and examples ↗</span></a>
        <div id="importInfo" aria-live="polite"></div>
        <button class="accent" id="useGeometry" disabled><span class="zh">进入设计</span><span class="en">Open design</span></button>
      </dialog>`);
    el('list').insertAdjacentHTML('afterend','<a class="guideLink" target="_blank" rel="noopener" href="formats.html"><span class="zh">几何格式与示例 ↗</span><span class="en">Geometry guide ↗</span></a>');
    el('serverState').insertAdjacentHTML('beforebegin','<small id="engineStatus" aria-live="polite"></small>');
    document.querySelectorAll('a[href="formats.html"]').forEach(a=>{
      a.onclick=()=>{a.href='formats.html?lang='+(lang()?'en':'zh')};
    });
    view = workspace();
    el('importOpen').onclick=()=>{
      el('importBox').showModal();
      if(!initialized)run('warm',{}).catch(()=>{});
    };
    el('geometryInput').onchange=e=>{load(e.target.files[0]);e.target.value='';};
    el('dropArea').ondragover=e=>e.preventDefault();
    el('dropArea').ondrop=e=>{e.preventDefault();load(e.dataTransfer.files[0]);};
    el('useGeometry').onclick=async()=>{
      if(!model)return;
      el('useGeometry').disabled=true;
      const selected=model;
      try{
        await run('accept',{name:'local'});
        if(selected===model){install(selected);el('importBox').close();}
      }catch(err){el('importInfo').textContent=err.message;}
    };
  }
  function idle(){
    requestAnimationFrame(()=>{
      boot();
      if(!navigator.connection?.saveData && !/2g/.test(navigator.connection?.effectiveType||"")){
        run("warm",{}).then(()=>{
          setTimeout(()=>{
            if(!file && !pending.size && !el('importBox').open)run('prepare',{}).catch(()=>{});
          },400);
        }).catch(()=>{});
      }
    });
    el('serverState').hidden=true;
    el('engineStatus').innerHTML='<span class="zh">预览 · 正在准备内核</span><span class="en">Preparing engine</span>';
  }
  let view;
  function busy(flag){document.body.classList.toggle("sampling",flag);}
  return {run,mount,select,idle,busy,view:s=>view?.(s)};
})();
