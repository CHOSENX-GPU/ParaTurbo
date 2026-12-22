/* The build supplies the exact hashes of the runtime. Never cache user files. */
const root = new URL("runtime/", location.href).href;
const assets = new Map(Object.entries(runtime).map(([name, hash]) => [root + name, hash]));
const network = self.fetch.bind(self);
const pool = new Map();
const storage = self.caches?.open("paraturbo-runtime-v1").catch(() => null);
async function runtimeFile(url) {
  const cache = await storage;
  const key = url + "?sha256=" + assets.get(url);
  const hit = await cache?.match(key).catch(() => null);
  if (hit) return hit;
  const response = await network(url);
  if (!response.ok) throw Error("Runtime download failed: " + response.status);
  if (cache) {
    const hash = await crypto.subtle.digest("SHA-256", await response.clone().arrayBuffer());
    const digest = Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2,"0")).join("");
    if (digest !== assets.get(url)) throw Error("Runtime checksum mismatch");
    cache.put(key, response.clone()).catch(() => {});
  }
  return response;
}
// Pyodide fetches these same resources. Share in-flight requests with its loader.
self.fetch = async (input, options) => {
  const url = new URL(input.url || input, location.href).href;
  if (!assets.has(url) || (options?.method || input.method || "GET") !== "GET") {
    return network(input, options);
  }
  if (!pool.has(url)) pool.set(url, runtimeFile(url).catch(e => {pool.delete(url);throw e;}));
  const response = await pool.get(url);
  pool.delete(url);
  return response;
};
async function bytes(url) {
  const response = await fetch(url + "?v=" + revisions[url]);
  if (!response.ok) throw Error(url + " · " + response.status);
  return new Uint8Array(await response.arrayBuffer());
}
importScripts("runtime/pyodide.js");
const loaded = new Set();
const samples = new Map();
let activeInput, candidateInput;
async function identify(kind, file) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", file));
  return kind + ":" + hash.join(".");
}
let ready, science, chain = Promise.resolve();
async function boot() {
  for(const url of assets.keys()) {
    if(!/\.(whl|zip|wasm)$/.test(url) || pool.has(url))continue;
    const promise=runtimeFile(url);
    pool.set(url,promise);
    promise.catch(()=>pool.delete(url));
  }
  const engine = loadPyodide({ indexURL:root, packages:["numpy","pyyaml"] });
  const [core, bridge, py] = await Promise.all([bytes("core.zip"), bytes("bridge.py"), engine]);
  py.unpackArchive(core, "zip");
  py.runPython(new TextDecoder().decode(bridge));
  const api = {py};
  for (const name of ["register","evaluate","prepare","preview"]) api[name]=py.globals.get(name);
  return api;
}
function numeric(api) {
  return science ??= api.py.loadPackage("scipy").then(()=>api.prepare()).catch(e=>{
    science=null;throw e;
  });
}
function preview(api,id,args) {
  const array = api.preview(args);
  try {
    const buf=array.getBuffer("f64");
    try {
      const points=buf.data.slice();
      postMessage({id,points}, [points.buffer]);
    } finally { buf.release(); }
  } finally { array.destroy(); }
}
onmessage = ({data}) => {
  chain = chain.then(async () => {
    const {id,action,payload,file} = data;
    try {
      const key=payload.name;
      const args=JSON.stringify(payload);
      if(action==="sample" && samples.has(args)) {
        postMessage({id,value:samples.get(args)});return;
      }
      const api = await (ready ??= boot().catch(e=>{ready=null;throw e;}));
      let value;
      if(action==="warm") value=true;
      else if(action==="prepare") {
        await numeric(api);
        value=true;
      } else if(action==="import") {
        const hash=await identify(payload.kind,file);
        candidateInput=null;
        if(activeInput?.hash===hash) candidateInput=activeInput;
        else {
          const info=JSON.parse(api.register("candidate",payload.kind,new Uint8Array(file)));
          candidateInput={hash,info};
        }
        value=candidateInput.info;
      } else if(action==="accept") {
        if(!candidateInput)throw Error("Choose a file first.");
        if(candidateInput!==activeInput){
          samples.clear();
          api.evaluate("accept","{}");
          activeInput=candidateInput;
        }
        candidateInput=null;
        value=true;
      } else {
        if (!loaded.has(key) && key!=="local") {
          if(!/^(stage35|rotor37|rotor67|nasa_hecc|nasa_74a|ge_e3)$/.test(key)) throw Error("Unknown machine");
          api.register(key,"zip",await bytes(key+".zip"));
          loaded.add(key);
        }
        await numeric(api);
        if(action==="preview") return preview(api,id,args);
        value=JSON.parse(api.evaluate(action,args));
        if(action==="sample") {
          if(samples.size>=12)samples.delete(samples.keys().next().value);
          samples.set(args,value);
        }
      }
      postMessage({id,value});
      if(action==="import") numeric(api).catch(()=>{});
    } catch(err) {
      postMessage({id,error:String(err).trim().split("\n").at(-1)});
    }
  });
};
