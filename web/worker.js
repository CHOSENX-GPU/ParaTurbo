/* All geometry computation stays in this dedicated worker. */
const loaded = new Set();
async function bytes(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error(url + " · " + response.status);
  return new Uint8Array(await response.arrayBuffer());
}
async function boot() {
  importScripts("runtime/pyodide.js");
  const py = await loadPyodide({ indexURL: new URL("runtime/",location.href).href });
  const [core, bridge] = await Promise.all([bytes("core.zip"), bytes("bridge.py"),
    py.loadPackage(["numpy", "scipy", "pyyaml"])]);
  py.unpackArchive(core, "zip");
  py.runPython(new TextDecoder().decode(bridge));
  return {register:py.globals.get("register"),evaluate:py.globals.get("evaluate")};
}
let ready, chain = Promise.resolve();
onmessage = ({data}) => {
  chain = chain.then(async () => {
    const {id, action, payload, file} = data;
    try {
      const api = await (ready ??= boot());
      const key = payload.name;
      let value;
      if (action === "import") {
        value = api.register("candidate", payload.kind, new Uint8Array(file));
      } else if (action === "accept") {
        value = api.evaluate("accept", "{}");
      } else {
        if (!loaded.has(key) && key !== "local") {
          if (!/^(stage35|rotor37|rotor67|nasa_hecc|nasa_74a|ge_e3)$/.test(key)) throw Error("Unknown machine");
          api.register(key, "zip", await bytes(key+".zip"));
          loaded.add(key);
        }
        value = api.evaluate(action, JSON.stringify(payload));
      }
      postMessage({id, value:JSON.parse(value)});
    } catch (err) {
      postMessage({id,error:String(err).trim().split("\n").slice(-2).join(" ")});
    }
  });
};
