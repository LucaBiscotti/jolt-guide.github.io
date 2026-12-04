// JOLT Playground engine: runs jolt-py (a Python port of Bazaarvoice Jolt, the library used by NiFi)
// inside Pyodide, in a Web Worker so that a slow spec never freezes the page.
"use strict";

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
const FILES = [
  "jolt_trace.py",
  "pyjolt/__init__.py",
  "pyjolt/chainr.py",
  "pyjolt/exceptions.py",
  "pyjolt/_common/__init__.py",
  "pyjolt/_common/functions.py",
  "pyjolt/_common/paths.py",
  "pyjolt/_common/spec.py",
  "pyjolt/_common/util.py",
  "pyjolt/transforms/__init__.py",
  "pyjolt/transforms/base.py",
  "pyjolt/transforms/cardinality.py",
  "pyjolt/transforms/default.py",
  "pyjolt/transforms/modify.py",
  "pyjolt/transforms/remove.py",
  "pyjolt/transforms/shift.py",
  "pyjolt/transforms/sort.py",
];
const ROOT = "/home/pyodide/jolt";

let apiRun = null;

async function boot() {
  postMessage({ type: "progress", text: "loading the JOLT engine (first time only, a few MB)…" });
  importScripts(PYODIDE + "pyodide.js");
  const py = await loadPyodide({ indexURL: PYODIDE });
  const sources = await Promise.all(FILES.map(async (f) => {
    const r = await fetch("py/" + f, { cache: "no-cache" });
    if (!r.ok) throw new Error(`cannot load py/${f} (HTTP ${r.status})`);
    return [f, await r.text()];
  }));
  for (const [f, text] of sources) {
    const path = `${ROOT}/${f}`;
    py.FS.mkdirTree(path.slice(0, path.lastIndexOf("/")));
    py.FS.writeFile(path, text);
  }
  py.runPython(`import sys\nsys.path.insert(0, "${ROOT}")\nimport jolt_trace`);
  apiRun = py.pyimport("jolt_trace").api_run;
  postMessage({ type: "ready" });
}

const booting = boot().catch((e) => postMessage({ type: "fatal", error: String(e && e.message || e) }));

onmessage = async (e) => {
  const { id, dsl, spec, input, expected } = e.data;
  await booting;
  if (!apiRun) return;
  let result;
  try {
    result = apiRun(dsl, spec, input, expected || "");
  } catch (err) {
    result = JSON.stringify({ steps: [], output: null, operations: [],
      error: { message: "Engine error: " + String(err && err.message || err).split("\n").slice(-2).join(" "), step: null, where: "spec" } });
  }
  postMessage({ type: "result", id, result });
};
