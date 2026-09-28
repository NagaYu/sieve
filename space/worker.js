/* Sieve in-browser engine.
 *
 * Runs the real Sieve engine (sieve.py, byte-identical to app.py of the Gradio build) under Pyodide
 * inside this Web Worker. The page talks to it with {id, fn, args} messages and enforces a wall-clock
 * limit by terminating the worker, so a pathological input can never freeze the page and is always
 * reported as an error, never as a clean audit.
 */
"use strict";

const PYODIDE_SOURCES = [
  "https://cdn.jsdelivr.net/pyodide/v0.28.3/full/",
  "https://cdn.jsdelivr.net/pyodide/v0.28.0/full/",
];

let pyodide = null;
let bridge = null;

function progress(msg) {
  self.postMessage({ type: "progress", msg });
}

async function boot() {
  let lastError = null;
  for (const base of PYODIDE_SOURCES) {
    try {
      progress("Loading the Python runtime (first visit: about 10 MB)…");
      importScripts(base + "pyodide.js");
      pyodide = await loadPyodide({ indexURL: base });
      break;
    } catch (err) {
      lastError = err;
      pyodide = null;
    }
  }
  if (!pyodide) {
    throw new Error("could not load Pyodide: " + String(lastError));
  }
  progress("Loading pandas…");
  await pyodide.loadPackage(["pandas"]);
  progress("Loading the Sieve engine…");
  const [engine, web] = await Promise.all([
    fetch("sieve.py").then((r) => { if (!r.ok) throw new Error("sieve.py: HTTP " + r.status); return r.text(); }),
    fetch("sieve_web.py").then((r) => { if (!r.ok) throw new Error("sieve_web.py: HTTP " + r.status); return r.text(); }),
  ]);
  pyodide.FS.mkdirTree("/home/pyodide/sieve");
  pyodide.FS.writeFile("/home/pyodide/sieve/sieve.py", engine);
  pyodide.FS.writeFile("/home/pyodide/sieve/sieve_web.py", web);
  pyodide.runPython(
    "import sys, logging\n" +
    "sys.path.insert(0, '/home/pyodide/sieve')\n" +
    "logging.disable(logging.CRITICAL)\n" +
    "import sieve_web\n"
  );
  bridge = pyodide.globals.get("sieve_web");
  const info = JSON.parse(bridge.call("info", "[]"));
  self.postMessage({ type: "ready", info });
}

const booting = boot().catch((err) => {
  self.postMessage({ type: "fatal", msg: String(err && err.message ? err.message : err) });
  throw err;
});

self.onmessage = async (event) => {
  const { id, fn, args } = event.data || {};
  try {
    await booting;
    const out = bridge.call(String(fn), JSON.stringify(args === undefined ? [] : args));
    self.postMessage({ type: "result", id, result: JSON.parse(out) });
  } catch (err) {
    self.postMessage({ type: "result", id, result: { ok: false, error: { type: "worker_error", message: String(err && err.message ? err.message : err) } } });
  }
};
