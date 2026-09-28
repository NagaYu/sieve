/* Sieve in-browser demo: page controller.
 * All auditing happens in worker.js (the real engine under Pyodide). This file only collects inputs,
 * enforces time limits by terminating the worker, and renders results. Every string that comes from the
 * user or from the engine is HTML-escaped before it is shown.
 */
"use strict";

const LIMIT_MS = { info: 180000, audit_context: 60000, audit_full: 60000, scan: 30000 };
const $ = (id) => document.getElementById(id);

let worker = null;
let nextId = 1;
const pending = new Map();
let examples = { context: [], full: [], scan: [] };

const VERDICT_INFO = {
  ok: { cls: "v-ok", side: "No problem found by the checks that ran." },
  retrieval_miss: { cls: "v-retrieval", side: "Retrieval side: the chunks do not contain the question's key terms. Fix retrieval before touching the prompt." },
  answerability_gap: { cls: "v-retrieval", side: "Retrieval side: the chunks are on topic but lack what the question asks for." },
  unsupported_answer: { cls: "v-generation", side: "Generation side: the answer states something no chunk supports." },
  bloated_context: { cls: "v-bloat", side: "Cost: most of the context tokens were never used or were duplicates." },
  unsafe_context: { cls: "v-unsafe", side: "Security: at least one chunk is unsafe to pass on. Reported first." },
  error: { cls: "v-error", side: "A check failed, so the result is incomplete — not clean." },
};
const DIAG_ORDER = ["unsafe_context", "retrieval_miss", "answerability_gap", "unsupported_answer", "bloated_context"];

function esc(value) {
  return String(value === undefined || value === null ? "" : value)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function setEngine(state, text) {
  const el = $("engine");
  el.className = "engine " + state;
  $("engine-text").textContent = text;
  for (const id of ["run-context", "run-full", "run-scan"]) $(id).disabled = state !== "ready";
}

function startWorker() {
  worker = new Worker("worker.js");
  worker.onmessage = (event) => {
    const msg = event.data || {};
    if (msg.type === "progress") {
      setEngine("loading", msg.msg);
    } else if (msg.type === "ready") {
      setEngine("ready", `${msg.info.app} · Python ${msg.info.python} · running in your browser`);
    } else if (msg.type === "fatal") {
      setEngine("failed", "The engine could not start: " + msg.msg);
    } else if (msg.type === "result") {
      const p = pending.get(msg.id);
      if (p) {
        clearTimeout(p.timer);
        pending.delete(msg.id);
        p.resolve(msg.result);
      }
    }
  };
  worker.onerror = (event) => setEngine("failed", "The engine stopped: " + (event.message || "unknown error"));
}

function restartWorker(reason) {
  if (worker) worker.terminate();
  for (const [, p] of pending) {
    clearTimeout(p.timer);
    p.resolve({ ok: false, error: { type: "timeout", message: reason } });
  }
  pending.clear();
  setEngine("loading", "Restarting the engine…");
  startWorker();
}

function call(fn, args) {
  return new Promise((resolve) => {
    const id = nextId++;
    const limit = LIMIT_MS[fn] || 30000;
    const timer = setTimeout(() => {
      restartWorker(`the engine did not finish within ${limit / 1000} s and was restarted. This is reported as an error, never as a clean audit.`);
    }, limit);
    pending.set(id, { resolve, timer });
    worker.postMessage({ id, fn, args });
  });
}

/* ───────────── input helpers ───────────── */

function parseChunks(raw) {
  const text = raw.trim();
  if (!text) return [];
  if (text.startsWith("[") || text.startsWith("{")) {
    try {
      return JSON.parse(text);
    } catch (err) {
      throw new Error("The chunks look like JSON but do not parse: " + err.message);
    }
  }
  return text.split(/\n\s*---\s*\n/).map((s) => s.trim()).filter(Boolean);
}

function fillSelect(sel, items) {
  sel.innerHTML = items.map((e, i) => `<option value="${i}">${esc(e.title)}</option>`).join("");
}

function chunksText(chunks) {
  return JSON.stringify(chunks, null, 2);
}

/* ───────────── renderers ───────────── */

function flagCell(v) {
  if (v === true) return '<span class="flag f-yes">YES</span>';
  if (v === false) return '<span class="flag f-no">no</span>';
  if (v === "error") return '<span class="flag f-error">error</span>';
  return '<span class="flag f-null">not evaluated</span>';
}

function verdictCard(res) {
  if (!res || res.ok === false && res.error && !res.verdict) {
    const e = (res && res.error) || {};
    return `<div class="error-box"><b>${esc(e.type || "error")}</b>: ${esc(e.message || "no result")}</div>`;
  }
  const v = res.verdict || "error";
  const info = VERDICT_INFO[v] || VERDICT_INFO.error;
  let html = `<div class="verdict ${info.cls}"><div><div class="big">${esc(v)}</div><div class="sub">${esc(info.side)}</div></div>`;
  html += `<div class="sub">failure side: <b>${esc(res.failure_side || "")}</b></div></div>`;
  if (res.ok === false && res.error) {
    html += `<div class="error-box"><b>${esc(res.error.type)}</b>: ${esc(res.error.message)}</div>`;
  }
  return html;
}

function diagnosisTable(res) {
  const d = res.diagnosis || {};
  let html = "<h3>Diagnosis</h3><div class='table-wrap'><table><tr><th>check</th><th>result</th></tr>";
  for (const k of DIAG_ORDER) html += `<tr><td><code>${esc(k)}</code></td><td>${flagCell(d[k])}</td></tr>`;
  html += "</table></div>";
  const ne = (res.meta && res.meta.not_evaluated) || [];
  if (ne.length) html += `<p class="muted">Not evaluated on this path: ${ne.map((x) => `<code>${esc(x)}</code>`).join(" ")}</p>`;
  return html;
}

function coverageBlock(res) {
  const c = res.coverage || {};
  if (!c || c.status === "not_evaluated" && !(c.key_terms || []).length) return "";
  const pct = typeof c.key_term_coverage === "number" ? (c.key_term_coverage * 100).toFixed(0) + "%" : "not evaluated";
  let html = "<h3>Coverage</h3><div class='kv'>";
  html += `<div>Question types</div><div>${(c.query_types || []).map((t) => `<code>${esc(t)}</code>`).join(" ") || "—"}</div>`;
  html += `<div>Key-term coverage</div><div><b>${esc(pct)}</b> (retrieval_miss below ${esc(((c.threshold || 0.5) * 100).toFixed(0))}%)</div>`;
  html += `<div>Key terms found</div><div>${(c.matched_terms || []).map((t) => `<code>${esc(t)}</code>`).join(" ") || "—"}</div>`;
  if ((c.partial_terms || []).length) html += `<div>Partly found</div><div>${c.partial_terms.map((t) => `<code>${esc(t)}</code>`).join(" ")}</div>`;
  html += `<div>Missing</div><div>${(c.missing_terms || []).map((t) => `<code>${esc(t)}</code>`).join(" ") || "none"}</div>`;
  html += `<div>Required elements</div><div>${(c.required_elements || []).map((t) => `<code>${esc(t)}</code>`).join(" ") || "—"}` +
    ((c.hard_requirements_missing || []).length ? ` · <b>missing: ${c.hard_requirements_missing.map((t) => `<code>${esc(t)}</code>`).join(" ")}</b>` : "") +
    ((c.required_elements_missing || []).filter((x) => !(c.hard_requirements_missing || []).includes(x)).length
      ? ` · advisory, not found: ${c.required_elements_missing.filter((x) => !(c.hard_requirements_missing || []).includes(x)).map((t) => `<code>${esc(t)}</code>`).join(" ")}` : "") + "</div>";
  if ((c.numeric_subtypes || []).length) html += `<div>Number expected</div><div>${c.numeric_subtypes.map((t) => `<code>${esc(t)}</code>`).join(" ")}</div>`;
  html += "</div>";
  if ((c.reasons || []).length) html += `<ul class="reasons">${c.reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul>`;
  return html;
}

function chunkTable(res, full) {
  const rows = res.chunks || [];
  if (!rows.length) return "";
  let html = "<h3>Chunks</h3><div class='table-wrap'><table><tr><th>chunk</th><th>rank</th><th>tokens</th><th>health</th><th>unsafe</th>";
  html += full ? "<th>used</th>" : "<th>likely used</th>";
  html += "<th>relevance</th><th>duplicate of</th><th>issues / threats</th></tr>";
  for (const e of rows) {
    const used = full ? e.used : e.likely_used;
    const usedCell = used === true ? '<span class="flag f-used">used</span>' : used === false ? '<span class="flag f-unused">unused</span>'
      : used === "error" ? '<span class="flag f-error">error</span>' : '<span class="flag f-null">undetermined</span>';
    const issues = Array.isArray(e.issues) ? e.issues.map((i) => i.type) : ["error"];
    const threats = Array.isArray(e.threats) ? e.threats.map((t) => `${t.family}/${t.severity}`) : ["error"];
    const sens = Array.isArray(e.sensitive) ? e.sensitive.map((s) => `${s.kind}/${s.confidence}`) : ["error"];
    const notes = [...new Set([...issues, ...threats, ...sens])].map((x) => `<code>${esc(x)}</code>`).join(" ");
    html += `<tr><td><code>${esc(e.chunk_id)}</code>${e.continuation_of_previous ? ' <span class="muted">(continuation)</span>' : ""}</td>` +
      `<td class="num">${esc(e.rank)}</td><td class="num">${esc(e.tokens)}</td><td class="num">${esc(e.health)}</td>` +
      `<td>${flagCell(e.unsafe)}</td><td>${usedCell}</td><td class="num">${e.relevance === null || e.relevance === undefined ? "—" : esc(e.relevance)}</td>` +
      `<td>${e.duplicate_of ? `<code>${esc(e.duplicate_of)}</code>` : ""}</td><td>${notes || "—"}</td></tr>`;
  }
  return html + "</table></div>";
}

function claimsBlock(res) {
  const a = res.attribution || {};
  if (a.status !== "ok") {
    return `<h3>Attribution</h3><p class="muted">${esc(a.status || "not evaluated")}${a.reason ? ": " + esc(a.reason) : ""}</p>`;
  }
  const pct = (x) => (typeof x === "number" ? (x * 100).toFixed(0) + "%" : "—");
  let html = "<h3>Attribution</h3><div class='kv'>";
  html += `<div>utilization_rate</div><div><b>${pct(a.utilization_rate)}</b> of the chunks supplied evidence</div>`;
  html += `<div>coverage</div><div><b>${pct(a.coverage)}</b> of the answer's statements could be checked (confidence: ${esc(a.confidence)})</div>`;
  html += `<div>claims</div><div>${esc(a.verified_claims)} verified of ${esc(a.total_claims)}</div></div>`;
  const claims = a.claim_attribution || [];
  if (claims.length) {
    html += "<div class='table-wrap'><table><tr><th>claim</th><th>type</th><th>status</th><th>chunk</th><th>how</th></tr>";
    for (const c of claims) {
      const cls = c.status === "unsupported" ? "st-bad" : c.status === "derived" ? "st-derived" : "st-ok";
      const how = c.derivation ? esc(c.derivation) : c.contradiction ? `contradicts <code>${esc(c.contradicted_by)}</code> (${esc(c.strength)})` : esc(c.match || "");
      html += `<tr><td>${esc(c.claim)}</td><td><code>${esc(c.type)}</code></td><td><span class="flag ${cls}">${esc(c.status)}</span></td>` +
        `<td>${(c.chunk_ids || []).map((x) => `<code>${esc(x)}</code>`).join(" ") || "—"}</td><td>${how}</td></tr>`;
    }
    html += "</table></div>";
  }
  if ((a.notes || []).length) html += `<ul class="reasons">${a.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul>`;
  return html;
}

function costBlock(res) {
  const c = res.cost || {};
  if (c.status !== "ok") return "";
  let html = "<h3>Wasted tokens</h3><div class='kv'>";
  html += `<div>wasted</div><div><b>${esc(c.wasted_tokens)}</b> of ${esc(c.total_tokens)} tokens (${typeof c.wasted_share === "number" ? (c.wasted_share * 100).toFixed(0) : "—"}%) · basis: <code>${esc(c.basis)}</code></div>`;
  if (c.price_in_per_1k) {
    html += `<div>cost</div><div>$${esc(c.wasted_cost_per_request)} per request · <b>$${esc(c.wasted_cost_monthly)}</b> per month at ${esc(c.monthly_requests)} requests</div>`;
  }
  return html + "</div>";
}

function recoBlock(res) {
  const r = res.recommendation || [];
  if (!r.length) return "";
  return `<h3>Recommendations</h3><ul class="reasons">${r.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
}

function segmentsBlock(segments, title) {
  if (!segments || !segments.some((s) => s[1])) return "";
  const body = segments.map(([t, lab]) => (lab ? `<mark class="hl hl-${esc(lab)}" title="${esc(lab)}">${esc(t)}</mark>` : esc(t))).join("");
  return `<h3>${esc(title)}</h3><pre class="hl-view">${body}</pre>`;
}

function safeContextBlock(res) {
  const s = res.safe_context || {};
  if (!(s.excluded_chunk_ids || []).length && !(s.redactions || []).length) return "";
  return `<h3>Safe-context proposal (not applied)</h3><p class="muted">${esc(s.note)}</p><div class="kv">` +
    `<div>excluded</div><div>${(s.excluded_chunk_ids || []).map((x) => `<code>${esc(x)}</code>`).join(" ") || "—"}</div>` +
    `<div>kept</div><div>${(s.kept_chunk_ids || []).map((x) => `<code>${esc(x)}</code>`).join(" ") || "—"}</div>` +
    `<div>masked secrets</div><div>${esc((s.redactions || []).length)}</div></div>`;
}

function rawJson(obj) {
  return `<details><summary>Result JSON (the same shape the API returns)</summary><pre class="json">${esc(JSON.stringify(obj, null, 2))}</pre></details>`;
}

function renderAudit(target, out, full) {
  const res = out && out.result ? out.result : out;
  let html = verdictCard(res);
  if (res && res.diagnosis) {
    html += diagnosisTable(res) + recoBlock(res) + coverageBlock(res);
    if (full) html += claimsBlock(res) + costBlock(res);
    else html += costBlock(res);
    html += chunkTable(res, full) + safeContextBlock(res) + segmentsBlock(out.segments, "Threat and secret positions (retrieved text is untrusted input)");
  }
  html += rawJson(res);
  $(target).innerHTML = html;
}

function renderScan(out) {
  if (!out || out.ok === false) {
    $("scan-results").innerHTML = `<div class="error-box"><b>${esc((out && out.error && out.error.type) || "error")}</b>: ${esc((out && out.error && out.error.message) || "the scan failed")}</div>` + rawJson(out);
    return;
  }
  const unsafe = out.unsafe;
  const cls = unsafe === true ? "v-unsafe" : unsafe === false ? "v-ok" : "v-error";
  const label = unsafe === true ? "unsafe" : unsafe === false ? "no unsafe finding" : "error";
  let html = `<div class="verdict ${cls}"><div><div class="big">${esc(label)}</div><div class="sub">${esc((out.reasons || []).join("; ") || "No high-severity finding and no two medium findings from different families.")}</div></div></div>`;
  const th = out.threats || [];
  if (th.length) {
    html += "<h3>Threat findings</h3><div class='table-wrap'><table><tr><th>family</th><th>rule</th><th>severity</th><th>position</th><th>match</th></tr>";
    for (const t of th) html += `<tr><td><code>${esc(t.family)}</code></td><td><code>${esc(t.pattern)}</code></td><td>${esc(t.severity)}</td><td class="num">${esc(t.start)}–${esc(t.end)}</td><td>${esc(t.match)}</td></tr>`;
    html += "</table></div>";
  }
  const se = out.sensitive || [];
  if (se.length) {
    html += "<h3>Secrets and personal data (masked)</h3><div class='table-wrap'><table><tr><th>kind</th><th>confidence</th><th>position</th><th>preview</th></tr>";
    for (const s of se) html += `<tr><td><code>${esc(s.kind)}</code></td><td>${esc(s.confidence)}</td><td class="num">${esc(s.start)}–${esc(s.end)}</td><td><code>${esc(s.preview)}</code></td></tr>`;
    html += "</table></div>";
  }
  if (!th.length && !se.length) html += '<p class="muted">No findings.</p>';
  const issues = ((out.health || {}).issues || []);
  if (issues.length) html += `<h3>Chunk health</h3><ul class="reasons">${issues.map((i) => `<li><code>${esc(i.type)}</code> ${esc(i.detail)}</li>`).join("")}</ul>`;
  html += segmentsBlock(out.segments, "Positions");
  html += rawJson(out);
  $("scan-results").innerHTML = html;
}

/* ───────────── actions ───────────── */

async function runContext() {
  const target = "ctx-results";
  let chunks;
  try { chunks = parseChunks($("ctx-chunks").value); } catch (err) { $(target).innerHTML = `<div class="error-box">${esc(err.message)}</div>`; return; }
  $(target).innerHTML = '<div class="placeholder">Auditing…</div>';
  renderAudit(target, await call("audit_context", [$("ctx-query").value, chunks]), false);
}

async function runFull() {
  const target = "full-results";
  let chunks;
  try { chunks = parseChunks($("full-chunks").value); } catch (err) { $(target).innerHTML = `<div class="error-box">${esc(err.message)}</div>`; return; }
  $(target).innerHTML = '<div class="placeholder">Auditing…</div>';
  const price = $("full-price").value === "" ? null : Number($("full-price").value);
  const monthly = $("full-monthly").value === "" ? null : Number($("full-monthly").value);
  renderAudit(target, await call("audit_full", [$("full-query").value, chunks, $("full-answer").value, price, monthly]), true);
}

async function runScan() {
  $("scan-results").innerHTML = '<div class="placeholder">Scanning…</div>';
  renderScan(await call("scan", [$("scan-text").value]));
}

function loadExample(kind, i) {
  const e = (examples[kind] || [])[Number(i)];
  if (!e) return;
  if (kind === "context") {
    $("ctx-query").value = e.query;
    $("ctx-chunks").value = chunksText(e.chunks);
  } else if (kind === "full") {
    $("full-query").value = e.query;
    $("full-chunks").value = chunksText(e.chunks);
    $("full-answer").value = e.answer;
  } else {
    $("scan-text").value = e.text;
  }
}

function setupTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => { b.classList.toggle("active", b === btn); b.setAttribute("aria-selected", b === btn ? "true" : "false"); });
      document.querySelectorAll(".panel").forEach((p) => { p.hidden = p.id !== "tab-" + btn.dataset.tab; });
    });
  });
}

async function init() {
  setupTabs();
  startWorker();
  try {
    examples = await fetch("examples.json").then((r) => r.json());
  } catch (err) {
    examples = { context: [], full: [], scan: [] };
  }
  fillSelect($("ctx-example"), examples.context);
  fillSelect($("full-example"), examples.full);
  fillSelect($("scan-example"), examples.scan);
  $("ctx-example").addEventListener("change", (e) => loadExample("context", e.target.value));
  $("full-example").addEventListener("change", (e) => loadExample("full", e.target.value));
  $("scan-example").addEventListener("change", (e) => loadExample("scan", e.target.value));
  loadExample("context", 0);
  loadExample("full", 0);
  loadExample("scan", 0);
  $("run-context").addEventListener("click", runContext);
  $("run-full").addEventListener("click", runFull);
  $("run-scan").addEventListener("click", runScan);
}

init();
