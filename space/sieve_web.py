"""
sieve_web - the thin bridge between the in-browser page and the real Sieve engine.

The page runs this module under Pyodide inside a Web Worker. `sieve.py` next to it is byte-identical to
`app.py` of the Gradio build (the CI checks this); nothing about the audit is re-implemented here.
Gradio is not available in the browser, so `sieve.py` skips building its UI and exposes only the engine.

Every call is whitelisted, takes JSON-serializable arguments and returns a JSON string. The page enforces
a wall-clock limit by terminating the whole worker, so a pathological input can stop only the worker,
never the page, and the result is shown as an error, never as a clean audit.
"""
from __future__ import annotations

import json
import sys
from typing import Any

import sieve

sieve._QUIET.on = True  # the in-memory dashboard is not shown in the browser; do not keep audit records


def info() -> dict:
    """Guarantees: returns the engine version, Python version and runtime limits (no side effects)."""
    return {
        "app": f"Sieve {sieve.SIEVE_VERSION}",
        "python": sys.version.split()[0],
        "max_chunks": sieve.CFG.max_chunks,
        "max_text_chars": sieve.CFG.max_text_chars,
    }


def _segments(res: dict, chunks: Any) -> list:
    """Guarantees: returns the threat/sensitive-data highlight spans of the audited chunks as [text, label|null] pairs."""
    try:
        return [[t, lab] for t, lab in sieve._highlight_segments(res, chunks)]
    except Exception:  # noqa: BLE001 - highlighting is decoration; the audit result itself is always returned
        return []


def audit_context(query: Any, chunks: Any) -> dict:
    """Guarantees: runs the pre-generation audit (audit_context) with the real engine and adds highlight spans."""
    res = sieve.audit_context(query, chunks)
    return {"result": res, "segments": _segments(res, chunks)}


def audit_full(query: Any, chunks: Any, answer: Any, price_in_per_1k: Any = None, monthly_requests: Any = None) -> dict:
    """Guarantees: runs the post-generation audit (audit_full) with the real engine and adds highlight spans."""
    res = sieve.audit_full(query, chunks, answer, None, None, price_in_per_1k, monthly_requests)
    return {"result": res, "segments": _segments(res, chunks)}


def scan(text: Any) -> dict:
    """Guarantees: scans one chunk for injection, hidden text and secrets, and returns findings, the unsafe verdict and spans."""
    chunk = {"chunk_id": "chunk", "text": text if isinstance(text, str) else str(text)}
    threats = sieve.scan_injection(chunk)
    secrets = sieve.scan_sensitive(chunk)
    if not isinstance(threats, list) or not isinstance(secrets, list):
        return {"ok": False, "unsafe": "error", "threats": threats, "sensitive": secrets, "segments": []}
    unsafe, reasons = sieve._chunk_unsafe(threats, secrets)
    fake = {"chunks": [{"chunk_id": "chunk", "threats": threats, "sensitive": secrets}]}
    return {"ok": True, "unsafe": unsafe, "reasons": reasons, "threats": threats, "sensitive": secrets,
            "health": sieve.check_chunk(chunk), "segments": _segments(fake, [chunk])}


_FUNCS = {"info": info, "audit_context": audit_context, "audit_full": audit_full, "scan": scan}


def call(fn: str, args_json: str) -> str:
    """Guarantees: calls one whitelisted function with JSON arguments and returns a JSON string; any exception becomes ok:false (never raises)."""
    try:
        func = _FUNCS[fn]
        args = json.loads(args_json) if args_json else []
        result = func(*args) if isinstance(args, list) else func(args)
    except Exception as exc:  # noqa: BLE001 - the page must always get an answer
        result = {"ok": False, "error": {"type": "internal_error", "message": f"{type(exc).__name__}: {exc}"}}
    return json.dumps(result, ensure_ascii=False, default=str)
