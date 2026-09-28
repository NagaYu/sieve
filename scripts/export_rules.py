#!/usr/bin/env python3
"""Write hf/model/rules.json: a machine-readable inventory of every rule the Sieve engine uses.

The inventory is documentation. The engine does not load it; the rules live in app.py (= sieve.py).
    python scripts/export_rules.py          # rewrite hf/model/rules.json
    python scripts/export_rules.py --check  # exit 1 if rules.json is out of date
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("gradio", None)
import app  # noqa: E402


def build() -> dict:
    """Guarantees: returns the rule inventory (threat rules, secret rules, units, question types, thresholds) as plain JSON data."""
    threat = [{"family": fam, "rule": name, "severity": sev, "pattern": pat.pattern,
               "prefilter": hint.pattern if hint is not None else None}
              for fam, name, sev, pat, hint in app._INJECTION_RULES]
    threat += [{"family": fam, "rule": name, "severity": sev, "pattern": pat.pattern, "prefilter": None, "case_sensitive": True}
               for fam, name, sev, pat in app._CASE_RULES]
    secrets = [{"kind": kind, "confidence": conf, "pattern": pat.pattern} for kind, conf, pat in app._SECRET_RULES]
    units: dict[str, list] = {}
    for unit, (cls, factor) in sorted(app._UNITS.items()):
        units.setdefault(cls, []).append({"unit": unit, "factor_to_base": factor})
    return {
        "engine": "sieve", "version": app.SIEVE_VERSION,
        "note": "Documentation only: the engine does not read this file. The rules are defined in sieve.py (= app.py).",
        "unsafe_rule": "A chunk is unsafe if any finding is high severity, or medium findings from two different families "
                       "appear together (medium rules listed in noncounting_medium never count toward that), or a "
                       "high-confidence secret or card number is present.",
        "threat_rules": threat,
        "noncounting_medium": sorted(app._NONCOUNTING_MEDIUM),
        "obfuscated_phrases": list(app._SQUEEZED_PHRASES),
        "multilingual_phrases": sorted(app._MULTILINGUAL_PHRASES),
        "secret_rules": secrets,
        "question_types": {k: v.pattern for k, v in app._QTYPE_PATTERNS.items()},
        "type_requirements": {k: {"element": e, "level": lv} for k, (e, lv) in app._TYPE_REQUIREMENTS.items()},
        "numeric_subtypes": {k: v.pattern for k, v in app._NUMERIC_SUBTYPES.items()},
        "units": units,
        "defaults": {"MISS_THRESHOLD": app.CFG.miss_threshold, "BLOAT_THRESHOLD": app.CFG.bloat_threshold,
                     "DUP_HAMMING": app.CFG.dup_hamming, "MAX_CHUNKS": app.CFG.max_chunks,
                     "MAX_TEXT_CHARS": app.CFG.max_text_chars, "negation_check_limit": app._NEGATION_CHECK_LIMIT},
        "counts": {"threat_rules": len(threat), "secret_rules": len(secrets), "units": len(app._UNITS)},
    }


def main() -> int:
    """Guarantees: writes rules.json, or with --check returns 1 when the file differs from the current engine."""
    text = json.dumps(build(), ensure_ascii=False, indent=1) + "\n"
    path = ROOT / "hf" / "model" / "rules.json"
    if "--check" in sys.argv:
        same = path.exists() and path.read_text(encoding="utf-8") == text
        if not same:
            print("hf/model/rules.json is out of date (run scripts/export_rules.py)")
        return 0 if same else 1
    path.write_text(text, encoding="utf-8")
    print("hf/model/rules.json", build()["counts"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
