#!/usr/bin/env python3
"""Keep the published copies of the engine identical to app.py.

    python scripts/sync_artifacts.py          # copy app.py to space/sieve.py and hf/model/sieve.py
    python scripts/sync_artifacts.py --check  # exit 1 if any copy differs (used in CI)
"""
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "app.py"
COPIES = [ROOT / "space" / "sieve.py", ROOT / "hf" / "model" / "sieve.py"]


def digest(path: Path) -> str:
    """Guarantees: returns the sha256 of a file, or an empty string if it does not exist."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def main() -> int:
    """Guarantees: copies app.py to every published location, or with --check reports stale copies and returns 1."""
    want = digest(SOURCE)
    if "--check" in sys.argv:
        stale = [str(p.relative_to(ROOT)) for p in COPIES if digest(p) != want]
        for p in stale:
            print(f"out of date: {p} (run scripts/sync_artifacts.py)")
        return 1 if stale else 0
    for p in COPIES:
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SOURCE, p)
        print(f"{p.relative_to(ROOT)}  sha256 {want[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
