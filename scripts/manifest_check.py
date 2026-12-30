"""Build or verify manifest.json SHA-256 checksums for the PC-586 repository."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import enforce_debug_mode, write_json

enforce_debug_mode()

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "manifest.json"
EXCLUDE_DIRS = {".git", "__pycache__", "logs"}
EXCLUDE_FILES = {"manifest.json", "ISSUE_BODY.md"}


def collect_files() -> dict[str, str]:
    out = {}
    for p in sorted(REPO.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if rel.name in EXCLUDE_FILES or rel.suffix in {".pyc", ".pyo", ".pdf"}:
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        out[rel.as_posix()] = h
    return out


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    files = collect_files()
    if mode == "write":
        digest = write_json(MANIFEST, {"schema": "pc586-manifest/1", "files": files})
        print(f"MANIFEST WRITTEN: {len(files)} files, sha256={digest}")
        return
    if mode == "verify":
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
        expected = data["files"]
        if set(files.keys()) != set(expected.keys()):
            missing = sorted(set(expected) - set(files))
            extra = sorted(set(files) - set(expected))
            print(f"MANIFEST FAIL: missing={missing}, extra={extra}", file=sys.stderr)
            sys.exit(1)
        for k, h in files.items():
            if expected[k] != h:
                print(f"MANIFEST FAIL: hash mismatch on {k}", file=sys.stderr)
                sys.exit(1)
        print(f"MANIFEST OK: {len(files)} files verified")
        return
    print(f"Usage: {sys.argv[0]} [write|verify]", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
