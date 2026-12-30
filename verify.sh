#!/usr/bin/env bash
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== [1/6] Refuse optimized Python (-O / PYTHONOPTIMIZE=1) ==="
set +e
python3 -O scripts/prove_theorem_1.py >/dev/null 2>&1
RC_O=$?
PYTHONOPTIMIZE=1 python3 scripts/manifest_check.py verify >/dev/null 2>&1
RC_ENV=$?
set -e
if [ "$RC_O" -ne 2 ] || [ "$RC_ENV" -ne 2 ]; then
  echo "FAIL: expected literal exit 2 for -O ($RC_O) and PYTHONOPTIMIZE=1 ($RC_ENV)" >&2
  exit 1
fi
echo "OK: -O exit=$RC_O, PYTHONOPTIMIZE=1 exit=$RC_ENV"

echo "=== [2/6] Run Python theorems T1-T4 and dynamic literature audit ==="
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
if [ -d "${ROOT}/../cache/txt" ]; then
  python3 -B scripts/audit_literature.py
else
  echo "INFO: private PDF cache absent (clean-clone mode); validating committed data/audit_report.json"
  python3 -B -c '
import json
d = json.loads(open("data/audit_report.json", encoding="utf-8").read())
assert d["n_checked_by_calculation"] == len(d["checked_by_calculation"]) >= 10
assert d["n_flagged"] == sum(1 for c in d["checked_by_calculation"] if c["flagged"])
assert all(("verified" not in c and "confirmed" not in c) for c in d["checked_by_calculation"])
print("OK: committed audit_report.json verified")
'
fi

echo "=== [3/6] Compile & run zero-warning ISO C++17 PDE solver and cross-check ==="
TMPBIN1="$(mktemp)"
TMPBIN2="$(mktemp)"
trap 'rm -f "$TMPBIN1" "$TMPBIN2"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/tf_brezis_lieb.cpp -o "$TMPBIN1"
g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/cross_check.cpp -o "$TMPBIN2"
"$TMPBIN1" > data/brezis_lieb_3d.json
"$TMPBIN2" > data/cpp_cross_check.json
python3 -B scripts/check_cross_check.py

echo "=== [4/6] Adversarial tamper test suite (36 tests) ==="
python3 -B scripts/run_tamper_tests.py

echo "=== [5/6] Hygiene checks (PYC_COUNT, LEAK_HITS, forbidden files) ==="
PYC_COUNT="$(python3 -B -c '
import pathlib
print(sum(1 for p in pathlib.Path(".").rglob("*") if ".git" not in p.parts and (p.suffix in (".pyc",".pyo") or p.name == "__pycache__")))
')"
LEAK_HITS="$(python3 -B -c '
import pathlib, re
pats = [re.compile(s) for s in [
    "/psc" + "ratch/",
    "/glo" + "bal/homes/",
    "gh" + "p_[A-Za-z0-9]{20,}",
    "gh" + "o_[A-Za-z0-9]{20,}",
    "xhu" + "ang6",
]]
hits = 0
for p in pathlib.Path(".").rglob("*"):
    if not p.is_file() or ".git" in p.parts:
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except Exception:
        continue
    for pat in pats:
        if pat.search(txt):
            print("LEAK:", p, pat.pattern)
            hits += 1
print(hits)
' | tail -n 1)"
PDF_COUNT="$(python3 -B -c '
import pathlib
print(sum(1 for p in pathlib.Path(".").rglob("*") if p.is_file() and ".git" not in p.parts and p.suffix.lower() in (".pdf",".tex")))
')"
echo "PYC_COUNT=$PYC_COUNT LEAK_HITS=$LEAK_HITS PDF_TEX_COUNT=$PDF_COUNT"
test "$PYC_COUNT" -eq 0
test "$LEAK_HITS" -eq 0
test "$PDF_COUNT" -eq 0

echo "=== [6/6] SHA-256 manifest verification ==="
python3 -B scripts/manifest_check.py verify
echo "VERIFY PASS"
