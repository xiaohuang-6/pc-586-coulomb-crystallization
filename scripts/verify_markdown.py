"""Validate OpenRSI Physics Commons issue Markdown formatting, exact 18 ### headers,
zero nested ###/####, zero > ```math, balanced $ and $$, and leak hygiene.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import enforce_debug_mode

enforce_debug_mode()

EXPECTED_HEADERS = [
    "Problem",
    "Which open part does this address?",
    "Earlier submissions this builds on",
    "Result",
    "Claim",
    "Checker verdict",
    "Materials",
    "AI trajectory",
    "Sources used",
    "Tools used",
    "AI models and settings",
    "Harness",
    "Approximate AI working time",
    "Tokens or cost",
    "Contributors",
    "Notes",
    "Confirmation",
    "Credit consent",
]


def check_markdown(text: str) -> list[str]:
    errs = []
    # Strip fenced code blocks before header/math checks
    lines = text.splitlines()
    in_fence = False
    headers = []
    for idx, line in enumerate(lines, 1):
        if re.match(r"^\s*>\s*```math", line):
            errs.append(f"L{idx}: forbidden '> ```math' blockquote fence")
        if re.match(r"^\s*```", line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            lvl = len(m.group(1))
            if lvl == 3:
                headers.append(m.group(2).strip())
            elif lvl >= 4:
                errs.append(f"L{idx}: forbidden nested heading level {lvl}: {line}")
        if re.match(r"^\s+###", line):
            errs.append(f"L{idx}: forbidden indented/nested ### heading: {line}")

    if headers != EXPECTED_HEADERS:
        errs.append(f"Header mismatch: got {len(headers)} headers: {headers}")

    # Balance $$ and $ outside fenced code blocks and inline backticks
    stripped = re.sub(r"```.*?```", "", text, flags=re.S)
    stripped = re.sub(r"`[^`\n]*`", "", stripped)
    dd = len(re.findall(r"\$\$", stripped))
    if dd % 2 != 0:
        errs.append(f"Unbalanced $$ count: {dd}")
    # Remove $$ pairs then count unescaped single $
    no_dd = stripped.replace("$$", "")
    singles = len(re.findall(r"(?<!\\)\$", no_dd))
    if singles % 2 != 0:
        errs.append(f"Unbalanced single $ count: {singles}")

    # Leak scan (paths/secrets) with split literals so this file never self-triggers
    leak_pats = [
        "/psc" + "ratch/",
        "/glo" + "bal/homes/",
        "gh" + "p_[A-Za-z0-9]{20,}",
        "gh" + "o_[A-Za-z0-9]{20,}",
        "xhu" + "ang6",
    ]
    for pat in leak_pats:
        if re.search(pat, text):
            errs.append(f"Leak pattern matched: {pat}")

    return errs


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "ISSUE_BODY.md"
    text = path.read_text(encoding="utf-8")
    errs = check_markdown(text)
    if errs:
        for e in errs:
            print(f"FAIL: {e}", file=sys.stderr)
        sys.exit(1)
    print(f"MARKDOWN OK: {path.name} ({len(EXPECTED_HEADERS)} exact ### headers, balanced math, 0 leaks)")


if __name__ == "__main__":
    main()
