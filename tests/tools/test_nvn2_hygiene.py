#!/usr/bin/env python3
"""M6 gate 1 hygiene check: pdirect_nvn2 and its example must stay game-free and use only L1 public headers."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NVN2_FILES = sorted([
    *ROOT.glob("include/pdirect/nvn2*.h"),
    *ROOT.glob("src/nvn2/*.[ch]"),
    *ROOT.glob("examples/nvn2_scene*.[ch]"),
    *ROOT.glob("shaders/nvn2_*.s"),
])
L1_FILES = sorted([
    *ROOT.glob("src/core/*.[ch]"),
    *ROOT.glob("src/mem/*.[ch]"),
    *ROOT.glob("src/pm4/*.[ch]"),
    *ROOT.glob("src/agcsh/*.[ch]"),
    *ROOT.glob("src/platform/*.[ch]"),
])

BAD_GAME = re.compile(r"\b(?:MKW_[A-Z0-9_]*|mario|kart|mkw-recomp|mkw-pit-stop|main\+0x[0-9a-f]+|subsdk[0-9])\b", re.I)
BAD_PRIVATE_INC = re.compile(r'#\s*include\s*[<"](?:\.\./)?(?:core|pm4|mem|platform|agcsh)/')
BAD_L1_NVN2 = re.compile(r'#\s*include\s*[<"].*nvn2')

errors = []
if not NVN2_FILES:
    errors.append("no pdirect_nvn2 files found")

for p in NVN2_FILES:
    text = p.read_text(encoding="utf-8", errors="replace")
    rel = p.relative_to(ROOT)
    for lineno, line in enumerate(text.splitlines(), 1):
        m = BAD_GAME.search(line)
        if m:
            errors.append(f"{rel}:{lineno}: game-specific identifier '{m.group(0)}'")
        if BAD_PRIVATE_INC.search(line):
            errors.append(f"{rel}:{lineno}: includes L1 private header: {line.strip()}")

for p in L1_FILES:
    text = p.read_text(encoding="utf-8", errors="replace")
    rel = p.relative_to(ROOT)
    for lineno, line in enumerate(text.splitlines(), 1):
        if BAD_L1_NVN2.search(line):
            errors.append(f"{rel}:{lineno}: L1 must not include nvn2: {line.strip()}")

if errors:
    for e in errors:
        print(f"nvn2_hygiene FAIL: {e}", file=sys.stderr)
    sys.exit(1)

print(f"nvn2_hygiene: clean ({len(NVN2_FILES)} L2/example files, {len(L1_FILES)} L1 files checked)")
