#!/usr/bin/env python3
"""Refuse files that must never be in this repository (docs/research.md, "Firewall").

Why: the project is MIT and clean-room. One copied GPL file, Sony module or game shader would end that, and a rule
that nobody checks is not a rule.
How: python3 tools/check_firewall.py [ROOT]     exit 0 = clean, 1 = findings (one per line)
     python3 tools/check_firewall.py --self-test
     python3 tools/check_firewall.py --staged   for a pre-commit hook: the index, which is what a commit takes
In a git checkout it reads tracked and unignored files; elsewhere every file outside the top-level build folders.
Only in a git checkout, where files are on their way to others, it also refuses private data: home folders, addresses, logs, pictures.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SKIP_DIRS = {'.git', 'build', '.deps', '__pycache__', 'captures', 'corpus'}
# Content that is a console module, an executable, a compiled shader or a game container.
MAGICS = {
    b'\x7fELF': 'ELF binary',
    b'\x4f\x15\x3d\x1d': 'SELF (console executable)',
    b'\x54\x14\xf5\xee': 'SELF (console executable)',
    b'\x7fCNT': 'console package',
    b'\x03\x02\x23\x07': 'SPIR-V module',
    b'\x07\x23\x02\x03': 'SPIR-V module',
    b'NSO0': 'Switch executable',
    b'BNSH': 'Switch shader container',
    b'BNTX': 'Switch texture container',
    b'SARC': 'Switch archive',
    b'NUP\x01': 'prepared game package',
    b'MKBWCAP1': 'capture of a game',
    b'!PAGCR02': 'cooked capture of a game',
    b'AGSH': 'compiled shader',
    b'PAGCP01\0': 'shader pack',
    b'PAGCZ01\0': 'shader pack',
    b'\xfflprofi\x81': 'profile of a run',
    b'\x81iforpl\xff': 'profile of a run',
}
PICTURES = {b'\x89PNG': 'picture', b'\xff\xd8\xff': 'picture', b'RIFF': 'picture or sound', b'GIF8': 'picture', b'qoif': 'picture', b'DDS ': 'picture'}
SUFFIXES = {'.sprx', '.prx', '.self', '.pkg', '.nsp', '.xci', '.nca', '.nup', '.bnsh', '.bntx', '.spv', '.agcsh', '.keys',
            '.pdpack', '.pdpackz', '.cooked', '.capture', '.profdata', '.profraw'}
PRIVATE_SUFFIXES = {'.log', '.klog', '.ppm', '.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tga', '.mp4', '.csv', '.env'}
TITLES = {'PPSA99190'}   # the probe title
# Licence text in source files. Docs may name licences: they have to.
LICENCES = [re.compile(p, re.I) for p in (
    r'SPDX-License-Identifier:\s*[^\n]*\bA?L?GPL', r'GNU (Affero |Lesser |Library )?General Public License',
    r'SCE CONFIDENTIAL', r'Sony (Interactive|Computer) Entertainment[^\n]{0,80}(rights reserved|confidential)')]
# Private data, in any text. Each has a name for the finding; the match itself is not printed, so that a log of this check shows nothing.
PRIVATE = [(what, re.compile(p)) for what, p in (
    ('home folder', r'(?<![\w.])/(?:home|Users)/(?!runner\b|user\b|you\b)[\w.-]+|[A-Za-z]:\\\\?Users\\'),
    ('private cache or key folder', r'~/\.(?:cache|ssh|config|claude|local)\b|\$ENV\{HOME\}'),
    ('private network address', r'\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b'),
    ('e-mail address', r'\b[\w.+-]+@(?!users\.noreply\.github\.com|example\.(?:com|org))[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|de|me|io|dev|au|uk)\b'),
    ('access token', r'\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}|sk-[A-Za-z0-9_-]{30,})\b|-----BEGIN [A-Z ]*PRIVATE KEY'),
)]
TITLE = re.compile(r'\b(?:PPSA|CUSA)\d{5}\b')
CODE = {'.c', '.h', '.cpp', '.hpp', '.cc', '.s', '.py', '.glsl', '.vert', '.frag', '.comp', '.mesh', '.task',
        '.cmake', '.ld', '.sh', '.pipe', '.cxx', '.hh', '.inc', '.hlsl'}
CODE_NAMES = {'copying', 'license', 'license.txt', 'license.md', 'makefile', 'cmakelists.txt', 'notice'}
MAX_BYTES = 1 << 20   # nothing we write by hand is this large


def git(root: Path, *args: str) -> bytes | None:
    r = subprocess.run(['git', '-C', str(root), *args], capture_output=True, check=False)
    return r.stdout if r.returncode == 0 else None


def names(out: bytes):
    return [os.fsdecode(n) for n in out.split(b'\0') if n]   # fsdecode: a file name need not be UTF-8


def on_disk(p: Path):
    """The file's bytes, or a finding's text: a link can point outside the tree, and a huge file is refused unread."""
    try:
        if p.is_symlink():
            return 'symbolic link (its target would escape the check)'
        size = p.stat().st_size
        return f'{size} bytes, over the {MAX_BYTES} limit' if size > MAX_BYTES else p.read_bytes()
    except OSError as e:
        return f'cannot be read: {e.strerror}'


def tree(root: Path, staged: bool):
    """Yields (relative name, bytes or a finding's text). staged: the index, which is what a commit takes."""
    index = git(root, 'ls-files', '-sz')
    if index is None:
        for p in root.rglob('*'):
            rel = p.relative_to(root)
            if rel.parts[0] not in SKIP_DIRS and '__pycache__' not in rel.parts and (p.is_symlink() or p.is_file()):
                yield str(rel), on_disk(p)
        return
    seen = set()
    for entry in names(index):
        info, name = entry.split('\t', 1)
        mode, blob, _ = info.split()
        seen.add(name)
        if mode == '160000':
            yield name, 'submodule (its content is not checked)'
        elif mode == '120000':
            yield name, 'symbolic link (its target would escape the check)'
        elif staged:
            size = int(git(root, 'cat-file', '-s', blob) or 0)
            yield name, git(root, 'cat-file', 'blob', blob) if size <= MAX_BYTES else f'{size} bytes, over the {MAX_BYTES} limit'
        elif (root / name).exists():   # deleted in the working tree: nothing to read
            yield name, on_disk(root / name)
    if not staged:
        for name in names(git(root, 'ls-files', '-oz', '--exclude-standard') or b''):
            if name not in seen:
                yield name, on_disk(root / name)


def check(root: Path, staged: bool = False):
    found, shared = [], git(root, 'rev-parse', '--git-dir') is not None
    for name, data in tree(root, staged):
        rel, suffix = Path(name), Path(name).suffix.lower()
        shown = name.encode('utf-8', 'backslashreplace').decode()
        if suffix in SUFFIXES:
            found.append(f'{shown}: file type {suffix} is not allowed')
        if not isinstance(data, bytes):
            found.append(f'{shown}: {data or "cannot be read from the index"}')
            continue
        found += [f'{shown}: {what}' for magic, what in MAGICS.items() if data.startswith(magic)]
        if (suffix in CODE or rel.name.lower() in CODE_NAMES) and rel.as_posix() != 'tools/check_firewall.py':
            text = data.decode('utf-8', 'replace')
            found += [f'{shown}: licence or notice text matches /{r.pattern}/' for r in LICENCES if r.search(text)]
        if shared:
            if suffix in PRIVATE_SUFFIXES:
                found.append(f'{shown}: file type {suffix} may be a log or a picture of a game')
            found += [f'{shown}: {what}' for magic, what in PICTURES.items() if data.startswith(magic)]
            if rel.as_posix() != 'tools/check_firewall.py' and b'\0' not in data:
                for i, line in enumerate(data.decode('utf-8', 'replace').splitlines(), 1):
                    found += [f'{shown}:{i}: {what}' for what, r in PRIVATE if r.search(line)]
                    if set(TITLE.findall(line)) - TITLES:
                        found.append(f'{shown}:{i}: title ID of another title')
    return sorted(found)


BAD = {   # file name: (content, what the finding must say)
    'a.dat': (b'\x7fELF\x02\x01', 'ELF'), 'b.dat': (b'\x03\x02\x23\x07rest', 'SPIR-V'), 'c.PRX': (b'x', 'file type'),
    'd.dat': (b'BNSH....', 'shader container'), 'e.c': (b'// SPDX-License-Identifier: GPL-3.0-or-later\n', 'licence'),
    'f.H': (b'/* GNU General Public License */\n', 'licence'), 'g.h': (b'/* SCE CONFIDENTIAL */\n', 'licence'),
    'h.txt': (b'a' * (MAX_BYTES + 1), 'limit'), 'CMakeLists.txt': (b'# GNU General Public License\n', 'licence'),
    's.dat': (b'PAGCP01\0....', 'shader pack'), 'x.pdpackz': (b'x', 'file type'), 'y.dat': (b'NUP\x01', 'game package'),
    'COPYING': (b'GNU Library General Public License\n', 'licence'), 'src/build/x.c': (b'// SPDX-License-Identifier: LGPL-2.1\n', 'licence'),
}
BAD_SHARED = {   # refused only in a git checkout
    'p/home.md': (b'see /home/somebody/x\n', 'home folder'), 'p/cache.txt': (b'x\n~/.cache/a\n', 'cache'), 'p/ip.sh': (b'nc 192.168.1.2 9021\n', 'network'),
    'p/mail.md': (b'write to a.person@mail.com\n', 'e-mail'), 'p/title.py': (b'T = "PPSA12345"\n', 'title ID'), 'p/run.log': (b'x\n', 'file type'),
    'p/shot': (b'\x89PNG\r\n', 'picture'), 'p/key.txt': (b'-----BEGIN RSA PRIVATE KEY-----\n', 'token'),
}
GOOD = {'me.md': b'1+me@users.noreply.github.com, PPSA99190, 127.0.0.1, 10.1, /home/you/x\n',
        'ok.c': b'// SPDX-License-Identifier: MIT\nint x;\n', 'notes.md': b'That tool is under the GNU General Public License.\n',
        'LICENSE': b'MIT License\n'}


def self_test() -> int:
    """Each planted violation must give its own finding, on disk and in git, and a clean tree none: a checker that finds
    nothing proves nothing."""
    fails = []

    def put(d, name, data):
        Path(d, name).parent.mkdir(parents=True, exist_ok=True)
        Path(d, name).write_bytes(data)
    for use_git in (False, True):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            if use_git:
                git(root, 'init', '-q')
            for name, data in GOOD.items():
                put(d, name, data)
            put(d, 'build/out.o', b'\x7fELF')
            put(d, '.gitignore', b'/build/\n')
            if (f := check(root)):
                fails.append(f'clean tree, git={use_git}: {f}')
            for name, (data, _) in [*BAD.items(), *BAD_SHARED.items()]:
                put(d, name, data)
            Path(d, 'link.md').symlink_to('/etc/hostname')
            found = check(root)
            for name, (_, what) in [*BAD.items(), ('link.md', (b'', 'symbolic link'))]:
                if not any(x.startswith(name + ':') and what in x for x in found):
                    fails.append(f'planted {name} not found, git={use_git}')
            for name, (_, what) in BAD_SHARED.items():
                if any(x.startswith(name + ':') and what in x for x in found) != use_git:
                    fails.append(f'planted {name}: wrong with git={use_git}')
            if use_git:   # staged and then cleaned up on disk: only the index still shows it
                git(root, 'add', '-A')
                put(d, 'e.c', b'int x;\n')
                if any(x.startswith('e.c:') for x in check(root)) or not any(x.startswith('e.c:') for x in check(root, staged=True)):
                    fails.append('a staged violation cleaned up on disk')
    print('\n'.join(fails) or 'self-test: passed')
    return 1 if fails else 0


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument('root', nargs='?', default=Path(__file__).resolve().parent.parent, type=Path)
    a.add_argument('--staged', action='store_true')
    a.add_argument('--self-test', action='store_true')
    o = a.parse_args()
    if o.self_test:
        return self_test()
    found = check(o.root.resolve(), o.staged)
    print('\n'.join(found) if found else 'firewall: clean')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())
