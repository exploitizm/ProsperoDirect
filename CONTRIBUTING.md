# Contributing

## What may come in

This project is MIT-licensed and clean-room. Once something is public, it cannot be taken back, so these rules come before everything else:

1. **Nothing from Sony or Nintendo.** No SDK headers, libraries, samples, documentation or tools' output, no system modules, firmware, keys or decrypted files.
2. **Nothing from a game.** No code, shaders, textures, captures, logs with its data, packs, compiler profiles or screenshots, also not in issues.
3. **No code from GPL or unlicensed projects.** You may learn a hardware fact from them. Then write your own code from the fact, name the source in
   [docs/research.md](docs/research.md), and do not work with their file open beside yours.
4. **MIT, BSD, Apache-2.0 or zlib code is welcome** if you name project, commit and file in `docs/research.md` (section 5) and keep its notice in
   [third_party/NOTICES.md](third_party/NOTICES.md).
5. **PS5 constants, structures and calls** need two independent sources or a probe of your own ([docs/hardware-findings.md](docs/hardware-findings.md)). Say which.
6. Section 2 of `docs/research.md` lists files of other projects that nobody who writes code here may open.

If you have worked with an SDK under an agreement, please do not contribute to the parts it covers.

`python3 tools/check_firewall.py` finds binary files, licence texts and private data. As a pre-commit hook:

```bash
printf '#!/bin/sh\nexec python3 tools/check_firewall.py --staged\n' > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

It cannot recognise a paraphrase. That is up to you.

## Changes

- Build and test as in [docs/using.md](docs/using.md#tests). CI does the same with GCC and Clang.
- `src/core`, `src/mem` and `src/platform` know nothing of NVN; `src/nvn2` knows nothing of any one game. What one game needs becomes a switch named after the behaviour.
- A change to what the GPU is told needs a check on a console, or must say that it had none.
- Short comments that say why. Measured numbers with their conditions.

## Reporting a problem

Open an issue and use the form. Useful: the version or commit, console model and firmware version, what you ran, and the log of the probe title (`/data/pagc`).
Read a log before you post it: remove addresses of your network and names of files you do not want to show. Do not attach crash dumps, captures or shader packs of a game.

For something that should not be public, such as private or copyrighted material found in this repository, use "Report a vulnerability" on the repository's Security page.
