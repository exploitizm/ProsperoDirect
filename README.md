# ProsperoDirect

A thin C library that draws on the PS5 by writing the GPU's commands itself: straight into GPU memory, submitted through the system's own driver,
without Vulkan, Mesa's RADV or VMA. It is made for homebrew, and above all for static recompilations of games. MIT licence.

**This is an independent, clean-room project.** It is not connected with Sony, Nintendo or AMD, nor with other homebrew projects that have "Prospero" in their
names, such as ProsperoStore. It contains no SDK material of any of them and no game content, and it is not an SDK. It runs on consoles that already run homebrew and does
nothing to make a console do so.

Names in the code begin with `pdirect_`, the headers are in `include/pdirect`, the library is `libpdirect.a`. Only the folder `/data/pagc` on the console and the first bytes of
shader packs still have the project's first short name.

## What is in it

- **`pdirect`**, the core: memory, images and descriptors, pipelines, recording on several threads, barriers, indirect draws, mesh and task shaders, sparse
  memory, display.
- **`pdirect_nvn2`**, an adapter on top of it for games recompiled from the Switch 2's NVN2. It reads a log of NVN2 commands and draws it.
- **`pdirect-cc`**, an offline shader compiler, SPIR-V to `.agcsh`, built from Mesa 26.3.3 and a patch.
- A **software GPU** for the PC that checks and runs the same commands, and a probe title for the console.

## Limits

- Version 0.1.0. **The interface is 0.x and may change with every minor version**: pin a commit.
- Tested on one base PS5 only. Not on a PS5 Pro, not on other firmware versions.
- One game uses it so far, [mkw-pit-stop](https://github.com/exploitizm/mkw-pit-stop), through the adapter.
- Not available: occlusion queries, async compute, a second source colour for blending, DCC, variable rate shading. Mesh shaders whose groups need waves of 64 threads are refused.
- Nothing compiles shaders on the console. All of a game's shaders are compiled before, on a PC.
- At race starts of that game single frames take longer than with Vulkan (see "worst frame" below). The cause is being looked for.
- Two small differences from the Vulkan picture are unexplained: the rim of a tail light and part of a tuft of grass, in three captured frames.

## First example

On a PC with CMake 3.20, Ninja, Python 3, LLVM's `llvm-mc`, and GCC or Clang:

```bash
cmake -S . -B build/host -G Ninja
cmake --build build/host
build/host/first gears.ppm
```

[examples/first.c](examples/first.c) opens the device, draws three gears and saves them. The software GPU executes the very commands the console would get.
[examples/demo.c](examples/demo.c) is how they are recorded.

The same scene on a PS5 needs Clang and LLD too, and no SDK:

```bash
python3 tools/build_ps5.py --steps "hello triangle gears:600"
```

Copy `build/ps5/PPSA99190` to `/data/homebrew` and start "pdirect probes". It writes its log to `/data/pagc`.

## Add it to a game

```bash
python3 tools/build_ps5.py --library
```

makes `build/ps5/lib/libpdirect.a`. Link it, add `include/` to the include path, and see [docs/using.md](docs/using.md) for the names it needs from the game, the
shaders, and the adapter's callbacks.

## Measured

Base PS5, 1 January 2027: mkw-pit-stop with game version 1.9.0, fixed resolution 2560x1440, medians of three Grand Prix runs each.
"Vulkan" is that project's own back end through RADV, for these CPU times with one recording thread like ours. As it ships it records four players on several threads.

| | 1 player | Vulkan | 4 players | Vulkan |
|---|---|---|---|---|
| CPU time to record a draw | 2.84 µs | 6.05 µs | 2.29 µs | 5.04 µs |
| GPU time a frame | 5.00 ms | 5.24 ms | 13.30 ms | 15.49 ms |
| Mean frame | 16.76 ms | 16.82 ms | 27.0 ms | 34.2 ms |
| 99th-percentile frame | 17.0 ms | 22.4 ms | 42.4 ms | 47.3 ms |
| **Worst frame** | **113.6 ms** | 96.3 ms | **141.2 ms** | 97.0 ms |
| Least free memory | 3,150 MiB | 2,101 MiB | 2,138 MiB | 439 MiB |

The library was built with a compiler profile recorded while that game ran. The profile is not public, because it comes from a game. **A build without one records more
slowly**: in a replay of one race on the console, 1.95 instead of 1.63 µs a draw. `tools/profile.sh` makes a profile from your own capture.

## Tests

```bash
ctest --test-dir build/host --output-on-failure -j4
```

CMake adds more tests once the shader compiler and its test files have been built ([docs/using.md](docs/using.md#tests)).

| Read | For |
|---|---|
| [docs/using.md](docs/using.md) | Building, linking, shaders, shader packs, tests, the probe title |
| [docs/architecture.md](docs/architecture.md) | How it works, and why it is made that way |
| [docs/hardware-findings.md](docs/hardware-findings.md) | What is known about the PS5's GPU and driver, and how well |
| [docs/research.md](docs/research.md) | Sources, licences, the choice of the compiler |
| [CONTRIBUTING.md](CONTRIBUTING.md) | What may come in, and how to report a problem |
| [CHANGELOG.md](CHANGELOG.md) | Versions |

## Licence

MIT, see [LICENSE](LICENSE). Parts come from Mesa, mkw-pit-stop, LAS Recomp, MacNativeGames, d2r-mobile, h1k421's `nvn.h` and deko3d:
[third_party/NOTICES.md](third_party/NOTICES.md) has their notices and must go with copies of this code.

PlayStation and PS5 are trademarks of Sony Interactive Entertainment. Nintendo Switch is a trademark of Nintendo. They are named here only to say what the software runs on or reads.
