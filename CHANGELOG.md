# Changelog

The interface is 0.x: a minor version may change it, a patch version does not.

## 0.1.0 - not yet released

First public version.

- `pdirect`: device, memory with a low and a main heap, sparse memory, image layouts and descriptors, graphics, compute, mesh and task pipelines, recording into chunks, barriers,
  indirect draws, timestamps, display.
- `pdirect_nvn2`: runs NVN2 op logs.
- `pdirect_nvn2_trim_images`, `pdirect_nvn2_release_idle` with `PdirectNvn2Host.guest_idle`: a port gives memory back before it runs out.
- `PdirectNvn2Host.uniform_bytes`: uniform blocks as the game's submit found them, for a port that records later.
- `pdirect-cc`: SPIR-V to `.agcsh` 1.0, from Mesa 26.3.3.
- `tools/build_ps5.py --library`: the library for linking into a title, without an SDK.
- `tools/replay/list_shaders.py`, `tools/replay/prep_shaders.py`: from a folder of SPIR-V to a list of variants and a compiled pack.
- `tools/shaderc/build.py --portable linux|windows`: `pdirect-cc` as one file to pass on; `prep_shaders.py --resume` goes on where a stopped run was.
- `tools/pdpack.py`: looks into, merges and compresses shader packs.

Known limits are in the [README](README.md#limits).
