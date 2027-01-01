# Changelog

The interface is 0.x: a minor version may change it, a patch version does not.

## 0.1.0 - not yet released

First public version.

- `pdirect`: device, memory with a low and a main heap, sparse memory, image layouts and descriptors, graphics, compute, mesh and task pipelines, recording into chunks, barriers,
  indirect draws, timestamps, display.
- `pdirect_nvn2`: runs NVN2 op logs.
- `pdirect-cc`: SPIR-V to `.agcsh` 1.0, from Mesa 26.3.3.
- `tools/build_ps5.py --library`: the library for linking into a title, without an SDK.
- `tools/pdpack.py`: looks into, merges and compresses shader packs.

Known limits are in the [README](README.md#limits).
