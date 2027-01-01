#!/usr/bin/env python3
"""Work with shader packs: many compiled shaders and their variants in one file, as tools/replay/prep_shaders.py writes them.

  python3 tools/pdpack.py info FILE                        what is in a .pdpack or .pdpackz
  python3 tools/pdpack.py merge A.pdpack B.pdpack OUT.pdpack  the entries of both; of two alike B's
  python3 tools/pdpack.py compress IN.pdpack OUT.pdpackz      the same shaders in about a fifth of the size, to be kept in memory

A pack made from a game's shaders is part of that game: it never enters this repository. Needs Python 3.14 (compression.zstd).

.pdpack, little-endian: "PAGCP01\\0", u32 entries, u32 version; the entries; their data. An entry (72 bytes) is the SHA-256 of the SPIR-V, u32 stage,
colour format, instance rate, alpha function, offset and size of the .agcsh, offset and count of the storage records (PdirectNvn2Storage), then u8:
five of PdirectNvn2Shader's cs_*, has_task, cull, has_reads (then the first two are a mask of the vertex attributes that are read).
.pdpackz: "PAGCZ01\\0", u32 entries, 1, blocks, dictionary bytes; the entries, with offsets inside their block; u32 the block of each;
{u64 offset, u32 packed, u32 whole} for each block; the dictionary; the blocks. A block is a zstd frame with all variants of one shader.
"""
import argparse
import random
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HEAD, ENTRY, BLOCK = struct.Struct("<8sII"), struct.Struct("<32sIIIIIIIIBBBBBBBB"), struct.Struct("<QII")
STAGES = ("vs", "fs", "gs", "tcs", "tes", "cs", "task", "mesh")
KEY, STAGE, CODE, CODE_SIZE, STORE, STORES, TASK, CULL = 0, 1, 5, 6, 7, 8, 14, 15   # places in an entry
DICTIONARY, SAMPLES, SAMPLE_BYTES = 112 << 10, 3000, 65536


def load(path):
    """version, [(entry as a list, code, storage records)]"""
    b = path.read_bytes()
    magic, count, version = HEAD.unpack_from(b) if len(b) >= HEAD.size else (b"", 0, 0)
    if magic != b"PAGCP01\0" or HEAD.size + count * ENTRY.size > len(b):
        raise SystemExit(f"{path}: not a .pdpack, or cut off")
    out = []
    for i in range(count):
        e = list(ENTRY.unpack_from(b, HEAD.size + ENTRY.size * i))
        if max(e[CODE] + e[CODE_SIZE], e[STORE] + 8 * e[STORES]) > len(b) or e[STAGE] >= len(STAGES):
            raise SystemExit(f"{path}: entry {i} is damaged")
        out.append((e, b[e[CODE]:e[CODE] + e[CODE_SIZE]], b[e[STORE]:e[STORE] + 8 * e[STORES]]))
    return version, out


def merge(a, b, out):
    (version, first), (other, second) = load(a), load(b)
    if version != other:
        raise SystemExit("the packs have different versions")
    all_ = {(e[KEY], *e[1:5], e[TASK], e[CULL]): (e, code, store) for e, code, store in first + second}
    o = bytearray(HEAD.size + ENTRY.size * len(all_))
    HEAD.pack_into(o, 0, b"PAGCP01\0", len(all_), version)
    for i, k in enumerate(sorted(all_)):
        e, code, store = all_[k]
        o += bytes(-len(o) % 256)
        e[CODE] = len(o)
        o += code
        o += bytes(-len(o) % 8)
        e[STORE] = len(o) if store else 0
        o += store
        ENTRY.pack_into(o, HEAD.size + ENTRY.size * i, *e)
    out.write_bytes(o)
    print(f"{out}: {len(all_)} entries, {len(o)} bytes")


def compress(src, out, jobs):
    from compression import zstd
    groups = {}
    for e, code, store in load(src)[1]:
        groups.setdefault((e[STAGE], e[KEY]), []).append((e, code, store))
    entries, block_of, blobs = [], [], []
    for k in sorted(groups):
        blob = bytearray()
        for e, code, store in sorted(groups[k], key=lambda x: (x[0][2:5], x[0][TASK:CULL + 1])):
            blob += bytes(-len(blob) % 8)
            e[CODE] = len(blob)
            blob += code
            blob += bytes(-len(blob) % 8)
            e[STORE] = len(blob)
            blob += store
            entries.append(ENTRY.pack(*e))
            block_of.append(len(blobs))
        blobs.append(bytes(blob))
    if not blobs:
        raise SystemExit(f"{src}: no shaders")
    random.seed(1)                                                               # the same pack gives the same file
    shared, content = None, b""
    try:
        shared = zstd.train_dict([x[:SAMPLE_BYTES] for x in random.sample(blobs, min(SAMPLES, len(blobs)))], DICTIONARY)
        content = shared.dict_content
    except (zstd.ZstdError, ValueError):
        print("too few shaders for a common dictionary: packed without one")
    how = {zstd.CompressionParameter.compression_level: 19, zstd.CompressionParameter.checksum_flag: 1}
    with ThreadPoolExecutor(jobs) as pool:
        packed = list(pool.map(lambda x: zstd.compress(x, options=how, zstd_dict=shared), blobs))
    table, at = bytearray(), 0
    for c, x in zip(packed, blobs):
        table += BLOCK.pack(at, len(c), len(x))
        at += len(c)
    o = struct.pack("<8sIIII", b"PAGCZ01\0", len(entries), 1, len(blobs), len(content)) + b"".join(entries) + struct.pack(f"<{len(block_of)}I", *block_of) + table + content + b"".join(packed)
    out.write_bytes(o)
    print(f"{out}: {len(entries)} shaders in {len(blobs)} blocks, {len(o)} bytes, largest block {max(map(len, blobs))} bytes")


def load_z(path):
    """As load, out of a .pdpackz: unpacks everything."""
    from compression import zstd
    b = path.read_bytes()
    _, count, version, blocks, shared = struct.unpack_from("<8sIIII", b)
    of_at = 24 + count * ENTRY.size
    block_at = of_at + 4 * count
    shared_at = block_at + blocks * BLOCK.size
    data = shared_at + shared
    how = {"zstd_dict": zstd.ZstdDict(b[shared_at:data], is_raw=b[shared_at:shared_at + 4] != b"\x37\xa4\x30\xec")} if shared else {}
    whole = []
    for i in range(blocks):
        at, packed, size = BLOCK.unpack_from(b, block_at + i * BLOCK.size)
        whole.append(zstd.decompress(b[data + at:data + at + packed], **how))
        if len(whole[-1]) != size:
            raise SystemExit(f"{path}: block {i} is damaged")
    out = []
    for i in range(count):
        e, w = list(ENTRY.unpack_from(b, 24 + ENTRY.size * i)), whole[struct.unpack_from("<I", b, of_at + 4 * i)[0]]
        out.append((e, w[e[CODE]:e[CODE] + e[CODE_SIZE]], w[e[STORE]:e[STORE] + 8 * e[STORES]]))
    return version, out


def info(path):
    with path.open("rb") as f:
        small = f.read(8) == b"PAGCZ01\0"
    _, all_ = load_z(path) if small else load(path)
    print(f"{path}: {path.stat().st_size} bytes, {len(all_)} variants of {len({e[KEY] for e, _, _ in all_})} shaders, {sum(len(c) for _, c, _ in all_)} bytes of code")
    for i, name in enumerate(STAGES):
        if (n := sum(e[STAGE] == i for e, _, _ in all_)):
            print(f"  {name:4} {n}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("info").add_argument("file", type=Path)
    m = sub.add_parser("merge")
    for n in ("a", "b", "out"):
        m.add_argument(n, type=Path)
    c = sub.add_parser("compress")
    c.add_argument("src", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("-j", "--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.what == "info":
        info(a.file)
    elif a.what == "merge":
        merge(a.a, a.b, a.out)
    else:
        compress(a.src, a.out, a.jobs)


if __name__ == "__main__":
    sys.exit(main())
