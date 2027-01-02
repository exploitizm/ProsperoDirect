#!/usr/bin/env python3
"""Compile all SPIR-V shaders listed by `pdirect_replay --list-shaders` via pdirect-cc,
verify every output .agcsh with tools/isa_check.py, and pack them into a .pdpack binary pack.

Usage:
  python3 tools/replay/prep_shaders.py LIST.txt SPIRV_SOURCE OUT.pdpack [--jobs N] [--work DIR]
  SPIRV_SOURCE may be a directory of <sha256>.spv / <sha256>.res.json files or a NUP v1 archive.

With --work DIR and --resume, shaders that an earlier run left compiled in DIR are taken as they are: a run that was stopped goes on where it was,
and a new list compiles only what is new. A file counts only if compiler, SPIR-V and every line of its job are the same.
"""
from __future__ import annotations

import argparse
import hashlib
from compression import zstd
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

STAGE_NUM = {"vs": 0, "fs": 1, "gs": 2, "tcs": 3, "tes": 4, "cs": 5, "task": 6, "mesh": 7}
PDIRECT_CC = Path(__file__).resolve().parents[2] / "build" / "shaderc" / "pdirect-cc"
ISA_CHECK = Path(__file__).resolve().parents[1] / "isa_check.py"

PDPACK_HDR = struct.Struct("<8sII")
PDPACK_ENTRY = struct.Struct("<32sIIIIIIIIBBBBBBBB")
STORAGE_REC = struct.Struct("<HBBI")

AGCSH_HEADER = struct.calcsize("<IHHIIIIIBBBBQQQII")  # PdirectShHeader

assert PDPACK_HDR.size == 16
assert PDPACK_ENTRY.size == 72
assert STORAGE_REC.size == 8

# Minimal clean-room NUP v1 reader (MIT NUP v1 specification, no external dependencies).
_NUP_SUPER = struct.Struct("<4sHHQQ32sQQII16s32s")
_NUP_TOC_H = struct.Struct("<4sIQQQQQ")
_NUP_PKG = struct.Struct("<QIIIIBBHIQI20s")
_NUP_DIR = struct.Struct("<IIIIQ")
_NUP_FILE = struct.Struct("<IIQQQ32sBBH12s")


class NupArchive:
    def __init__(self, path: Path) -> None:
        self._fp = path.open("rb")
        sb = self._fp.read(_NUP_SUPER.size)
        magic, hdr_sz, _ver, toc_off, toc_sz, _sha, blob_off, _fsz, pkg_n, _fl, _u, _r = _NUP_SUPER.unpack(sb)
        if magic != b"NUP\x01":
            raise ValueError(f"{path}: bad NUP magic {magic!r}")
        self._blob_off = blob_off
        self._fp.seek(toc_off)
        toc = self._fp.read(toc_sz)
        tmagic, _tpn, dir_n, file_n, str_off, str_sz, _tr = _NUP_TOC_H.unpack_from(toc, 0)
        if tmagic != b"TOC\x01":
            raise ValueError(f"{path}: bad TOC magic {tmagic!r}")
        pos = _NUP_TOC_H.size
        pkg_end = pos + pkg_n * _NUP_PKG.size
        dir_end = pkg_end + dir_n * _NUP_DIR.size
        file_end = dir_end + file_n * _NUP_FILE.size
        strings = memoryview(toc)[str_off : str_off + str_sz]
        self.files: dict[str, tuple[int, int, int, int]] = {}
        for i in range(file_n):
            n_off, n_len, fsz, ext_off, ext_sz, _fsha, codec, _flags, _pad, _res = _NUP_FILE.unpack_from(
                toc, file_end - file_n * _NUP_FILE.size + i * _NUP_FILE.size
            )
            name = bytes(strings[n_off : n_off + n_len]).decode("utf-8")
            self.files[name] = (fsz, ext_off, ext_sz, codec)

    def read(self, name: str) -> bytes | None:
        meta = self.files.get(name)
        if meta is None:
            return None
        fsz, ext_off, ext_sz, codec = meta
        self._fp.seek(ext_off)
        raw = self._fp.read(ext_sz)
        if codec == 1:
            raw = zstd.decompress(raw)
        if len(raw) != fsz:
            raise ValueError(f"{name}: decompressed {len(raw)} != expected {fsz}")
        return raw

    def close(self) -> None:
        self._fp.close()


def spv_uses_task_payload(spv: bytes) -> bool:
    """Scan SPIR-V words for OpVariable with TaskPayloadWorkgroupEXT (5402) storage class."""
    if len(spv) < 20 or struct.unpack_from("<I", spv, 0)[0] != 0x07230203:
        return False
    pos = 20
    n = len(spv)
    while pos + 4 <= n:
        w0 = struct.unpack_from("<I", spv, pos)[0]
        wc = w0 >> 16
        op = w0 & 0xFFFF
        if wc == 0 or pos + wc * 4 > n:
            break
        # OpVariable (59): [w0, type_id, res_id, storage_class, ...]
        if op == 59 and wc >= 4:
            sc = struct.unpack_from("<I", spv, pos + 12)[0]
            if sc == 5402:
                return True
        pos += wc * 4
    return False


def parse_cs_table(s: str | None) -> tuple[int, int, int, int, int]:
    """Convert .res.json cs_table 'u,s,t,i,push' -> (push, u, s, t, i)."""
    if not s:
        return (0, 0, 0, 0, 0)
    parts = [int(x.strip()) for x in s.split(",")]
    if len(parts) != 5:
        return (0, 0, 0, 0, 0)
    return (parts[4], parts[0], parts[1], parts[2], parts[3])


def attributes_read(agcsh: bytes) -> int:
    """Mask of the vertex attributes a compiled shader reads (section 7, PdirectShVertexInput)."""
    count = struct.unpack_from("<I", agcsh, AGCSH_HEADER - 8)[0]
    for i in range(count):
        kind, off, size, _ = struct.unpack_from("<4I", agcsh, AGCSH_HEADER + 16 * i)
        if kind == 7:
            return sum(1 << agcsh[off + 4 * k] for k in range(size // 4))
    return 0


def whole(path: Path) -> bool:
    """A finished .agcsh: one that a stopped run left half written is shorter than its header says."""
    try:
        with path.open("rb") as f:
            magic, major, _, size = struct.unpack("<IHHI", f.read(12))
        return magic == 0x48534741 and major == 1 and size == path.stat().st_size
    except (OSError, struct.error):
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("list_file", type=Path)
    ap.add_argument("spirv_source", type=Path)
    ap.add_argument("out_pdpack", type=Path)
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--work", type=Path, default=None, help="Keep intermediate .spv/.agcsh work dir")
    ap.add_argument("--resume", action="store_true", help="with --work: take the shaders an earlier run compiled there")
    ap.add_argument("--compiler", type=Path, default=PDIRECT_CC, help="pdirect-cc (default: the one tools/shaderc/build.py built here)")
    ap.add_argument("--progress", action="store_true", help='lines "progress DONE ALL" while it compiles')
    ap.add_argument("--unwritten-w", action="store_true", help="w of a vertex output the shader never writes reads 1, not 0 as in a linked Vulkan pipeline")
    ap.add_argument("--cull", action="store_true", help="also compile each vertex shader so that it drops triangles nobody sees")
    ap.add_argument("--no-isa-check", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if args.resume and not args.work:
        ap.error("--resume needs --work")
    if not args.compiler.exists():
        print(f"prep_shaders: missing compiler {args.compiler}", file=sys.stderr)
        return 1
    compiler_id = hashlib.sha256(args.compiler.read_bytes()).digest()

    # Load requested variants
    reqs: list[tuple[str, str, int, int, int, int, int]] = []
    seen = set()
    for line in args.list_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = line.split()
        key, stage = p[0].lower(), p[1].lower()
        cf = int(p[2], 0)
        ir = int(p[3], 0)
        af = int(p[4], 0)
        ht = int(p[5], 0) if len(p) > 5 else 0
        k = (key, stage, cf, ir, af, ht if stage == "mesh" else 0)
        if k in seen:
            continue
        seen.add(k)
        reqs.append((key, stage, cf, ir, af, ht, 0))
        if args.cull and stage == "vs":
            reqs.append((key, stage, cf, ir, af, ht, 1))

    if not reqs:
        print("prep_shaders: shader list is empty", file=sys.stderr)
        return 1

    nup = None
    if args.spirv_source.is_dir():
        def loader(name: str) -> bytes | None:
            p = args.spirv_source / name
            return p.read_bytes() if p.exists() else None
    else:
        nup = NupArchive(args.spirv_source)
        loader = nup.read

    tmp_ctx = None
    if args.work:
        work = args.work
        work.mkdir(parents=True, exist_ok=True)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="pdirect_prep_")
        work = Path(tmp_ctx.name)

    try:
        spv_dir = work / "spv"
        out_dir = work / "agcsh"
        spv_dir.mkdir(exist_ok=True)
        out_dir.mkdir(exist_ok=True)

        spv_cache: dict[str, str] = {}
        spv_sum: dict[str, bytes] = {}
        res_cache: dict[str, dict] = {}
        task_payload_cache: dict[str, bool] = {}

        jobs_lines: list[str] = []
        made: set[Path] = set()
        reused = 0
        meta_rows = []
        missing = 0

        for key, stage, cf, ir, af, ht, cull in reqs:
            if key not in res_cache:
                spv_b = loader(f"{key}.spv")
                res_b = loader(f"{key}.res.json")
                if spv_b is None or res_b is None:
                    print(f"prep_shaders: MISSING {key} ({stage}) in {args.spirv_source}", file=sys.stderr)
                    missing += 1
                    continue
                spv_p = spv_dir / f"{key}.spv"
                spv_p.write_bytes(spv_b)
                spv_cache[key] = spv_p.relative_to(work).as_posix()
                spv_sum[key] = hashlib.sha256(spv_b).digest()
                res_cache[key] = json.loads(res_b)
                task_payload_cache[key] = spv_uses_task_payload(spv_b)

            res = res_cache[key]
            mesh_has_task = 1 if (stage == "mesh" and ht) else 0

            # Build pdirect-cc job
            lines = [
                f"stage {stage}",
                "bind 0 0 const 21",
            ]
            for c in res.get("cbufs", []):
                slot = 22 if c["slot"] == 24 else c["slot"]
                lines.append(f"bind 0 {c['binding']} const {slot}")
            for s in res.get("sbufs", []):
                lines.append(f"bind 0 {s['binding']} res")
            for t in res.get("textures", []):
                lines.append(f"bind 0 {t['binding']} heap {t['cbuf_slot']} {t['handle'] * 4}")
            for im in res.get("images", []):
                lines.append(f"bind 0 {im['binding']} heap {im['cbuf_slot']} {im['handle'] * 4}")
            if stage == "fs":
                lines.append(f"color_format 0x{cf:x}")
            if stage == "vs" and ir:
                lines.append(f"instance_rate 0x{ir:x}")
            if args.unwritten_w and stage == "vs":
                lines.append("unwritten_w 1")
            if cull:
                lines.append("cull 1")
            if mesh_has_task:
                lines.append("task 1")
            if stage == "mesh" and res.get("mesh_compact"):
                lines.append("compact 1")
            # The name says what the file was made from. Paths are relative to the work folder, where the compiler runs: a home folder with
            # letters outside the system's code page does not open by its full path on Windows.
            made_from = hashlib.sha256(compiler_id + spv_sum[key] + "\n".join(lines).encode()).hexdigest()
            out_p = out_dir / f"{key[:12]}_{stage}_cf{cf:x}_ir{ir:x}_{made_from[:32]}.agcsh"
            if out_p in made:
                pass                                              # the same job for another alpha function
            elif args.resume and whole(out_p):
                reused += 1
            else:
                out_p.unlink(missing_ok=True)
                jobs_lines.append("\n".join([f"in {spv_cache[key]}", f"out {out_p.relative_to(work).as_posix()}", *lines, "end"]))
            made.add(out_p)

            storages = [
                (int(s["binding"]), int(s["cb_slot"]), 1 if (int(s.get("flags", 0)) & 1) else 0, int(s["cb_offset"]) * 4)
                for s in res.get("sbufs", [])
            ]
            cs_push, cs_u, cs_s, cs_t, cs_i = parse_cs_table(res.get("cs_table"))
            meta_rows.append((key, stage, cf, ir, af, cull, mesh_has_task, out_p, storages, (cs_push, cs_u, cs_s, cs_t, cs_i)))

        if missing:
            print(f"prep_shaders: {missing} requested shaders not found in {args.spirv_source}", file=sys.stderr)
            return 1

        if jobs_lines:
            job_file = work / "jobs.txt"
            job_file.write_text("\n".join(jobs_lines) + "\n", encoding="utf-8", newline="\n")
            cmd = [str(args.compiler.resolve()), "-j", str(args.jobs)]
            if args.verbose:
                cmd.append("-v")
            if args.progress:
                cmd.append("--progress")
            cmd.append(job_file.name)
            print(f"prep_shaders: compiling {len(jobs_lines)} shader variants with pdirect-cc -j {args.jobs}, {reused} are there already ...", flush=True)
            r = subprocess.run(cmd, text=True, cwd=work)
            if r.returncode != 0:
                print(f"prep_shaders: pdirect-cc failed with rc={r.returncode}", file=sys.stderr)
                return 1

        if not args.no_isa_check and ISA_CHECK.exists():
            print(f"prep_shaders: running {ISA_CHECK.name} on {out_dir} ...")
            ir_chk = subprocess.run([sys.executable, str(ISA_CHECK), "-j", str(args.jobs), str(out_dir)], text=True)
            if ir_chk.returncode != 0:
                print("prep_shaders: isa_check.py FAILED!", file=sys.stderr)
                return ir_chk.returncode

        # Pack .pdpack
        n = len(meta_rows)
        header_and_table = PDPACK_HDR.size + n * PDPACK_ENTRY.size
        # Align data start to 16 bytes
        cur_off = (header_and_table + 15) & ~15
        entries_bytes = bytearray()
        data_blob = bytearray(cur_off - header_and_table)

        for key, stage, cf, ir, af, cull, mesh_has_task, out_p, storages, cs_t in meta_rows:
            agcsh = out_p.read_bytes()
            # 16-byte align agcsh
            pad = (16 - (cur_off & 15)) & 15
            if pad:
                data_blob.extend(b"\x00" * pad)
                cur_off += pad
            agcsh_off = cur_off
            data_blob.extend(agcsh)
            cur_off += len(agcsh)

            # 4-byte align storage array
            pad = (4 - (cur_off & 3)) & 3
            if pad:
                data_blob.extend(b"\x00" * pad)
                cur_off += pad
            storage_off = cur_off if storages else 0
            for bnd, slot, wr, byte_off in storages:
                data_blob.extend(STORAGE_REC.pack(bnd, slot, wr, byte_off))
                cur_off += STORAGE_REC.size

            reads = attributes_read(agcsh) & 0xFFFF if stage == "vs" else 0
            entries_bytes.extend(
                PDPACK_ENTRY.pack(
                    bytes.fromhex(key),
                    STAGE_NUM[stage],
                    cf,
                    ir,
                    af,
                    agcsh_off,
                    len(agcsh),
                    storage_off,
                    len(storages),
                    reads & 0xFF if stage == "vs" else cs_t[0],
                    reads >> 8 if stage == "vs" else cs_t[1],
                    cs_t[2],
                    cs_t[3],
                    cs_t[4],
                    mesh_has_task,
                    cull,
                    int(stage == "vs"),
                )
            )

        args.out_pdpack.parent.mkdir(parents=True, exist_ok=True)
        with args.out_pdpack.open("wb") as f:
            f.write(PDPACK_HDR.pack(b"PAGCP01\x00", n, 0))
            f.write(entries_bytes)
            f.write(data_blob)
        print(f"prep_shaders: wrote {n} variants -> {args.out_pdpack} ({args.out_pdpack.stat().st_size / (1 << 20):.2f} MiB)")
        return 0
    finally:
        if nup is not None:
            nup.close()
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
