#!/bin/sh
# tools/ref/build.sh MESA_CHECKOUT MESA_BUILD: see mesa_ref.c. MESA_BUILD is a meson build of tag 26.3.3 with RADV.
set -e
M=$1 B=$2 R=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$R/build/ref"
for f in "$R/tools/ref/mesa_ref.c" "$M/src/amd/common/amdgpu_devices.c"; do
  cc -std=gnu11 -O1 -g -w -DHAVE_PTHREAD=1 -DHAVE_ENDIAN_H=1 -DHAVE_STRUCT_TIMESPEC=1 -DHAVE_TIMESPEC_GET=1 -DHAVE___BUILTIN_BSWAP32=1 \
    -DUTIL_ARCH_LITTLE_ENDIAN=1 -DUTIL_ARCH_BIG_ENDIAN=0 -DHAVE_LIBDRM=1 -D_GNU_SOURCE -I/usr/include/libdrm -I"$R/tools/ref" \
    -I"$M/include" -I"$M/src" -I"$B/src" -I"$M/src/amd" -I"$M/src/amd/common" -I"$B/src/amd/common" -I"$M/src/compiler" -I"$B/src/compiler" \
    -c "$f" -o "$R/build/ref/$(basename "$f" .c).o"
done
c++ -o "$R/build/ref/mesa_ref" "$R/build/ref/mesa_ref.o" "$R/build/ref/amdgpu_devices.o" -Wl,--start-group "$B/src/amd/common/libamd_common.a" "$B/src/amd/addrlib/libaddrlib.a" \
  $(find "$B/src/util" "$B/src/c11" "$B/src/compiler" -name '*.a') -Wl,--end-group $REF_LIBS -lm -lpthread -lz -lzstd -ldl
"$R/build/ref/mesa_ref" "$R/include/pdirect/formats.h" "$R/src/core/formats.inc" "$R/src/core/swizzle.inc" "$R/tests/golden/surfaces.txt" "$R/tests/golden/descriptors.txt" \
  "$R/tests/golden/texels.txt" "$R/src/platform/bc_blocks.inc"
