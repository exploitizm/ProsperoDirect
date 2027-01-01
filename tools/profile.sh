#!/bin/sh
# tools/profile.sh CAPTURE.cooked SHADERS.pdpack OUT.profdata: an optimisation profile from replaying a capture on the PC.
# Build the library with: -O3 -flto -fprofile-instr-use=OUT.profdata. Recording took 1.63 instead of 1.95 us a draw with it (PS5, one race).
# The profile comes from a game's capture: it stays outside this repository. It fits the sources it was made from; make it again after changes.
set -e
[ $# = 3 ] || { sed -n 2p "$0"; exit 2; }
B=${BUILD:-build/profile}
cmake -B "$B" -DCMAKE_C_COMPILER=clang -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-march=znver2 -fprofile-instr-generate" -DPDIRECT_SANITIZE=OFF "$(dirname "$0")/.." > /dev/null
cmake --build "$B" -j4 --target pdirect_replay > /dev/null
LLVM_PROFILE_FILE="$B/run.profraw" "$B/pdirect_replay" "$1" --shaders "$2" --rbplus --keep-l2 --likegame 1 --loops "${LOOPS:-60}"
llvm-profdata merge -o "$3" "$B/run.profraw"
