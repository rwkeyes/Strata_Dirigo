#!/usr/bin/env bash
# dirigo-build.sh - build the Dirigo carry (upstream v0.2.29 + our changes) for one backend.
#
#   dirigo-build.sh --backend hip  [--archs gfx1100;gfx1101;...] [--src DIR] [--build DIR]
#   dirigo-build.sh --backend cuda [--archs 86;89;120]            [--isa-floor avx]
#   dirigo-build.sh --backend sycl [--aot bmg-g31]                [--ggml DIR]
#
# One source tree, one script, the architecture named on the command line and recorded in the output.
# Every flag set below was taken from a build that already worked on that backend - do not "tidy" it.
#
# Defaults: target strata-inkling, source $HOME/strata-0.2.29, build <src>/build-dirigo-<backend>.
set -uo pipefail

BACKEND=""; ARCHS=""; SRC="${DIRIGO_SRC:-$HOME/strata-0.2.29}"; BUILD=""
TARGET="${DIRIGO_TARGET:-strata-inkling}"; JOBS="${JOBS:-6}"
ISA_FLOOR="${STRATA_ISA_FLOOR:-avx}"; AOT="${STRATA_SYCL_AOT:-bmg-g31}"; GGML="${STRATA_GGML_DIR:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --backend) BACKEND="$2"; shift 2 ;;
    --archs)   ARCHS="$2";   shift 2 ;;
    --src)     SRC="$2";     shift 2 ;;
    --build)   BUILD="$2";   shift 2 ;;
    --target)  TARGET="$2";  shift 2 ;;
    --jobs)    JOBS="$2";    shift 2 ;;
    --isa-floor) ISA_FLOOR="$2"; shift 2 ;;
    --aot)     AOT="$2";     shift 2 ;;
    --ggml)    GGML="$2";    shift 2 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "dirigo-build: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -n "$BACKEND" ] || { echo "dirigo-build: --backend hip|cuda|sycl is required" >&2; exit 2; }
[ -d "$SRC" ] || { echo "dirigo-build: no source tree at $SRC" >&2; exit 2; }
BUILD="${BUILD:-$SRC/build-dirigo-$BACKEND}"
VER=$(git -C "$SRC" describe --tags --always 2>/dev/null || echo unknown)

echo "=== $BACKEND build: tree $SRC @ $VER -> $BUILD, target $TARGET, jobs $JOBS"

configure() {   # $1 = -S dir, rest = extra cmake args
  local sdir="$1"; shift
  cmake -G Ninja -S "$sdir" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release "$@"
}
build() { cmake --build "$BUILD" --target "$TARGET" -j "$JOBS"; }
configure_and_build() { local sdir="$1"; shift; configure "$sdir" "$@" || return 1; build; }

case "$BACKEND" in
  hip)
    # ROCm comes from the pip SDK the engine ships against, not /opt/rocm (this box has no system ROCm).
    HP="$HOME/strata-venv/lib/python3.11/site-packages/_rocm_sdk_devel"
    LIBW="$HOME/strata-venv/lib/python3.11/site-packages/_rocm_sdk_libraries_gfx110X_dgpu"
    [ -d "$HP" ] || { echo "dirigo-build: no ROCm SDK at $HP" >&2; exit 2; }
    export HIP_PLATFORM=amd HIP_COMPILER=clang HIP_RUNTIME=rocclr ROCM_PATH="$HP" HIP_PATH="$HP"
    ARCHS="${ARCHS:-gfx1100;gfx1101;gfx1102;gfx1103;gfx1150}"
    echo "=== archs: $ARCHS (one fat binary carries all of them)"
    configure_and_build "$SRC/engine" \
      -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_PORTABLE=ON \
      -DCMAKE_HIP_ARCHITECTURES="$ARCHS" \
      -DCMAKE_HIP_COMPILER="$HP/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$HP" \
      -DCMAKE_PREFIX_PATH="$HP;$LIBW" \
      -DCMAKE_HIP_FLAGS="--rocm-path=$HP --rocm-device-lib-path=$HP/lib/llvm/amdgcn/bitcode" \
      -DCMAKE_SKIP_RPATH=ON \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,'\$ORIGIN' -Wl,--enable-new-dtags -Wl,--build-id=sha1"
    ;;

  cuda)
    NVCC="${CMAKE_CUDA_COMPILER:-/usr/local/cuda/bin/nvcc}"
    [ -x "$NVCC" ] || { echo "dirigo-build: no nvcc at $NVCC" >&2; exit 2; }
    ARCHS="${ARCHS:-86;89;120}"
    echo "=== archs: $ARCHS (sm_86 = RTX 3060, sm_89 = RTX 4070, sm_120 = RTX 5060 Ti)"
    echo "=== ISA floor: $ISA_FLOOR (an AVX1 host cannot run AVX2 code)"
    configure_and_build "$SRC/engine" \
      -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="$ARCHS" -DCMAKE_CUDA_COMPILER="$NVCC" \
      -DSTRATA_ISA_FLOOR="$ISA_FLOOR"
    ;;

  sycl)
    export ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
    export MKLROOT="${MKLROOT:-$ONEAPI_ROOT/mkl/latest}"
    export PATH="$ONEAPI_ROOT/compiler/latest/bin:$PATH"
    for d in "$ONEAPI_ROOT/compiler/latest/lib" "$MKLROOT/lib" "$ONEAPI_ROOT/tbb/latest/lib" "$ONEAPI_ROOT/umf/latest/lib"; do
      [ -d "$d" ] && LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    done
    export LD_LIBRARY_PATH
    command -v icpx >/dev/null || { echo "dirigo-build: no icpx on PATH" >&2; exit 2; }
    # v0.2.17+ keeps the SYCL project in engine/sycl and vendors ggml; older trees have ./sycl + ggml-src.
    # Configure the TOP-LEVEL engine project when it knows STRATA_ENABLE_SYCL: it is what defines
    # STRATA_VERIFY_MAX_T (window_limits.hpp) and other shared compile definitions. Configuring
    # engine/sycl on its own silently omits them and the build dies on `kWindowMaxT` being undeclared.
    SYCL_OPT=""
    if grep -q "STRATA_ENABLE_SYCL" "$SRC/engine/CMakeLists.txt" 2>/dev/null; then
      SDIR="$SRC/engine"; SYCL_OPT="-DSTRATA_ENABLE_SYCL=ON"
    else
      SDIR="$SRC/engine/sycl"; [ -d "$SDIR" ] || SDIR="$SRC/sycl"
    fi
    [ -d "$SDIR" ] || { echo "dirigo-build: no SYCL project under $SRC" >&2; exit 2; }
    if [ -d "$SRC/engine/third_party/strata-ggml" ] || [ -d "$SRC/third_party/strata-ggml" ]; then
      GGML=""                                   # vendored: nothing to point at
    else
      GGML="${GGML:-$SRC/ggml-src}"
      [ -d "$GGML" ] || { echo "dirigo-build: no llama.cpp source at $GGML (pass --ggml)" >&2; exit 2; }
    fi
    echo "=== AOT target: $AOT (one image per arch; a SPIR-V fallback is the only way to cover more)"
    # Configure FIRST: the target list only exists once build.ninja does, so checking it before this
    # call always said "not a target" and silently built something else on a tree that had it.
    configure "$SDIR" \
      -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
      -DSTRATA_SYCL_AOT="$AOT" $SYCL_OPT \
      ${GGML:+-DSTRATA_GGML_DIR="$GGML"} \
      -DCMAKE_CXX_FLAGS="-I$MKLROOT/include" || rc=1
    if [ "${rc:-0}" = 0 ] && ! cmake --build "$BUILD" --target help 2>/dev/null | grep -qE "(^|/)$TARGET$"; then
      echo "dirigo-build: NOTE $TARGET is not a SYCL target (inkling2 ships hip/cuda/metal only); building 'strata'"
      TARGET=strata
    fi
    [ "${rc:-0}" = 0 ] && { build; }
    ;;

  *) echo "dirigo-build: unknown backend $BACKEND" >&2; exit 2 ;;
esac
rc=$?

echo "=== result (rc=$rc)"
B="$BUILD/src/inkling2/$TARGET"; [ -x "$B" ] || B="$BUILD/$TARGET"
# The SYCL target lands under the subdirectory of a top-level build, so search before giving up.
[ -x "$B" ] || B=$(find "$BUILD" -maxdepth 3 -type f -name "$TARGET" -executable 2>/dev/null | head -1)
if [ -x "$B" ]; then
  echo "binary: $B ($(stat -c%s "$B") bytes)"
  echo "sha256: $(sha256sum "$B" | cut -d' ' -f1)"
  # The version and the embedded device images are the only proof the right thing was built.
  # A HIP binary needs the SDK libs on the path just to print its own version.
  RUN="env"
  [ "$BACKEND" = hip ] && RUN="env LD_LIBRARY_PATH=$HOME/strata-venv/lib/python3.11/site-packages/_rocm_sdk_devel/lib:${LD_LIBRARY_PATH:-}"
  # a SYCL binary needs oneAPI's libraries (libmkl_sycl_blas) to print its own version
  [ "$BACKEND" = sycl ] && RUN="env LD_LIBRARY_PATH=$ONEAPI_ROOT/compiler/latest/lib:$MKLROOT/lib:$ONEAPI_ROOT/tbb/latest/lib:$ONEAPI_ROOT/umf/latest/lib:${LD_LIBRARY_PATH:-}"
  $RUN "$B" --version 2>&1 | head -1 || echo "--version did not run"
  # Real device images, not loose strings: HIP offload bundles are named per arch in the ELF.
  printf "device images: "; case "$BACKEND" in
    hip)  strings "$B" | grep -oE "hipv4-amdgcn-amd-amdhsa--gfx[0-9]+" | sed "s/.*--//" | sort -u | tr '\n' ' ' ;;
    cuda) command -v cuobjdump >/dev/null && cuobjdump --list-elf "$B" 2>/dev/null | grep -oE "sm_[0-9]+" | sort -u | tr '\n' ' ' || echo "(cuobjdump unavailable)" ;;
    sycl) strings "$B" | grep -oE "spir64_gen|spir64_x86_64|spir64" | sort -u | tr '\n' ' ' ;;
  esac; echo
  printf "RUNPATH: "; readelf -d "$B" 2>/dev/null | grep -E "RUNPATH|RPATH" | sed 's/.*Library runpath: //' || echo none
else
  echo "NO BINARY at $B" >&2
  rc=1
fi
exit "$rc"
