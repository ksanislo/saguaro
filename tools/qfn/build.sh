#!/bin/bash
# tools/qfn/build.sh <build dir> [options] - OUR internal build script for the QFN engine (engines/qfn, Strata's
# tree with its own CMake project), the options of the measured T4 build (sm_75, AVX floor).
# USERS build with the setup: ./saguaro.sh --setup finds the CUDA toolkit from the card (all sm_6x ask for CUDA
# 12.x and a CUDA 13 toolkit is refused with the reason), passes the cards' sm_NN itself, names the older CPU's
# ISA floor, and builds the picture reader too - switches and docs in docs/SETUP.md ("by hand").
# Options (issue #1 item 1):
#   --cuda <toolkit folder or its nvcc>   the CUDA toolkit to build with (default /usr/local/cuda-13.1)
#   --arch <list>                         CMAKE_CUDA_ARCHITECTURES (default 75; e.g. 61 for a Tesla P40, 70 for a V100).
#                                         An arch below 75 needs a CUDA 12.x toolkit: CUDA 13 dropped Pascal (sm_6x)
#                                         and Volta (sm_70), and the script refuses that pair with the reason and where
#                                         to get 12.x, instead of letting nvcc fail mid-compile.
# Output: <dir>/saguaro-qfn (the strata target's OUTPUT_NAME; no renaming), libstrata_kq.so + libstrata_kq_tab.so
# (one set, ABI 2, loaded from the binary's folder). The version string stays Strata's 0.1.49.2 (saved QFN
# conversations are keyed on it).
# VISION=1 also builds <dir>-vision/bin/vision-qfn (the strata-vision target's OUTPUT_NAME) from engines/qfn/tools/vision,
# NATIVE (-DSAGUARO_PORTABLE=OFF: its default ON forces AVX2/FMA/F16C/BMI2, which this Ivy Bridge host lacks - review 11-18).
set -eu
R=$(cd "$(dirname "$0")/../.." && pwd); S=$R/engines/qfn
B=; CUDA=/usr/local/cuda-13.1; ARCH=75
while [ $# -gt 0 ]; do
  case "$1" in
    --cuda)  CUDA=${2:?--cuda takes the toolkit folder or its nvcc}; shift 2 ;;
    --cuda=*) CUDA=${1#--cuda=}; shift ;;
    --arch)  ARCH=${2:?--arch takes the CUDA architectures, e.g. 61 or 75}; shift 2 ;;
    --arch=*) ARCH=${1#--arch=}; shift ;;
    -h|--help) echo "usage: tools/qfn/build.sh <build dir> [--cuda <toolkit folder or nvcc>] [--arch <list>]   (VISION=1 also builds the picture reader)"; exit 0 ;;
    *) if [ -n "$B" ]; then echo "usage: tools/qfn/build.sh <build dir> [--cuda ...] [--arch ...] (build dir given twice: $B and $1)"; exit 1; fi; B=$1; shift ;;
  esac
done
B=${B:?build dir}
ARCH=${ARCH// /}   # (the setup's --cuda-arch accepts "61, 70"; a space here would split the unquoted $ARCHS in the cmake lines below into a malformed -D and a stray argument)
GGML=${QFN_GGML_DIR:-$R/third_party/llama.cpp}   # (llama.cpp 3cf03257f, the pin of both trees; the setup fetches it there)
case "$CUDA" in
  */nvcc*) NVCC=$CUDA ;;                          # (--cuda given the binary itself)
  *) NVCC=$CUDA/bin/nvcc ;;
esac
[ -x "$NVCC" ] || { echo "no nvcc at $NVCC (--cuda takes a CUDA toolkit folder or its nvcc; the default is /usr/local/cuda-13.1)"; exit 1; }
NV=$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -1)
ARCHS=${ARCH//,/;}
# (issue #1: the reporter's P40 box. CUDA 13 dropped Pascal and Volta - refuse sm_6x / sm_70 on CUDA 13 up front,
#  with the reason and where the 12.x toolkit lives, which is what its hand-made cmake line needed: 12.8 + 61)
for _a in ${ARCHS//;/ }; do
  base=${_a%%[A-Za-z]*}
  case "$base" in ''|*[!0-9]*) echo "--arch: '$_a' is not a CUDA architecture (61, 70, 75; bare numbers)"; exit 1 ;; esac
  if [ "${base:-0}" -lt 75 ] && [ "${NV:-0}" -ge 13 ] 2>/dev/null; then
    echo "CUDA ${NV} at $NVCC cannot build for sm_${_a}: CUDA 13 dropped Pascal (sm_6x) and Volta (sm_70)."
    echo "Build Pascal with a CUDA 12.x toolkit: --cuda /usr/local/cuda-12.8 - NVIDIA's cuda-toolkit-12-8 package"
    echo "(https://developer.nvidia.com/cuda-12-8-0-download-archive), or Ubuntu 24.04's nvidia-cuda-toolkit (12.0)."
    exit 1
  fi
done
[ -f $GGML/ggml/CMakeLists.txt ] || { echo "no llama.cpp checkout at $GGML: set QFN_GGML_DIR"; exit 1; }
[ -e $B ] && { echo "$B exists - never rebuild into a dir something may load from; pick a new one"; exit 1; }
cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$NVCC \
  -DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx -DSAGUARO_BUILD_DSV41=ON \
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=$GGML \
  -DSAGUARO_MMQ_TAB=ON -DSAGUARO_MMQ_TAB_TYPES= "-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q8_0" > $B.cmake.log 2>&1
nice -n 5 ninja -C $B ${QFN_TARGETS:-strata strata_kq strata_kq_tab} > $B.build.log 2>&1 || { tail -30 $B.build.log; exit 1; }
[ -e $B/saguaro-qfn ] || { echo "ninja left no $B/saguaro-qfn"; exit 1; }
if [ "${VISION:-0}" = 1 ]; then
  cmake -G Ninja -S $S/tools/vision -B $B-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=$GGML -DSAGUARO_VISION_CUDA=ON -DSAGUARO_PORTABLE=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DCMAKE_CUDA_COMPILER=$NVCC > $B-vision.cmake.log 2>&1
  ninja -C $B-vision > $B-vision.build.log 2>&1 || { tail -30 $B-vision.build.log; exit 1; }
  [ -e $B-vision/bin/vision-qfn ] || { echo "ninja left no $B-vision/bin/vision-qfn"; exit 1; }
fi
echo "QFN BUILD OK $(git -C $R rev-parse --short HEAD) -> $B"
