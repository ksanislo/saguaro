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
#   --geo qwen4                           build for Qwen4-35B-A3B's sizes (-DSAGUARO_GEO_QWEN4=ON): <dir>/saguaro-qfn-qwen4
#                                         A CUDA 12.x toolkit whose supported g++ is older than the PC's default g++
#                                         builds with g++-<cap> (the setup's table, saguaro.cuda_gcc_max), or names
#                                         the package to install when that g++ is missing.
# Output: <dir>/saguaro-qfn (the strata target's OUTPUT_NAME; no renaming), libstrata_kq.so + libstrata_kq_tab.so
# (one set, ABI 2, loaded from the binary's folder). The version string stays Strata's 0.1.49.2 (saved QFN
# conversations are keyed on it).
# VISION=1 also builds <dir>-vision/bin/vision-qfn (the strata-vision target's OUTPUT_NAME) from engines/qfn/tools/vision,
# NATIVE (-DSAGUARO_PORTABLE=OFF: its default ON forces AVX2/FMA/F16C/BMI2, which this Ivy Bridge host lacks - review 11-18).
set -eu
R=$(cd "$(dirname "$0")/../.." && pwd); S=$R/engines/qfn
B=; CUDA=/usr/local/cuda-13.1; ARCH=75; GEO=
while [ $# -gt 0 ]; do
  case "$1" in
    --cuda)  CUDA=${2:?--cuda takes the toolkit folder or its nvcc}; shift 2 ;;
    --cuda=*) CUDA=${1#--cuda=}; shift ;;
    --arch)  ARCH=${2:?--arch takes the CUDA architectures, e.g. 61 or 75}; shift 2 ;;
    --arch=*) ARCH=${1#--arch=}; shift ;;
    --geo)   GEO=${2:?--geo takes qwen4}; shift 2 ;;
    --geo=*) GEO=${1#--geo=}; shift ;;
    -h|--help) echo "usage: tools/qfn/build.sh <build dir> [--cuda <toolkit folder or nvcc>] [--arch <list>] [--geo qwen4]   (VISION=1 also builds the picture reader)"; exit 0 ;;
    *) if [ -n "$B" ]; then echo "usage: tools/qfn/build.sh <build dir> [--cuda ...] [--arch ...] (build dir given twice: $B and $1)"; exit 1; fi; B=$1; shift ;;
  esac
done
B=${B:?build dir}
case "$GEO" in
  '') EXE=saguaro-qfn; GEOFLAG= ;;
  qwen4) EXE=saguaro-qfn-qwen4; GEOFLAG=-DSAGUARO_GEO_QWEN4=ON ;;   # (+ q6_k in strata_kq_tab: Qwen4's Q6_K downs, layers 16-39)
  *) echo "--geo: '$GEO' is not a compiled geometry (qwen4)"; exit 1 ;;
esac
ARCH=${ARCH// /}   # (the setup's --cuda-arch accepts "61, 70"; a space here would split the unquoted $ARCHS in the cmake lines below into a malformed -D and a stray argument)
GGML=${QFN_GGML_DIR:-$R/third_party/llama.cpp}   # (llama.cpp 3cf03257f, the pin of both trees; the setup fetches it there)
case "$CUDA" in
  */nvcc*) NVCC=$CUDA ;;                          # (--cuda given the binary itself)
  *) NVCC=$CUDA/bin/nvcc ;;
esac
[ -x "$NVCC" ] || { echo "no nvcc at $NVCC (--cuda takes a CUDA toolkit folder or its nvcc; the default is /usr/local/cuda-13.1)"; exit 1; }
read -r NV NVM <<<"$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9]*\).*/\1 \2/p' | head -1)"
NV=${NV:-} NVM=${NVM:-}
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
# (host compiler, as the setup does: which g++ a CUDA 12.x toolkit takes is NVIDIA's matrix - saguaro.cuda_gcc_max,
#  the setup's table, queried below and not retyped here.  The PC's default g++ newer than the toolkit takes: build
#  with g++-<cap> like saguaro.host_order (the P40's CUDA 12.0 on Ubuntu 24.04's g++ 13), or say which package to
#  install rather than let nvcc fail mid-compile with 'unsupported GNU version'.  No python: the default g++, as before.)
PY=
for c in "$R/.venv/bin/python" python3 python; do
  if [ -x "$c" ] 2>/dev/null || command -v "$c" >/dev/null 2>&1; then PY=$c; break; fi
done
HC=
if [ -n "$PY" ]; then
  CAP=$("$PY" -c "import sys; sys.path.insert(0, '$R'); from saguaro import cuda_gcc_max; print(cuda_gcc_max(($NV, ${NVM:-0})) or '')" 2>/dev/null) || CAP=
  GXX=$(g++ -dumpversion 2>/dev/null | cut -d. -f1)
  if [ -n "$CAP" ] && [ -n "$GXX" ] && [ "$GXX" -gt "$CAP" ] 2>/dev/null; then
    WANT=g++-$CAP
    if command -v "$WANT" >/dev/null 2>&1 || [ -x "/usr/bin/$WANT" ] || [ -x "/usr/local/bin/$WANT" ]; then
      HC=$WANT
      echo "CUDA ${NV}.${NVM:-0} compiles with g++ $CAP or older; this PC's default g++ is $GXX: building with $HC (the setup's host_order picks the same)"
    else
      echo "CUDA ${NV} compiles with g++ $CAP or older and this PC's default g++ is $GXX: install $WANT"
      echo "(Ubuntu/Debian: sudo apt-get install -y $WANT) and run again - nvcc would fail mid-compile otherwise"
      exit 1
    fi
  fi
fi
[ -f $GGML/ggml/CMakeLists.txt ] || { echo "no llama.cpp checkout at $GGML: set QFN_GGML_DIR"; exit 1; }
[ -e $B ] && { echo "$B exists - never rebuild into a dir something may load from; pick a new one"; exit 1; }
cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$NVCC \
  -DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx -DSAGUARO_BUILD_DSV41=ON \
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=$GGML \
  -DSAGUARO_MMQ_TAB=ON -DSAGUARO_MMQ_TAB_TYPES= "-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;${GEOFLAG:+q6_k;}q8_0" \
  ${HC:+-DCMAKE_CUDA_HOST_COMPILER=$HC} $GEOFLAG > $B.cmake.log 2>&1
nice -n 5 ninja -C $B ${QFN_TARGETS:-strata strata_kq strata_kq_tab} > $B.build.log 2>&1 || { tail -30 $B.build.log; exit 1; }
[ -e $B/$EXE ] || { echo "ninja left no $B/$EXE"; exit 1; }
if [ "${VISION:-0}" = 1 ]; then
  cmake -G Ninja -S $S/tools/vision -B $B-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=$GGML -DSAGUARO_VISION_CUDA=ON -DSAGUARO_PORTABLE=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=$ARCHS -DCMAKE_CUDA_COMPILER=$NVCC ${HC:+-DCMAKE_CUDA_HOST_COMPILER=$HC} > $B-vision.cmake.log 2>&1
  ninja -C $B-vision > $B-vision.build.log 2>&1 || { tail -30 $B-vision.build.log; exit 1; }
  [ -e $B-vision/bin/vision-qfn ] || { echo "ninja left no $B-vision/bin/vision-qfn"; exit 1; }
fi
echo "QFN BUILD OK $(git -C $R rev-parse --short HEAD) -> $B"
