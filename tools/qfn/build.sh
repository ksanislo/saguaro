#!/bin/bash
# tools/qfn/build.sh <build dir> - the QFN engine (engines/qfn, Strata's tree with its own CMake project) with the
# options of the measured T4 build (sm_75, AVX floor).
# Output: <dir>/saguaro-qfn (the strata target's OUTPUT_NAME; no renaming), libstrata_kq.so + libstrata_kq_tab.so
# (one set, ABI 2, loaded from the binary's folder). The version string stays Strata's 0.1.49.2 (saved QFN
# conversations are keyed on it).
# VISION=1 also builds <dir>-vision/bin/vision-qfn (the strata-vision target's OUTPUT_NAME) from engines/qfn/tools/vision,
# NATIVE (-DSAGUARO_PORTABLE=OFF: its default ON forces AVX2/FMA/F16C/BMI2, which this Ivy Bridge host lacks - review 11-18).
set -eu
R=$(cd "$(dirname "$0")/../.." && pwd); S=$R/engines/qfn; B=${1:?build dir}
GGML=${QFN_GGML_DIR:-$R/third_party/llama.cpp}   # (llama.cpp 3cf03257f, the pin of both trees; the setup fetches it there)
[ -f $GGML/ggml/CMakeLists.txt ] || { echo "no llama.cpp checkout at $GGML: set QFN_GGML_DIR"; exit 1; }
[ -e $B ] && { echo "$B exists - never rebuild into a dir something may load from; pick a new one"; exit 1; }
cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_ISA_FLOOR=avx -DSAGUARO_BUILD_DSV41=ON \
  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_BUILD_CONVERSATION_TESTS=ON -DSAGUARO_GGML_DIR=$GGML \
  -DSAGUARO_MMQ_TAB=ON -DSAGUARO_MMQ_TAB_TYPES= "-DSAGUARO_MMQ_TAB_KQ_TYPES=q4_k;q5_k;q5_1;q8_0" > $B.cmake.log 2>&1
nice -n 5 ninja -C $B ${QFN_TARGETS:-strata strata_kq strata_kq_tab} > $B.build.log 2>&1 || { tail -30 $B.build.log; exit 1; }
[ -e $B/saguaro-qfn ] || { echo "ninja left no $B/saguaro-qfn"; exit 1; }
if [ "${VISION:-0}" = 1 ]; then
  cmake -G Ninja -S $S/tools/vision -B $B-vision -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=$GGML -DSAGUARO_VISION_CUDA=ON -DSAGUARO_PORTABLE=OFF \
    -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc > $B-vision.cmake.log 2>&1
  ninja -C $B-vision > $B-vision.build.log 2>&1 || { tail -30 $B-vision.build.log; exit 1; }
  [ -e $B-vision/bin/vision-qfn ] || { echo "ninja left no $B-vision/bin/vision-qfn"; exit 1; }
fi
echo "QFN BUILD OK $(git -C $R rev-parse --short HEAD) -> $B"
