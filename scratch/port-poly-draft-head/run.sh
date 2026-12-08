#!/usr/bin/env bash
# scratch/port-poly-draft-head/run.sh - the SAGUARO_MTP_HEAD2 card check for the manager (the plan's per-host-class
# rule, Ken 12-07): run it on EVERY class the change touches, and it prints per class the exactness (the ported
# pick against ggml's Q6_K decode on the card, plus the answer-identity rate of the A/B) and the speed on versus
# off, so POS/NEU/NEG can be graded into plans/q1/PORT-RESULTS.md.
#
#   CFG=/path/to/saguaro-qwen4-35b-a3b.json ENGINE_DIR=scratch/port-poly-draft-head/build-cuda \
#       bash scratch/port-poly-draft-head/run.sh
#
# env: CFG        required - the live Qwen4-35B-A3B run config (read only; the check runs test copies of it)
#      ENGINE_DIR required - a build folder with qfn/saguaro-qfn and qfn/mtp_head2_test (the build command for
#                            this class is printed when it is missing; nothing is built here)
#      PORT       the port for the test copies (default 8391)
#      PAIRS      interleaved on/off pairs (default 3)
#      MAX_TOKENS each prompt's answer cap (default 400 - the stories stop naturally; tok/s is a rate either way)
#      OUT        the run's folder (default scratch/port-poly-draft-head/ab)
#      PYTHON     the house python (default /opt/llm/saguaro/.venv/bin/python, then $PYTHON, then python3)
#
# Classes (the plan names four; this change touches three of them):
#   T4 sm_75        APPLIES - CUDA build, the switch packs and runs (the port was compiled for sm_75 here)
#   P40 sm_61       APPLIES - CUDA build on a CUDA 12.x toolkit (sm_61 is gone from CUDA 13; tools/build.py
#                             refuses it there, as the setup's --nvcc switch does)
#   RX 9070 XT gfx1201  APPLIES - HIP build; the kernels carry the wave32 shuffles (hip_compat's STRATA_SHFL_W,
#                             width 32 explicit), the same source compiles under ROCm's clang
#   Mac Metal       NOT APPLICABLE - the switch, the kernels and the bind block are behind !SAGUARO_GPU_METAL
#                             (the Metal engine keeps its own drafter); the script says so and stops
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"     # the worktree; never cd, everything below is relative
cd "$ROOT"

CFG="${CFG:?CFG=/path/to/saguaro-qwen4-35b-a3b.json is required (the live Qwen4 config; it is only read)}"
ENGINE_DIR="${ENGINE_DIR:?ENGINE_DIR=/path/to/build-folder is required (a build folder with qfn/saguaro-qfn and qfn/mtp_head2_test)}"
PORT="${PORT:-8391}"
PAIRS="${PAIRS:-3}"
MAX_TOKENS="${MAX_TOKENS:-400}"
OUT="${OUT:-scratch/port-poly-draft-head/ab}"
PYTHON="${PYTHON:-$(command -v /opt/llm/saguaro/.venv/bin/python || command -v python3)}"

# ---- 1. which card is this, and does the class apply? ----------------------------------------------------------
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null | head -1 || true)"
    echo "class: NVIDIA - ${GPU_INFO:-'(nvidia-smi gave no name)'}"
    CAP="$(echo "$GPU_INFO" | awk -F', *' '{print $2}')"
    case "$CAP" in
        6.1) echo "     P40 sm_61: the 2-bit head applies (CUDA build on a CUDA 12.x toolkit - sm_61 is gone from CUDA 13)" ;;
        7.5) echo "     T4 sm_75: the 2-bit head applies (the default CUDA build)" ;;
        *)   echo "     compute capability $CAP: not one of the plan's classes (T4 7.5, P40 6.1) - the check still runs; grade it as an extra data point" ;;
    esac
elif command -v rocminfo >/dev/null 2>&1; then
    GPU_INFO="$(rocminfo 2>/dev/null | awk '/Name:.*gfx/{print $2; exit}' || true)"
    echo "class: AMD - ${GPU_INFO:-'(rocminfo gave no gfx name)'}"
    case "$GPU_INFO" in
        gfx1201) echo "     RX 9070 XT gfx1201: the 2-bit head applies (HIP build; the kernels are backend-portable)" ;;
        *)       echo "     $GPU_INFO: not the plan's gfx1201 - the check still runs; grade it as an extra data point" ;;
    esac
elif [[ "$(uname -s)" == "Darwin" ]]; then
    echo "class: Mac Metal - NOT APPLICABLE: SAGUARO_MTP_HEAD2 and the mtp_head2_* kernels are behind"
    echo "     !SAGUARO_GPU_METAL (the Metal engine keeps its own drafter); the switch is inert on Metal."
    echo "     Nothing to grade on this class; the T4 / P40 / gfx1201 runs carry the port."
    exit 0
else
    echo "class: unknown (no nvidia-smi, no rocminfo, not Darwin) - the check still runs if CFG/ENGINE_DIR are set" >&2
fi

# ---- 2. the build for this class (printed, never run here) ------------------------------------------------------
if [[ ! -x "$ENGINE_DIR/qfn/saguaro-qfn" || ! -x "$ENGINE_DIR/qfn/mtp_head2_test" ]]; then
    echo "no test build at $ENGINE_DIR (want qfn/saguaro-qfn and qfn/mtp_head2_test).  Build this class with:" >&2
    echo "  T4:          nice -n 19 $PYTHON tools/build.py scratch/port-poly-draft-head/build-cuda --backend cuda --arch 75" >&2
    echo "  P40 (sm_61): nice -n 19 $PYTHON tools/build.py scratch/port-poly-draft-head/build-p40 --arch 61   # a CUDA 12.x toolkit (--nvcc ...)" >&2
    echo "  gfx1201:     nice -n 19 $PYTHON tools/build.py scratch/port-poly-draft-head/build-amd --backend hip" >&2
    exit 2
fi

# ---- 3. exactness, kernel level: the ported pick against ggml's Q6_K decode on THIS card -------------------------
# upstream's test_head2_pick shape: random Q6_K rows, the host reference in double; exit 77 = no device (skip),
# 0 = the pick matches the reference everywhere the test checks, 1 = a miss.  This is the bit-identical half of
# the exactness answer; the A/B below adds the answer-identity rate of the switch on a live model.
echo
echo "== mtp_head2_test (the ported pick vs the host Q6_K reference, on this card) =="
if "$ENGINE_DIR/qfn/mtp_head2_test"; then
    echo "   exactness: PASS - the ported 2-bit pick agrees with ggml's Q6_K decode on this card"
else
    rc=$?
    if [[ $rc -eq 77 ]]; then
        echo "   exactness: SKIPPED (exit 77 - no CUDA/HIP device visible to the test)"
    else
        echo "   exactness: FAIL (exit $rc) - do not grade speed from this run; investigate first" >&2
        exit 1
    fi
fi

# ---- 4. speed and answers, on versus off, interleaved on the live model ------------------------------------------
# ab_head2.py: five greedy prompts (RU / JA / ZH / EN / code - the switch's own languages), SAGUARO_MTP_HEAD2 set
# explicitly per arm ("1" on, "0" off, never unset), the pair order rotated, the engine's own per-request stderr
# summary line read for decode tok/s and drafts accepted/offered (the engine log IS the engine's stderr - the
# stdout protocol lines never land there, serve/qfn_engine.py - and the tool waits for the last request's line),
# and the bind line checked so an on-arm that was REFUSED fails the run instead of measuring off against off.
# Near-tie answer flips are expected and printed, not failures.
echo
echo "== ab_head2.py (speed on vs off + answer identity, $PAIRS interleaved pairs) =="
SAGUARO_TEST_EXE="$ENGINE_DIR/qfn/saguaro-qfn" \
    "$PYTHON" scratch/port-poly-draft-head/ab_head2.py "$CFG" \
    --port "$PORT" --pairs "$PAIRS" --max-tokens "$MAX_TOKENS" --out "$OUT"

echo
echo "== done: grade POS/NEU/NEG for this class from the lines above =="
echo "   exactness: mtp_head2_test (kernel) + the 'answers same in k/N pairs' rate (near-tie flips are expected -"
echo "   the switch changes the guesses; upstream documents them; a flip is not a failure)"
echo "   speed: the per-language tok/s off vs on and its delta (upstream's RTX 4060: RU +22 %, JA +7 %, ZH +4 %,"
echo "   EN within the spread; English text, nearly all below the first 65536 ids, gets little for the 152 MiB)"