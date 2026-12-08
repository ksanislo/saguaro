#!/usr/bin/env bash
# scratch/port-poly-basinkv/run.sh - the manager's card-window script for port-poly-basinkv
# (PLAN-port-poly-basinkv.md): the BasinKV sparse KV offload subsystem ported from PolyStrata
# (top-10 item 3 of REPORT-up-poly-1207) into engines/qfn/src/basinkv/ - the pool (fixed FP16 hot
# slab + Quest/Sphere block index + INT8/WHT-INT4 pinned host tier + lookahead prefetch) with its
# host test (CPU) and its GPU test (synthetic, NO model: the pool's own build-and-run gate).
#
# This port lands the subsystem STANDALONE: the engine's QSA-layer wiring is the follow-up (the
# REPORT maps it), so there is no engine A/B here - the card's job for this step is the GPU test
# (basinkv_test, upstream's 10 tests incl. PR 557's QSA score-plane coverage) per class, and the
# KL/NIAH-vs-dense-KV gate the report's P3 list asks of the WIRING step is printed as pending.
#
# NEVER run this on a worktree box: build and run load a GPU (the run mode runs basinkv_test on a
# card).  This run tested dry mode and the host gate only.
#
#   run.sh host [BUILD]                 the CPU gate: configure engines/qfn fresh (no GPU backend) +
#                                       build + ctest basinkv_host_test - runs anywhere (BUILD default
#                                       $OUT/build-host; a dir already configured works too)
#   run.sh build                        configure + build basinkv_test into a NEW dir under
#                                       engines/qfn (BACKEND=cuda|hip, ARCH, JOBS) - the compile gate
#   run.sh run   BUILD                  run basinkv_test on the card (ctest in BUILD); prints the
#                                       EXACTNESS / SPEED lines to grade
#   run.sh dry  host|build|run [args]   print every command; run nothing
#
#   BACKEND   cuda (default) or hip
#   ARCH      cuda: CMAKE_CUDA_ARCHITECTURES (75 on a T4, 61 on a P40; empty: the tree's default 120)
#             hip:  CMAKE_HIP_ARCHITECTURES (default gfx1201)
#   JOBS      build jobs (default nproc)
#   OUT       output dir (default: <this script's dir>/out; builds and logs live under it)
#
# host classes (the plan's 12-07 rule - which the change touches):
#   T4 sm_75 (CUDA):        APPLIES - the QFN home class.  build BACKEND=cuda ARCH=75; run basinkv_test.
#                           The pool's intrinsics floor is sm_30 (warp shuffles/ballot, atomicAdd,
#                           __float2half): no dp4a (sm_61), no tensor cores (sm_70+/75), no cp.async
#                           (sm_80) - verified by grep over basinkv.cu - so sm_75 is inside it.
#   RX 9070 XT gfx1201 (HIP): APPLIES - the class BasinKV is production-relevant on upstream (bench
#                           4b1adf73f: Qwen4-35B-A3B + BasinKV, 505K context, 8/8 NIAH, VRAM flat
#                           13.7-14.3 GB, on THIS card).  build BACKEND=hip (ARCH default gfx1201):
#                           the HIP compile of basinkv.cu (the SAGUARO_USE_HIP shuffle/ballot guards,
#                           60e90045b's cudaHostGetDevicePointer fix - both in the ported tip) is the
#                           first gate; Tests 5/10's UVA arms then exercise the zero-copy host tier.
#   P40 sm_61 (CUDA):       APPLIES to a single-P40 QFN build (BACKEND=cuda ARCH=61).  No owed survey
#                           row; the pool adds no sm_70+ intrinsic (see the T4 row), so sm_61 is
#                           inside its floor.  Run it if the manager wants the row.
#   Mac Metal:              NOT APPLICABLE - the pool has no Metal path (upstream's Metal door is
#                           PR #500, a follow-up; basinkv.cpp's host-only stub throws on init, and no
#                           Metal target links the pool).  Nothing to grade here.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   EXACTNESS - basinkv_test's own assertions on this class: Test 4 (the hot slab and the attention
#               output bit-identical to the dense FP16 reference under short context), Test 6 (graph
#               replay == eager decode across the linear->sparse and block boundaries), Tests 3/10
#               (page-table bijection, sink slots, byte-identical untouched layers), Tests 1/2/5/7/8/9
#               (index sealing/scoring parity, gather under UVA and staged fallback, truncate,
#               export/import, the #444 cap override, the QSA reduce).  PASS = the subsystem behaves
#               per its assertions on the class; any FAIL is the port falsifying its claim (exit 2).
#   SPEED on vs off - N/A for this step, printed as such: the pool has no production caller yet (the
#               wiring is the follow-up), so an engine run with SAGUARO_BASINKV on vs off changes
#               nothing by construction (the switch is inert - classified REVIEW-inert in
#               tools/test_repeatable_switches.py).  The on-vs-off A/B and the report's P3 gates
#               (KL vs dense KV + NIAH at 128K/256K/505K on the 9070 XT, the HIP UVA check, the
#               VRAM-flat confirmation) belong to the wiring step and are printed PENDING.
#
# safety: writes only under OUT; reads only the worktree; never touches the production install, never
# kills a process that is not its own child; no model, no config, no conversation is read or written.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh host [BUILD]                 the CPU gate: fresh configure (no GPU backend) + build +
                                           ctest basinkv_host_test (BUILD default $OUT/build-host)
       run.sh build                        configure + build basinkv_test into a NEW dir
                                           (BACKEND=cuda|hip, ARCH, JOBS - read the header)
       run.sh run   BUILD                  run basinkv_test on the card in BUILD; the EXACTNESS/SPEED
                                           lines print for grading
       run.sh dry  host|build|run [args]   print every command; run nothing
   the knobs (BACKEND, ARCH, JOBS, OUT): read the header of this file.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in host|build|run|dry) shift ;; *) usage; exit 1 ;; esac

BACKEND=${BACKEND:-cuda}
ARCH=${ARCH:-}
JOBS=${JOBS:-$(nproc)}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$HERE/out}

abs() {
  local d
  if d=$(cd "$1" 2>/dev/null && pwd); then printf '%s' "$d"; else
    case "$1" in /*) printf '%s' "$1" ;; *) printf '%s' "$PWD/$1" ;; esac
  fi
}

BUILD= DRYMODE=
case "$MODE" in
  build)
    : ;;
  dry)
    DRYMODE=${1:-}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
        ;;
      host)
        [ $# -le 2 ] || { usage; exit 1; }
        if [ $# -eq 2 ]; then
          shift
          BUILD=${1:-}
          [[ -n $BUILD ]] || { usage; exit 1; }
        fi
        ;;
      run)
        [ $# -eq 2 ] || { usage; exit 1; }
        shift
        BUILD=${1:-}
        [[ -n $BUILD ]] || { usage; exit 1; }
        ;;
      *) usage; exit 1 ;;
    esac
    DRY=1
    MODE=$DRYMODE
    ;;
  host)
    [ $# -le 1 ] || { usage; exit 1; }
    if [ $# -eq 1 ]; then BUILD=${1:-}; [[ -n $BUILD ]] || { usage; exit 1; }; fi
    ;;
  run)
    [ $# -eq 1 ] || { usage; exit 1; }
    BUILD=${1:-}
    [[ -n $BUILD ]] || { usage; exit 1; }
    ;;
esac

[[ $JOBS =~ ^[0-9]+$ ]] && [ "$JOBS" -ge 1 ] || die "JOBS must be a positive integer (got '$JOBS')"
case "$BACKEND" in cuda|hip) ;; *) die "BACKEND must be cuda or hip (got '$BACKEND')" ;; esac
if [ "$MODE" = build ] && [ "$BACKEND" = hip ] && [ -z "$ARCH" ]; then ARCH=gfx1201; fi

OUT=$(abs "$OUT")
QFN=$HERE/../../engines/qfn
[ -f "$QFN/CMakeLists.txt" ] || die "no engines/qfn CMakeLists at $QFN - run this from the worktree's scratch/"
QFN=$(abs "$QFN")
if [ "$MODE" = host ]; then BUILD=${BUILD:-$OUT/build-host}; fi
case "$MODE" in
  run)  BUILD=$(abs "$BUILD") ;;
  host) [ -n "${BUILD:-}" ] && BUILD=$(abs "$BUILD") ;;
esac

# ---- host: the CPU gate (basinkv_host_test, runs anywhere) ---------------------------------------------------
host_gate() {
  local bdir=$OUT/build-host
  [ "$MODE" = host ] && [ -n "${BUILD:-}" ] && bdir=$BUILD
  say "host gate: basinkv_host_test in $bdir (CPU only)"
  local cargs=()
  cargs=(-S "$QFN" -B "$bdir" -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON)
  if [ "$DRY" = 1 ]; then
    printf 'cmake'; printf ' %q' "${cargs[@]}"; printf '\n'
    printf 'nice -n 19 cmake --build %q --target basinkv_host_test -j %d\n' "$bdir" "$JOBS"
    printf 'nice -n 19 ctest --test-dir %q -N -R ^basinkv_host_test$\n' "$bdir"
    printf 'nice -n 19 ctest --test-dir %q -R ^basinkv_host_test$ --output-on-failure\n' "$bdir"
    return 0
  fi
  mkdir -p "$OUT" || die "cannot create $OUT"
  nice -n 19 cmake "${cargs[@]}" || die "cmake configure failed"
  nice -n 19 cmake --build "$bdir" --target basinkv_host_test -j "$JOBS" || die "build failed"
  # ctest exits 0 when it finds no tests: an unbuilt suite would pass silently - list the test first
  local listed
  listed=$(nice -n 19 ctest --test-dir "$bdir" -N -R '^basinkv_host_test$' 2>/dev/null | grep -c 'Test  *#')
  [ "$listed" -ge 1 ] || die "the build dir has no basinkv_host_test test - configure with -DSAGUARO_BUILD_TESTS=ON"
  nice -n 19 ctest --test-dir "$bdir" -R '^basinkv_host_test$' --output-on-failure || die "basinkv_host_test FAILED"
  echo "HOST GATE: basinkv_host_test ALL PASSED (config, window partitioning, footprint, WHT signs)"
  echo "EXACTNESS (host): n/a on CPU - the host test is the config logic; the bit-identical assertions are"
  echo "                  basinkv_test's, and they need a card (run mode)"
}

# ---- build: the compile gate per class ------------------------------------------------------------------------
build_target() {
  local bdir=$OUT/build-$BACKEND
  say "build ($BACKEND, ARCH=${ARCH:-default}, jobs $JOBS) into $bdir"
  local cargs=()
  cargs=(-S "$QFN" -B "$bdir" -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON)
  if [ "$BACKEND" = cuda ]; then
    cargs+=(-DSAGUARO_ENABLE_CUDA=ON)
    [ -n "$ARCH" ] && cargs+=(-DCMAKE_CUDA_ARCHITECTURES="$ARCH")
  else
    cargs+=(-DSAGUARO_ENABLE_HIP=ON)
    [ -n "$ARCH" ] && cargs+=(-DCMAKE_HIP_ARCHITECTURES="$ARCH")
  fi
  if [ "$DRY" = 1 ]; then
    printf 'cmake'; printf ' %q' "${cargs[@]}"; printf '\n'
    printf 'nice -n 19 cmake --build %q --target basinkv_test -j %d\n' "$bdir" "$JOBS"
    return 0
  fi
  mkdir -p "$OUT" || die "cannot create $OUT"
  nice -n 19 cmake "${cargs[@]}" || die "cmake configure failed"
  nice -n 19 cmake --build "$bdir" --target basinkv_test -j "$JOBS" || die "build failed"
  echo "built: $bdir/basinkv_test (the compile gate for $BACKEND${ARCH:+, ARCH $ARCH}; run it: run.sh run $bdir)"
}

# ---- run: the card's exactness gate + the grading lines ------------------------------------------------------------------------------
run_test() {
  say "basinkv_test in $BUILD ($BACKEND)"
  if [ "$DRY" = 1 ]; then
    printf 'nice -n 19 ctest --test-dir %q -N -R ^basinkv_test$\n' "$BUILD"
    printf 'nice -n 19 ctest --test-dir %q -R ^basinkv_test$ --output-on-failure\n' "$BUILD"
    printf 'cat %q/basinkv_test.log 2>/dev/null || true\n' "$OUT"
    verdict_lines DRY
    return 0
  fi
  [ -d "$BUILD" ] || die "no build dir at $BUILD"
  # ctest exits 0 when it finds no tests: an unbuilt suite would pass silently - list the test first
  local listed
  listed=$(nice -n 19 ctest --test-dir "$BUILD" -N -R '^basinkv_test$' 2>/dev/null | grep -c 'Test  *#')
  [ "$listed" -ge 1 ] || die "the build dir has no basinkv_test test - configure with a GPU backend and -DSAGUARO_BUILD_TESTS=ON, then: cmake --build $BUILD --target basinkv_test"
  mkdir -p "$OUT" || die "cannot create $OUT"
  # ctest maps the test's 77 to a Skip status and still exits 0: read the status line, not just the rc
  local out rc=0
  out=$(nice -n 19 ctest --test-dir "$BUILD" -R '^basinkv_test$' --output-on-failure 2>&1) || rc=$?
  printf '%s\n' "$out" | tee "$OUT/basinkv_test.log"
  case "$out" in
    *Skip*) verdict_lines SKIP ;;
    *)
      if [ $rc -eq 0 ]; then
        verdict_lines PASS
      else
        warn "basinkv_test failed (ctest rc $rc) - see $OUT/basinkv_test.log"
        verdict_lines FAIL
        exit 2
      fi
      ;;
  esac
}

verdict_lines() {
  local st=${1:-DRY}
  say "verdict ($st) - grade into plans/q1/PORT-RESULTS.md per the plan's 12-07 rule"
  case "$st" in
    PASS)
      cat <<'V'
EXACTNESS: basinkv_test PASSED on this class - the subsystem's bit-identical assertions held:
  Test 4  the hot slab and the attention output bit-identical to the dense FP16 reference (short context)
  Test 6  CUDA-graph replay == eager decode across the linear->sparse and block boundaries
  Tests 3/10  the page-table bijection, the sink slots, the untouched layers byte-identical
  Tests 1/2/5/7/8/9  index sealing/scoring parity, UVA and staged gather, truncate, export/import,
          the #444 cap override, the QSA score-plane reduce (PR 557)
SPEED on vs off: N/A for this step - the pool has no production caller yet (the QSA-layer wiring is the
  follow-up the REPORT maps), so an engine run with SAGUARO_BASINKV on vs off changes nothing by
  construction (the switch is inert, classified REVIEW-inert).  The engine A/B and the report's P3 gates
  (KL vs dense KV + NIAH at 128K/256K/505K, the HIP UVA check, the VRAM-flat confirmation) are PENDING
  the wiring step.
Grade: this step's row is the EXACTNESS line (PASS = the subsystem compiles and behaves per its
  assertions on the class); SPEED/KL/NIAH stay PENDING until the wiring lands.
V
      ;;
    SKIP)
      cat <<'V'
EXACTNESS: basinkv_test SKIPPED (exit 77 - no GPU on this host, or the binary found no device).
SPEED on vs off: N/A (the pool has no production caller yet; the wiring is the follow-up).
Grade: nothing on this class until the test runs on a card.
V
      ;;
    FAIL)
      cat <<'V'
EXACTNESS: FAILED - the assertions above are the verdict; a failure is the port falsifying its claim.
SPEED on vs off: N/A (the pool has no production caller yet; the wiring is the follow-up).
Grade: NEG on this class - report the failing test(s) and the log path.
V
      ;;
    *)
      echo "(dry: the verdict print here for real - EXACTNESS from basinkv_test's assertions, SPEED"
      echo " N/A until the wiring lands, the report's P3 KL/NIAH gates PENDING)"
      ;;
  esac
}

case "$MODE" in
  host)  host_gate ;;
  build) build_target ;;
  run)   run_test ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi