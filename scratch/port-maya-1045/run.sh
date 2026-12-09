#!/usr/bin/env bash
# scratch/port-maya-1045/run.sh - the manager's card-window script for port-maya-1045
# (PLAN-port-maya-1045.md): upstream PR #1045's DeepSeek RAM-store size classes (ported as 23500accb ->
# this tree's src/ds4/ds4_store.hpp + ds4_model.cu init_store).  The port has NO switch of its own: it
# changes the store's internals, and the store sits behind --ssd-cache (default off; the setup writes
# "auto" on AMD under Linux).  So the A/B is two BUILDS - the old store (saguaro/dev without the port)
# against the new one (this branch) - both run with --ssd-cache on, over the same prompt.
#
# NEVER run this on a worktree box: ab loads a model on a card.  This run tested dry mode only.
#
#   run.sh ab   BIN_OLD BIN_ON CONFIG   exactness + speed: same prompt, --ssd-cache on, old vs new store
#   run.sh host BUILD                   the repo's own gate: ctest ds4_store_test in a build dir (CPU only)
#   run.sh build                        configure + build maya-ds4 AND ds4_store_test into a NEW dir
#   run.sh dry  ab|host BIN... CONFIG   print every command; run nothing
#
#   BIN_OLD / BIN_ON  the two saguaro-ds4 engine binaries (cmake target maya-ds4; build mode builds the
#                     new one - the old one comes from a saguaro/dev build of the manager's)
#   CONFIG    the production config JSON, READ-ONLY (the DeepSeek one: its args carry the pack, context
#             and the store settings).  This script drops what it replaces (--pack --ids --ssd-cache --n
#             --serve --parallel) and passes the rest through; its "env" is NOT applied (production env
#             may point at install paths): pass what a run needs via ENVS.
#   PROMPT_TOK / PROMPT_FILE  the --ids prompt: token ids (commas or whitespace) or a file of them
#             (PROMPT_FILE wins, passed as --ids @FILE - a long prompt passes no argv limit).  A prompt
#             whose experts the machine streams is the one that measures (a GGUF larger than RAM+VRAM).
#   MAXNEW    the --n decode tokens per run (default 64)
#   REPEATS   repetitions per arm, arms alternating (default 2; an arm's own reps must agree token for
#             token - a difference within an arm is the failure)
#   SSD_CACHE the --ssd-cache both arms get (default auto; "off" runs both arms store-less - they then
#             agree by construction, a sanity arm pair, not a measurement)
#   GPUS      the engine's --gpus (default 0)
#   PACK      the pack; default: the config's own --pack (resolved against INSTALL)
#   ENVS      extra KEY=VALUE pairs (space-separated) for every engine run
#   BACKEND/ARCH/JOBS  build mode: cuda (default) or hip; CMAKE_CUDA_ARCHITECTURES (75 on a T4, 61 on a
#             P40; empty: the tree's native detection); build jobs (default nproc)
#   PYTHON    python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT       output dir (default: <this script's dir>/out)
#   INSTALL   the install root the config's relative paths resolve against (default: the config's
#             absolute "cwd", else the caller's directory)
#
# host classes (PLAN's 12-07 rule - which the change touches):
#   T4 sm_75 (CUDA):        APPLIES - the survey's 4x T4 batch lists "DS4 store size classes if ssd-cache
#                           is on (#1045)".  build BACKEND=cuda ARCH=75; ab with SSD_CACHE=auto on one
#                           card (the setup does not write --ssd-cache on NVIDIA: the script forces it).
#   RX 9070 XT gfx1201 (HIP): APPLIES - the class that runs the store in production: the setup writes
#                           --ssd-cache auto into the DeepSeek GGUF configs on AMD under Linux
#                           (saguaro.py:8722; DIVERGENCE.md:231-235, measured 4.4 -> 11.1-13.2 tok/s).
#                           build BACKEND=hip; ab as above (SSD_CACHE=auto is what the config carries).
#   P40 sm_61 (CUDA):       APPLIES to a single-P40 DS4 build (DS4 runs on sm_61 since 1.2.8; the port
#                           adds no sm_70+ intrinsic and no CUDA-only name).  No owed row in the survey;
#                           run it if a P40 DS4 config exists and the manager wants the row.
#   Mac Metal:              NOT APPLICABLE - DeepSeek-V4.1-Flash has no Metal path (the store is DS4
#                           engine code; src/metal serves the other engines).  Nothing to grade here.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   ab:    EXACTNESS - the greedy tokens of the two arms' runs must be identical, rep for rep (the port
#          changes no arithmetic: the store is a cache; a difference is the claim falsified, exit 2).
#          SPEED on vs off (the old store vs the new one, --ssd-cache on both): the prompt and decode
#          tok/s per run, the experts read in at load (GB of the budget and how many - the +24% capacity
#          shows here at the same budget), the decode's RAM-store line (hits, misses, slots held).
#   host:  the repo's own ds4_store_test (the port's +31 size-class checks) - CPU only, runs anywhere.
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; every engine run carries
# SAGUARO_DS4_SLOT_KEEP=0 (the one-shot persists no conversation slot) and --profile-readonly (the
# expert profile is never written back); never touches the production install, never kills a process
# that is not its own child.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh ab   BIN_OLD BIN_ON CONFIG   the A/B: same prompt, --ssd-cache on, old vs new store -
                                           exactness (identical greedy tokens) + speed (tok/s, the store's
                                           load and decode lines), REPEATS reps per arm alternating
       run.sh host BUILD                   ctest ds4_store_test in BUILD (CPU only, the repo's own gate)
       run.sh build                        configure + build maya-ds4 and ds4_store_test into a NEW dir
                                           (BACKEND=cuda|hip, ARCH, JOBS)
       run.sh dry   ab|host BIN... CONFIG  print every command; run nothing
   the arguments and every knob (PROMPT_TOK, PROMPT_FILE, MAXNEW, REPEATS, SSD_CACHE, GPUS, PACK, ENVS,
   BACKEND, ARCH, JOBS, PYTHON, OUT, INSTALL): read the header of this file.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in ab|host|build|dry) shift ;; *) usage; exit 1 ;; esac

GPUS=${GPUS:-0}
MAXNEW=${MAXNEW:-64}
REPEATS=${REPEATS:-2}
SSD_CACHE=${SSD_CACHE:-auto}
PROMPT_TOK=${PROMPT_TOK:-}
PROMPT_FILE=${PROMPT_FILE:-}
PACK=${PACK:-}
BACKEND=${BACKEND:-cuda}
ARCH=${ARCH:-}
JOBS=${JOBS:-$(nproc)}
ENVS=${ENVS:-}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
if [ -x "$PYTHON" ]; then :; else PYTHON=python3; fi
command -v "$PYTHON" >/dev/null 2>&1 || die "no python interpreter (tried $PYTHON and python3)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=${OUT:-$HERE/out}
INSTALL=${INSTALL:-}

abs() { "$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

BIN_OLD= BIN_ON= CONFIG= BUILD= DRYMODE=
case "$MODE" in
  build)
    : ;;
  dry)
    DRYMODE=${1:-ab}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
        ;;
      ab)
        [ $# -eq 4 ] || { usage; exit 1; }
        shift
        BIN_OLD=${1:-}
        BIN_ON=${2:-}
        CONFIG=${3:-}
        [[ -n $BIN_OLD && -n $BIN_ON && -n $CONFIG ]] || { usage; exit 1; }
        ;;
      host)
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
  ab)
    [ $# -eq 3 ] || { usage; exit 1; }
    BIN_OLD=${1:-}
    BIN_ON=${2:-}
    CONFIG=${3:-}
    [[ -n $BIN_OLD && -n $BIN_ON && -n $CONFIG ]] || { usage; exit 1; }
    ;;
  host)
    [ $# -eq 1 ] || { usage; exit 1; }
    BUILD=${1:-}
    [[ -n $BUILD ]] || { usage; exit 1; }
    ;;
esac

[[ $MAXNEW =~ ^[0-9]+$ ]] && [ "$MAXNEW" -ge 1 ] || die "MAXNEW must be a positive integer (got '$MAXNEW')"
[[ $REPEATS =~ ^[0-9]+$ ]] && [ "$REPEATS" -ge 1 ] || die "REPEATS must be a positive integer (got '$REPEATS')"
[[ $JOBS =~ ^[0-9]+$ ]] && [ "$JOBS" -ge 1 ] || die "JOBS must be a positive integer (got '$JOBS')"
case "$BACKEND" in cuda|hip) ;; *) die "BACKEND must be cuda or hip (got '$BACKEND')" ;; esac
case "$SSD_CACHE" in auto|off|*[0-9]*) ;; *) die "SSD_CACHE must be auto, off or a size in GB (got '$SSD_CACHE')" ;; esac
if [ "$MODE" = ab ]; then
  [ -n "$PROMPT_TOK" ] || [ -n "$PROMPT_FILE" ] || die "ab needs PROMPT_TOK or PROMPT_FILE (the --ids prompt)"
  [ -z "$PROMPT_TOK" ] || [ -z "$PROMPT_FILE" ] || die "set PROMPT_TOK or PROMPT_FILE, not both"
fi

OUT=$(abs "$OUT")

case "$MODE" in
  ab)
    BIN_OLD=$(abs "$BIN_OLD")
    BIN_ON=$(abs "$BIN_ON")
    CONFIG=$(abs "$CONFIG")
    ;;
  host)
    BUILD=$(abs "$BUILD")
    ;;
esac

# ---- the config: read-only; its args filtered, its paths resolved (ab mode only) --------------------------
if [ "$MODE" = ab ]; then
  [ -f "$CONFIG" ] || die "no config at $CONFIG"
  CFG_INSTALL=$("$PYTHON" - "$CONFIG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
cwd = cfg.get("cwd") or ""
install = os.environ.get("INSTALL") or (cwd if os.path.isabs(cwd) else "") or "."
print(install)
PY
  ) || die "could not parse the config $CONFIG"
  [ -n "$INSTALL" ] || INSTALL=$CFG_INSTALL
  case "$INSTALL" in /*) : ;; *) INSTALL=$(abs "$INSTALL") ;; esac

  # the pack: the PACK knob, else the config's own --pack (resolved against INSTALL)
  CFG_PACK=$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
args = list(json.load(open(sys.argv[1])).get("args") or [])
print(args[args.index("--pack") + 1] if "--pack" in args else "")
PY
  ) || die "could not read the config's --pack"
  if [ -n "$PACK" ]; then
    case "$PACK" in /*) : ;; *) PACK=$(abs "$PACK") ;; esac
  elif [ -n "$CFG_PACK" ]; then
    PACK=$CFG_PACK
    case "$PACK" in /*) : ;; *) PACK=$(abs "$INSTALL/$PACK") ;; esac
  fi

  # what the script replaces or drops; everything else in the config's args passes through unchanged
  CFG_ARGS_OUT=$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
args = list(json.load(open(sys.argv[1])).get("args") or [])
DROP_VALUE = {"--pack", "--ids", "--ssd-cache", "--n", "--parallel"}
DROP_FLAG = {"--serve"}
kept, i = [], 0
while i < len(args):
    a = args[i]
    if a in DROP_VALUE:
        i += 2
        continue
    if a in DROP_FLAG:
        i += 1
        continue
    kept.append(a)
    i += 1
for a in kept:
    print(a)
PY
  ) || die "could not filter the config's args"
  mapfile -t CFG_ARGS_RAW <<< "$CFG_ARGS_OUT"
  CFG_ARGS=()
  for a in "${CFG_ARGS_RAW[@]}"; do [ -n "$a" ] && CFG_ARGS+=("$a"); done
fi

# ---- the runs ----------------------------------------------------------------------------------------------------
ENVS_ARR=()
if [ -n "$ENVS" ]; then
  read -r -a ENVS_ARR <<< "$ENVS"
fi

ab_arms() {
  [ -n "$PACK" ] || die "no pack: set PACK or the config's --pack"
  local ids=$PROMPT_TOK
  if [ -n "$PROMPT_FILE" ]; then
    case "$PROMPT_FILE" in /*) : ;; *) PROMPT_FILE=$(abs "$PROMPT_FILE") ;; esac
    ids=@$PROMPT_FILE
  fi
  local rep arm rc=0
  mkdir -p "$OUT"
  for rep in $(seq 1 "$REPEATS"); do
    for arm in old new; do
      local bin=$BIN_OLD
      [ "$arm" = new ] && bin=$BIN_ON
      local log=$OUT/ab_rep${rep}_$arm.log tokf=$OUT/ab_rep${rep}_$arm.tokens
      say "ab rep $rep/$REPEATS arm: $arm ($bin, --ssd-cache $SSD_CACHE)"
      if [ "$DRY" = 1 ]; then
        printf 'env SAGUARO_DS4_SLOT_KEEP=0'
        local e
        for e in ${ENVS_ARR[@]+"${ENVS_ARR[@]}"}; do printf ' %q' "$e"; done
        printf '\n'
        printf '%q' "$bin"
        printf ' --pack %q --gpus %q --ssd-cache %q --n %q --profile-readonly --ids %q' "$PACK" "$GPUS" "$SSD_CACHE" "$MAXNEW" "$ids"
        local a
        for a in ${CFG_ARGS[@]+"${CFG_ARGS[@]}"}; do printf ' %q' "$a"; done
        printf '\n'
        continue
      fi
      ( cd "$INSTALL" && env SAGUARO_DS4_SLOT_KEEP=0 ${ENVS_ARR[@]+"${ENVS_ARR[@]}"} "$bin" \
          --pack "$PACK" --gpus "$GPUS" --ssd-cache "$SSD_CACHE" --n "$MAXNEW" --profile-readonly --ids "$ids" \
          ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} ) >"$tokf" 2>"$log"
      rc=$?
      grep -E '^prompt: |^decode: ' "$log" || true
      grep -E 'RAM store \(--ssd-cache\)|read in at load|experts held by slot size' "$log" || true
      grep -E '^RAM store: ' "$log" || true
      [ $rc -eq 0 ] || warn "the $arm arm exited $rc - see $log"
    done
  done
  say "ab verdict"
  if [ "$DRY" = 1 ]; then
    echo "(dry: the token comparison and the verdict print here for real)"
    return 0
  fi
  local bad=0 rep2
  for rep2 in $(seq 1 "$REPEATS"); do
    if ! cmp -s "$OUT/ab_rep${rep2}_old.tokens" "$OUT/ab_rep${rep2}_new.tokens"; then
      warn "rep $rep2: the arms' tokens DIFFER - the port changed an answer (the store is a cache; it must not)"
      "$PYTHON" - "$OUT/ab_rep${rep2}_old.tokens" "$OUT/ab_rep${rep2}_new.tokens" <<'PY' || bad=1
import sys
def toks(p):
    line = open(p).readline().strip()
    return [t for t in line.split(",") if t]
a, b = toks(sys.argv[1]), toks(sys.argv[2])
n = min(len(a), len(b))
for i in range(n):
    if a[i] != b[i]:
        print("first differing token: position %d (old %s, new %s); %d of %d / %d differ" %
              (i + 1, a[i], b[i], sum(1 for x, y in zip(a, b) if x != y), len(a), len(b)))
        break
else:
    print("one arm's tokens are a prefix of the other's: %d vs %d" % (len(a), len(b)))
PY
      bad=1
    fi
  done
  for rep2 in $(seq 2 "$REPEATS"); do
    cmp -s "$OUT/ab_rep1_old.tokens" "$OUT/ab_rep${rep2}_old.tokens" \
      || { warn "the OLD arm is not deterministic across reps (rep 1 vs $rep2) - the run itself is unstable; grade nothing"; bad=1; }
    cmp -s "$OUT/ab_rep1_new.tokens" "$OUT/ab_rep${rep2}_new.tokens" \
      || { warn "the NEW arm is not deterministic across reps (rep 1 vs $rep2) - the run itself is unstable; grade nothing"; bad=1; }
  done
  if [ $bad -ne 0 ]; then
    echo "EXACTNESS: FAILED - the tokens above are the verdict; a difference is the port falsifying its no-arithmetic-change claim"
    exit 2
  fi
  cat <<'VERDICT'
EXACTNESS: the greedy tokens are identical, rep for rep, old store vs new --ssd-cache on: bit-identical.
SPEED on vs off (old store vs new, same --ssd-cache): grade the per-arm "decode:" and "prompt:" tok/s
above (the new store's gain: upstream +10% decode, +12% prompt, +24% experts in the same RAM - 11,700 vs
9,430 in 114 GB), and the load lines' "experts read in at load (X GB of its Y GB)": at the same budget the
new store holds more.  POS = identical tokens and the new arm not slower (the capacity figure up);
NEU = identical tokens, no measurable speed change (the pack fits anyway - the store holds every expert);
NEG = identical tokens but the new arm slower (a class regression - report the per-class figures).
VERDICT
}

host_gate() {
  say "host gate: ctest ds4_store_test in $BUILD"
  if [ "$DRY" = 1 ]; then
    printf 'nice -n 19 ctest --test-dir %q -N -R ^ds4_store_test$\n' "$BUILD"
    printf 'nice -n 19 ctest --test-dir %q -R ^ds4_store_test$ --output-on-failure\n' "$BUILD"
    return 0
  fi
  [ -d "$BUILD" ] || die "no build dir at $BUILD"
  # ctest exits 0 when it finds no tests: an unbuilt suite would pass silently - list the test first
  local listed
  listed=$(nice -n 19 ctest --test-dir "$BUILD" -N -R '^ds4_store_test$' 2>/dev/null | grep -c 'Test  *#')
  [ "$listed" -ge 1 ] || die "the build dir has no ds4_store_test test - configure with MAYA_BUILD_TESTS=ON and build it: cmake --build $BUILD --target ds4_store_test"
  nice -n 19 ctest --test-dir "$BUILD" -R '^ds4_store_test$' --output-on-failure || die "ds4_store_test FAILED"
  echo "HOST GATE: ds4_store_test ALL OK (the port's +31 size-class checks included)"
}

case "$MODE" in
  build)
    say "build ($BACKEND, ARCH=${ARCH:-native}, jobs $JOBS) into $OUT/build-$BACKEND"
    local_args=(-S "$HERE/../../.." -B "$OUT/build-$BACKEND" -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON)
    if [ "$BACKEND" = cuda ]; then
      local_args+=(-DMAYA_ENABLE_CUDA=ON)
      [ -n "$ARCH" ] && local_args+=(-DCMAKE_CUDA_ARCHITECTURES="$ARCH")
    else
      local_args+=(-DMAYA_ENABLE_HIP=ON -DMAYA_PREFILL_MMQ=ON)
    fi
    if [ "$DRY" = 1 ]; then
      printf 'cmake'
      printf ' %q' "${local_args[@]}"
      printf '\n'
      printf 'nice -n 19 cmake --build %q --target maya-ds4 ds4_store_test -j %d\n' "$OUT/build-$BACKEND" "$JOBS"
    else
      nice -n 19 cmake "${local_args[@]}" || die "cmake configure failed"
      nice -n 19 cmake --build "$OUT/build-$BACKEND" --target maya-ds4 ds4_store_test -j "$JOBS" || die "build failed"
      echo "built: $OUT/build-$BACKEND (the engine: saguaro-ds4; the host gate: ctest -R ds4_store_test)"
    fi
    ;;
  ab)
    ab_arms
    ;;
  host)
    host_gate
    ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi