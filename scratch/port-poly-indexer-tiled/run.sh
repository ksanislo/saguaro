#!/usr/bin/env bash
# scratch/port-poly-indexer-tiled/run.sh - the manager's card-window script for port-poly-indexer-tiled
# (PLAN-port-poly-indexer-tiled.md): PolyStrata PR 563 (REPORT-up-poly-1207 top-10 item 2, "tiled QSA indexer
# scoring + coalesced top-k for long prompts", claimed bit-identical, +19.5%/+20.7% on 157K-token prompts).
# The task ported NO code: PR 563's files (engine/src/poly/qwen4.cu, qwen4_kernels.hpp, qwen4_test.cu) have no
# landing site here, and both kernels' functionality already exists in engines/qfn's QSA select path in adapted,
# measured, parity-tested form: block_scores_thread_kernel (the bit-identical tiled prompt scorer - CUDA
# qsa_select.cu:1473, HIP :1368) is default ON on T4 since K1 (scores_thread_on -> sm75_default, :1925-1938) and
# default ON on gfx12 for long prompts (gate active_blocks >= 16385 && nq >= 64, :2005-2006; sel_batch=256),
# opt-in elsewhere via SAGUARO_SCORES_THREAD=1/0; block_topk_wide_kernel (:1074) is the coalesced-histogram top-k
# (thread t reads blocks t, t+1024, ...) with ids identical to the reference radix kernel.  So this script
# CONFIRMS the audit on hardware: (1) test mode runs the repo's own suite for the audited path (qsa_scores_parity
# compares the thread kernel's scores to the warp kernel's BITWISE, qsa_topk_active_parity the selected ids,
# the benches gate against FP64); (2) check/ab A/B the two scorer kernels end to end through the engine -
# the greedy tokens must be identical (bitwise kernels) and the =1 arm's speed graded beside =0.
# Base: saguaro/dev (no task commits touch code).  ONE build serves both arms: the switch is the engine's
# own existing SAGUARO_SCORES_THREAD env (=0 warp reference, =1 the thread kernel + the firing trace line).
#
# NEVER run this on a worktree box: check/ab load a model on a card and test mode runs GPU tests.  This run
# tested dry mode + the off-card paths only.
#
#   run.sh check  BIN CONFIG      exactness: the prompt scorer's two kernels (SAGUARO_SCORES_THREAD=0 warp vs
#                                 =1 thread), two concurrent BGEN requests, greedy tokens must be identical;
#                                 also reports whether the =1 arm logged its firing line ("qsa exact thread")
#   run.sh test   [BUILD_DIR]     the repo's parity/bench suite for the audited path: builds the registered
#                                 qsa_* test targets in <BUILD_DIR>/qfn and ctests them (default BUILD_DIR:
#                                 $OUT/build-$BACKEND, what build mode makes; a HIP build's sub-build has tests
#                                 OFF - the script reconfigures it with -DSAGUARO_BUILD_TESTS=ON first)
#   run.sh ab     BIN CONFIG      speed: the check's two arms, per-request decode tok/s + wall time
#   run.sh build                  tools/build.py into a NEW dir (BACKEND=cuda|hip, ARCH)
#   run.sh dry   <mode> ...       print every command; run nothing
#
#   BIN       the saguaro-qfn engine binary (build mode below builds it: <dir>/qfn/saguaro-qfn)
#   CONFIG    the production config JSON, READ-ONLY.  Its "args" carry the model/kv settings; this script drops
#             what it replaces (--serve --batch --slots --batch-mtp --batch-groups --ids --tokens --tokens-file
#             --session-dir - the batch-mtp flags keep the speculative-draft decode rows out of the A/B) and
#             passes the rest through.  Its "env" is NOT applied (production env may point at install paths):
#             pass what a run needs via ENVS.
#   PROMPT_TOK / PROMPT_FILE   the prompt's token ids (commas or whitespace on the command line, or one line
#                              of ids in the file).  check/ab: both slots read this prompt (SUF0/SUF1 extend it).
#   MAXNEW    check/ab: tokens per request (default 32)
#   SUF0/SUF1 check/ab: extra token ids appended to the prompt for slot 0 / slot 1 (space-separated; default none)
#   GPUS      the engine's --gpus (default 0)
#   READY_TIMEOUT / REQ_TIMEOUT  seconds: the engine's READY line (model load; default 900) / every request's
#             last line (default 300; a >= 65K-token prompt's first batch scores long - raise it if the card is slow)
#   BACKEND/ARCH  build mode: cuda (default) or hip (tools/build.py --backend); the arch list
#             (75 on a T4, 61 on a P40 - Pascal needs a CUDA 12.x toolkit; gfx1201 on the 9070 XT).  test mode
#             reads BACKEND for the sub-build's reconfigure and the log name; check/ab read it for the HIP
#             prompt-length warning (set BACKEND=hip on the 9070 XT there too).
#   BUILD_DIR test mode: the root build dir whose qfn/ sub-build to test (default $OUT/build-$BACKEND)
#   ENVS      extra KEY=VALUE pairs (space-separated) for every engine run
#   PYTHON    python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT       output dir (default: <this script's dir>/out)
#   INSTALL   the install root the config's relative paths resolve against (default: the config's absolute
#             "cwd", else the caller's directory)
#
# host classes (PLAN's 12-07 rule - the task changes no code; the audited feature is the engine's existing QSA
# prompt scorer / top-k, gated per class below):
#   T4 sm_75 (CUDA):        APPLIES - the thread kernel is default ON here since K1.  build BACKEND=cuda
#                           ARCH=75; test (qsa_scores_parity et al., all registered in this build); check + ab
#                           on one T4 (--gpus 0).  The CUDA thread gate has no prompt-length bound.
#   RX 9070 XT gfx1201 (HIP): APPLIES - build BACKEND=hip ARCH=gfx1201; test (the script reconfigures the
#                           sub-build with tests ON; qsa_scores_gfx1100_parity runs on gfx12 - the test's own
#                           gate, qsa_scores_gfx1100_parity.cpp:164 - and sets SAGUARO_SCORES_THREAD=1;TRACE=1
#                           itself).  check + ab need a prompt of >= ~65.5K tokens (the HIP gate: active_blocks
#                           >= 16385 at 4 cells per pooled key, idx_block=4) or the =1 arm silently falls back
#                           to the warp kernel - the script warns and the missing firing line proves it.
#   P40 sm_61 (CUDA):       APPLIES to a single-P40 QFN build (build BACKEND=cuda ARCH=61; needs a CUDA 12.x
#                           toolkit - tools/build.py refuses CUDA 13 for Pascal with the reason).  test also
#                           builds qsa_pattn_parity here (_strata_pre75, CMakeLists.txt:649-656).  check + ab:
#                           expect NEU on speed - the P100 gain measured at the thread kernel is +1..3% at
#                           30-60K tokens, under the 3% bar for a new default (qsa_select.cu:1922-1924); the
#                           house keeps the warp kernel default there on that measurement, the script grades it.
#   Mac Metal:              NOT APPLICABLE - qsa_select.cu is CUDA/HIP source; the Metal build carries its own
#                           QSA kernels (engines/qfn/metal/kernels/qsa*.metal) that PR 563 leaves alone ("Unchanged:
#                           ... the Metal path"); there is nothing to confirm here.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   test:  per-test Passed/Failed/Skip (Skip = exit 77: this card/build does not run that test - disclosed, not
#          a failure) + the log path.  EXACTNESS evidence: qsa_scores_parity compares every score of the thread
#          kernel to the warp kernel bitwise; qsa_topk_active_parity the selected ids; the benches gate against
#          FP64 (a failed gate exits non-zero -> Failed).
#   check: EXACTNESS - the two arms' greedy tokens identical per slot (the kernels are bitwise by construction -
#          a difference is a failure, exit 2), plus the =1 arm's firing line ("qsa exact thread: ...") when the
#          fast path ran (HIP: absent means the prompt is below the card's gate - see above; CUDA: the engine
#          logs nothing there, qsa_scores_parity is the bitwise evidence).
#   ab:    SPEED on vs off - per-request decode tok/s (BDONE's ms) and the run's wall time, =1 beside =0, plus
#          the check's exactness verdict.  Note the tok/s measures the decode phase; the scorer's gain is in the
#          prompt phase (wall time of a long-prompt run is the honest end-to-end figure - read it beside the tokens).
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; the engine runs under --serve
# as this script's child (never touches the production install, never kills a process that is not its own);
# builds and test-target builds run under nice -n 19.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh check  BIN CONFIG     exactness: SAGUARO_SCORES_THREAD=0 vs =1, greedy tokens identical
       run.sh test   [BUILD_DIR]    the repo's qsa_* parity/bench suite (builds the targets, runs ctest)
       run.sh ab     BIN CONFIG     speed: the check's two arms, decode tok/s + wall time
       run.sh build                 tools/build.py into a NEW dir (BACKEND=cuda|hip, ARCH)
       run.sh dry   <mode> ...      print every command; run nothing
    the arguments and every knob (PROMPT_TOK, PROMPT_FILE, MAXNEW, SUF0, SUF1, GPUS, READY_TIMEOUT, REQ_TIMEOUT,
    BACKEND, ARCH, BUILD_DIR, ENVS, PYTHON, OUT, INSTALL): read the file's header.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in check|test|ab|build|dry) shift ;; *) usage; exit 1 ;; esac

MAXNEW=${MAXNEW:-32}
PROMPT_TOK=${PROMPT_TOK:-}
PROMPT_FILE=${PROMPT_FILE:-}
SUF0=${SUF0:-}
SUF1=${SUF1:-}
GPUS=${GPUS:-0}
READY_TIMEOUT=${READY_TIMEOUT:-900}
REQ_TIMEOUT=${REQ_TIMEOUT:-300}
BACKEND=${BACKEND:-cuda}
ARCH=${ARCH:-}
BUILD_DIR=${BUILD_DIR:-}
ENVS=${ENVS:-}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
if [ -x "$PYTHON" ]; then :; else PYTHON=python3; fi
command -v "$PYTHON" >/dev/null 2>&1 || die "no python interpreter (tried $PYTHON and python3)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
INSTALL=${INSTALL:-}

abs() { "$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

BIN= CONFIG= DRYMODE=
case "$MODE" in
  build)
    : ;;
  test)
    if [ $# -gt 1 ]; then usage; exit 1; fi
    [ $# -eq 1 ] && BUILD_DIR=${1:-}
    ;;
  dry)
    DRYMODE=${1:-check}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
        ;;
      test)
        [ $# -le 2 ] || { usage; exit 1; }
        [ $# -eq 2 ] && BUILD_DIR=${2:-}
        ;;
      check|ab)
        [ $# -eq 3 ] || { usage; exit 1; }
        shift
        BIN=${1:-}
        CONFIG=${2:-}
        [[ -n $BIN && -n $CONFIG ]] || { usage; exit 1; }
        ;;
      *) usage; exit 1 ;;
    esac
    DRY=1
    MODE=$DRYMODE
    ;;
  *)
    [ $# -eq 2 ] || { usage; exit 1; }
    BIN=${1:-}
    CONFIG=${2:-}
    [[ -n $BIN && -n $CONFIG ]] || { usage; exit 1; }
    ;;
esac

[[ $MAXNEW =~ ^[0-9]+$ ]] && [ "$MAXNEW" -ge 1 ] || die "MAXNEW must be a positive integer (got '$MAXNEW')"
[[ $READY_TIMEOUT =~ ^[0-9]+$ ]] && [ "$READY_TIMEOUT" -ge 1 ] || die "READY_TIMEOUT must be positive"
[[ $REQ_TIMEOUT =~ ^[0-9]+$ ]] && [ "$REQ_TIMEOUT" -ge 1 ] || die "REQ_TIMEOUT must be positive"
case "$BACKEND" in cuda|hip) ;; *) die "BACKEND must be cuda or hip (got '$BACKEND')" ;; esac
if [ "$MODE" != build ] && [ "$MODE" != test ]; then
  if [ -n "$PROMPT_TOK" ] && [ -n "$PROMPT_FILE" ]; then
    die "give PROMPT_TOK or PROMPT_FILE, not both"
  fi
  if [ -z "$PROMPT_TOK" ] && [ -z "$PROMPT_FILE" ]; then
    die "$MODE needs PROMPT_TOK or PROMPT_FILE (the prompt's token ids)"
  fi
fi

OUT=$(abs "$OUT")

if [ "$MODE" = check ] || [ "$MODE" = ab ]; then
  BIN=$(abs "$BIN")
  CONFIG=$(abs "$CONFIG")
fi

# ---- the config: read-only; its args filtered, the request plan built (check/ab only) -------------------------------
if [ "$MODE" = check ] || [ "$MODE" = ab ]; then
  [ -f "$CONFIG" ] || die "no config at $CONFIG"
  CFG_INSTALL=$("$PYTHON" - "$CONFIG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
cwd = cfg.get("cwd") or ""
print(os.environ.get("INSTALL") or (cwd if os.path.isabs(cwd) else "") or ".")
PY
  ) || die "could not parse the config $CONFIG"

  [ -n "$INSTALL" ] || INSTALL=$CFG_INSTALL
  case "$INSTALL" in /*) : ;; *) INSTALL=$(abs "$INSTALL") ;; esac

  # the engine's args: the config's, minus what this script replaces, plus --serve --gpus --batch 2
  RUN_ARGS_JSON=$("$PYTHON" - "$CONFIG" "$GPUS" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
gpus = sys.argv[2]
args = list(cfg.get("args") or [])
DROP_VALUE = {"--batch", "--slots", "--ids", "--tokens", "--tokens-file", "--session-dir"}
DROP_FLAG = {"--serve", "--batch-mtp", "--batch-groups"}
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
kept += ["--gpus", gpus, "--batch", "2"]
print(json.dumps(kept))
PY
  ) || die "could not filter the config's args"

  # the request spec: the prompt (ids), per-slot suffixes, the two-slot plan
  REQ=$("$PYTHON" - "$MAXNEW" "$PROMPT_TOK" "$PROMPT_FILE" "$SUF0" "$SUF1" <<'PY'
import json, sys
maxnew = int(sys.argv[1])
tok, file, suf0, suf1 = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
def ids(s):
    return [int(t) for t in s.replace(",", " ").split()]
prompt = ids(tok) if tok else ids(open(file).read()) if file else []
if not prompt:
    sys.exit("the prompt has no token ids")
reqs = [{"slot": 0, "max_new": maxnew, "ids": prompt + ids(suf0)},
        {"slot": 1, "max_new": maxnew, "ids": prompt + ids(suf1)}]
print(json.dumps({"mode": "ab", "prompt_len": len(prompt), "requests": reqs}))
PY
  ) || die "could not build the request spec"
fi

# ---- the driver: one engine run under --serve; the spec file as argv, the result JSON on stdout --------------------
driver_py() {
  "$PYTHON" - "$BIN" "$READY_TIMEOUT" "$REQ_TIMEOUT" "$1" "$2" <<'PY'
import json, os, queue, subprocess, sys, threading, time

bin_path, ready_timeout, req_timeout = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
spec = json.load(open(sys.argv[4]))
errlog = sys.argv[5]
args = json.loads(os.environ["QFN_RUN_ARGS"])
env = dict(os.environ)
for kv in os.environ.get("QFN_RUN_ENVS", "").split():
    k, _, v = kv.partition("=")
    if k:
        env[k] = v

# the engine's stderr goes straight to the log file the manager reads (and the firing line is grepped from):
# an unread PIPE would both hide it and, past its buffer, block the engine on a long run.
errf = open(errlog, "w")
proc = subprocess.Popen([bin_path, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                        stderr=errf, text=True, bufsize=1, env=env, cwd=os.environ["QFN_INSTALL"])
lines = queue.Queue()

def reader():
    try:
        for line in proc.stdout:
            lines.put(line.rstrip("\n"))
    finally:
        lines.put(None)

threading.Thread(target=reader, daemon=True).start()

def read_until(pred, timeout, what):
    buf, t0 = [], time.monotonic()
    while True:
        left = timeout - (time.monotonic() - t0)
        if left <= 0:
            raise SystemExit(f"FAIL: {what}: no answer within {timeout:.0f} s; saw {buf[-8:]}")
        try:
            line = lines.get(timeout=min(left, 1.0))
        except queue.Empty:
            continue
        if line is None:
            raise SystemExit(f"FAIL: {what}: the engine ended (exit {proc.poll()}); see the stderr log")
        if line.startswith("ERR"):
            raise SystemExit(f"FAIL: {what}: the engine said {line!r}")
        buf.append(line)
        if pred(line):
            return buf

try:
    read_until(lambda l: l.startswith("READY "), ready_timeout, "READY")
    result = {"ok": True}
    slots = {r["slot"]: {"first": None, "tokens": [], "bdone_ms": None} for r in spec["requests"]}
    # the slot-less T line (a request's first token) arrives in admission order - the engine takes control
    # lines one request at a time - so it goes to the first request, in send order, still without its first.
    req_order = [r["slot"] for r in spec["requests"]]
    for r in spec["requests"]:
        proc.stdin.write(f"BGEN {r['slot']} {r['max_new']} temperature=0 "
                         f"{','.join(str(t) for t in r['ids'])}\n")
        proc.stdin.flush()
    t0 = time.monotonic()
    pending = set(slots)
    while pending:
        try:
            line = lines.get(timeout=req_timeout)
        except queue.Empty:
            raise SystemExit(f"FAIL: no answer within {req_timeout:.0f} s with slots {sorted(pending)} open")
        if line is None:
            raise SystemExit(f"FAIL: the engine ended with slots {sorted(pending)} open; see the stderr log")
        if line.startswith("ERR"):
            raise SystemExit(f"FAIL: the engine said {line!r}")
        f = line.split()
        if line.startswith("T ") and len(f) == 2:
            for s in req_order:
                if slots[s]["first"] is None:
                    slots[s]["first"] = int(f[1])
                    break
        elif line.startswith("BT ") and len(f) == 3:
            s = int(f[1])
            if s in slots:
                slots[s]["tokens"].append(int(f[2]))
        elif line.startswith("BDONE ") and len(f) >= 2:
            s = int(f[1])
            if s in slots:
                slots[s]["bdone_ms"] = float(f[4]) if len(f) > 4 else None
                pending.discard(s)
    result["wall_s"] = time.monotonic() - t0
    result["slots"] = {str(s): {"tokens": ([slots[s]["first"]] if slots[s]["first"] is not None else [])
                                + slots[s]["tokens"],
                                "bdone_ms": slots[s]["bdone_ms"]} for s in slots}
    print(json.dumps(result))
finally:
    try:
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    except OSError:
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    for p in (proc.stdin, errf):   # close before interpreter exit: a dead engine's stdin pipe must not
        try:                         # flush at GC (a BrokenPipeError warning); errf is the engine's stderr log.
            p.close()                # proc.stdout stays: the reader thread owns it (a daemon, gone at exit).
        except OSError:
            pass
PY
}

run_driver() {   # run_driver SPEC_FILE RESULT_FILE ARM
  local spec result arm env_str errlog
  spec=$1 result=$2 arm=$3
  env_str=""
  errlog=${result%.json}.err
  if [ "$arm" = on ]; then
    # =1 plus the trace so the HIP firing line prints on the arm that must prove the fast path ran
    env_str="SAGUARO_SCORES_THREAD=1 SAGUARO_SCORES_THREAD_TRACE=1 "
  else
    env_str="SAGUARO_SCORES_THREAD=0 "
  fi
  env_str+="${ENVS[*]:-}"
  QFN_RUN_ARGS=$RUN_ARGS_JSON QFN_RUN_ENVS=$env_str QFN_INSTALL=$INSTALL \
    driver_py "$spec" "$errlog" > "$result" 2> "${errlog}.drv" \
    || { echo "the $arm arm's driver errored (its stderr):" >&2; cat "${errlog}.drv" >&2
         echo "the engine's last stderr lines:" >&2; tail -5 "$errlog" >&2; return 1; }
}

engine_cmd() {   # engine_cmd ARM -> the command line, for dry mode
  local arm=$1 a env_str
  printf '%s' "$BIN --serve"
  for a in $("$PYTHON" -c 'import json, sys; [print(x) for x in json.loads(sys.argv[1])]' "$RUN_ARGS_JSON"); do
    printf ' %q' "$a"
  done
  if [ "$arm" = on ]; then env_str="SAGUARO_SCORES_THREAD=1 SAGUARO_SCORES_THREAD_TRACE=1"; else env_str="SAGUARO_SCORES_THREAD=0"; fi
  printf '   # arm %s (%s)\n' "$arm" "$env_str"
}

# ---- the modes ----------------------------------------------------------------------------------------------------
case "$MODE" in
  build)
    say "build ($BACKEND, ARCH=${ARCH:-default}) into $OUT/build-$BACKEND"
    build_cmd=("$PYTHON" tools/build.py "$OUT/build-$BACKEND" --backend "$BACKEND")
    [ -n "$ARCH" ] && build_cmd+=(--arch "$ARCH")
    if [ "$DRY" = 1 ]; then
      printf 'nice -n 19 '
      printf '%q ' "${build_cmd[@]}"
      printf '\n'
    else
      ( cd "$ROOT" && nice -n 19 "${build_cmd[@]}" ) || die "build failed"
      echo "built: $OUT/build-$BACKEND/qfn/saguaro-qfn"
    fi
    ;;
  test)
    BUILD_DIR=${BUILD_DIR:-$OUT/build-$BACKEND}
    BUILD_DIR=$(abs "$BUILD_DIR")
    QFN=$BUILD_DIR/qfn
    # the audited path's tests, as registered in engines/qfn/CMakeLists.txt (CUDA :660-720, HIP :630-640,
    # P40-class :649-656): the thread scorer's bitwise parity, the top-k ids, the slots/daily merges, and the
    # benches (FP64-gated).  Anything else a build registers is left alone.
    RE='^(qsa_scores_parity|qsa_topk_active_parity|qsa_slots_parity|qsa_slots_parity_lanecell|qsa_merge_daily_parity_default|qsa_merge_daily_parity_daily|qsa_select_bench|qsa_select_bench_fp32_tiled|qsa_select_bench_sm75|qsa_scores_gfx1100_parity|qsa_pattn_parity)$'
    say "test ($BACKEND): the repo's qsa_* suite in $QFN"
    [ -d "$QFN" ] || die "no qfn sub-build at $QFN (run build mode first, or give BUILD_DIR)"
    listing() { ctest --test-dir "$QFN" -N 2>/dev/null | sed -n 's/^  Test  *#[0-9]*: //p'; }
    reconfigure() {
      # a HIP root build configures the sub-build with MAYA_BUILD_TESTS=OFF (root CMakeLists.txt:2649): no qsa_*
      # tests are registered.  Reconfigure the sub-build in place (its cache carries the compiler/arch/ggml
      # settings) with tests ON, and say so.  A later root rebuild reconfigures it back - re-running this mode
      # re-adds it.
      say "reconfiguring $QFN with -DSAGUARO_BUILD_TESTS=ON (the root build left tests off)"
      [ "$DRY" = 1 ] && { printf 'nice -n 19 cmake -S %q -B %q -DSAGUARO_BUILD_TESTS=ON\n' "$ROOT/engines/qfn" "$QFN"; return 0; }
      ( cd "$ROOT" && nice -n 19 cmake -S engines/qfn -B "$QFN" -DSAGUARO_BUILD_TESTS=ON ) \
        || die "the sub-build's reconfigure failed"
    }
    NAMES=$(listing)
    if ! printf '%s\n' "$NAMES" | grep -qE "$RE"; then
      if [ "$DRY" = 1 ]; then
        reconfigure
        echo "  (dry: once the qsa_* tests are registered this mode lists them, builds their targets and runs ctest)"
        printf 'nice -n 19 cmake --build %q --target <the registered qsa_* targets>\n' "$QFN"
        printf 'ctest --test-dir %q -R %q --output-on-failure\n' "$QFN" "$RE"
        exit 0
      fi
      reconfigure
      NAMES=$(listing)
      printf '%s\n' "$NAMES" | grep -qE "$RE" || die "the sub-build still registers none of the qsa_* tests"
    fi
    printf '%s\n' "$NAMES" | grep -E "$RE" | sed 's/^/  test: /'
    TARGETS=$(printf '%s\n' "$NAMES" | grep -E "$RE" | "$PYTHON" -c '
import sys
MAP = {"qsa_merge_daily_parity_default": "qsa_merge_daily_parity",
       "qsa_merge_daily_parity_daily": "qsa_merge_daily_parity",
       "qsa_slots_parity_lanecell": "qsa_slots_parity",
       "qsa_select_bench_fp32_tiled": "qsa_select_bench",
       "qsa_select_bench_sm75": "qsa_select_bench"}
seen = []
for line in sys.stdin:
    name = line.strip()
    if not name:
        continue
    t = MAP.get(name, name)
    if t not in seen:
        seen.append(t)
print(" ".join(seen))
') || die "could not map the tests to targets"
    [ -n "$TARGETS" ] || die "no qsa_* tests registered in $QFN"
    if [ "$DRY" = 1 ]; then
      printf 'nice -n 19 cmake --build %q --target' "$QFN"
      for t in $TARGETS; do printf ' %q' "$t"; done
      printf '\nctest --test-dir %q -R %q --output-on-failure\n' "$QFN" "$RE"
      exit 0
    fi
    say "building the test targets"
    ( cd "$ROOT" && nice -n 19 cmake --build "$QFN" --target $TARGETS ) || die "the test targets' build failed"
    say "ctest"
    mkdir -p "$OUT"
    ctest --test-dir "$QFN" -R "$RE" --output-on-failure 2>&1 | tee "$OUT/test-$BACKEND.log"
    rc=${PIPESTATUS[0]}
    "$PYTHON" - "$OUT/test-$BACKEND.log" "$rc" <<'PY' || exit 2
import re, sys
log, rc = open(sys.argv[1], errors="replace").read(), int(sys.argv[2])
rows = re.findall(r"Test\s+#\d+:\s+(\S+)\s+\.+\s*(\S+)", log)
if not rows:
    sys.exit(f"ctest produced no per-test status lines (exit {rc}); see {sys.argv[1]}")
bad = 0
for name, status in rows:
    s = status.rstrip(".")
    if "Passed" in s:
        verdict = "passed"
    elif "Skip" in s:
        verdict = "SKIPPED (exit 77: this card/build does not run that test)"
    else:
        verdict = "FAILED" if "Fail" in s else f"ENDED {s}"
        bad += 1
    print(f"  {name}: {verdict}")
skipped = sum(1 for _, s in rows if "Skip" in s)
passed = sum(1 for _, s in rows if "Passed" in s)
print(f"TESTS: {passed} passed, {skipped} skipped, {bad} failed/skipped-unexpected (exit {rc})")
if bad or rc != 0 or passed == 0:
    if bad:
        sys.exit(f"FAIL: {bad} test(s) did not pass and the suite's exit is {rc} - see {sys.argv[1]}")
    if passed == 0:
        sys.exit("FAIL: no test passed - the suite ran nothing here (a build or card that skips all of these is not a pass)")
    sys.exit(f"FAIL: the suite's exit is {rc} - see {sys.argv[1]}")
PY
    ;;
  check|ab)
    kind=$MODE
    PROMPT_LEN=$("$PYTHON" -c 'import json, sys; print(json.loads(sys.argv[1])["prompt_len"])' "$REQ")
    BLOCKS=$("$PYTHON" -c 'import math, sys; print(math.ceil(int(sys.argv[1]) / 4))' "$PROMPT_LEN")
    say "$kind: the prompt scorer's two kernels, SAGUARO_SCORES_THREAD=0 (warp, the bitwise reference) vs =1 (thread)"
    if [ "$BACKEND" = hip ] && [ "$BLOCKS" -lt 16385 ]; then
      warn "the prompt is ~$PROMPT_LEN tokens (~$BLOCKS pooled blocks at 4 cells each); the HIP gate needs >= 16385:"
      warn "the =1 arm will fall back to the warp kernel on gfx1201 - tokens still compare, the speed does not grade."
      warn "Give a prompt of >= ~65.5K tokens (PROMPT_FILE) to arm the fast path on that card."
    fi
    for arm in off on; do
      say "$kind arm: SAGUARO_SCORES_THREAD=$([ $arm = on ] && echo 1 || echo 0)"
      if [ "$DRY" = 1 ]; then
        engine_cmd "$arm"
        continue
      fi
      mkdir -p "$OUT"
      printf '%s\n' "$REQ" > "$OUT/${kind}_${arm}.req.json"
      run_driver "$OUT/${kind}_${arm}.req.json" "$OUT/${kind}_${arm}.json" "$arm" \
        || die "the $arm arm's run failed"
      if [ "$arm" = on ]; then
        # the firing line: the engine logs it once when the thread kernel actually ran (HIP needs the TRACE, set above)
        if grep -m1 -q "qsa exact thread" "$OUT/${kind}_on.err" 2>/dev/null; then
          echo "FIRED: the =1 arm logged the four-lanes-per-query scorer:"
          grep -m1 "qsa exact thread" "$OUT/${kind}_on.err" | sed 's/^/  /'
        else
          warn "the =1 arm logged no firing line: on gfx1201 that means the prompt is below the gate (the arm ran"
          warn "the warp kernel - speed numbers above are not the fast path's); on T4/P40 the CUDA path logs nothing"
          warn "(the repo's qsa_scores_parity is the bitwise evidence there - run test mode)."
        fi
      fi
      if [ "$kind" = ab ]; then
        "$PYTHON" - "$OUT/${kind}_${arm}.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(f"  wall {r['wall_s']:.1f} s")
for s in sorted(r["slots"], key=int):
    d = r["slots"][s]
    n, ms = len(d["tokens"]), d["bdone_ms"]
    rate = f"{(n - 1) / (ms / 1000.0):.1f} tok/s" if ms and n > 1 else "?"
    print(f"  slot {s}: {n} tokens in {ms:.0f} ms -> {rate}" if ms else f"  slot {s}: {n} tokens")
PY
      fi
    done
    if [ "$DRY" != 1 ]; then
      say "$kind verdict"
      "$PYTHON" - "$OUT/${kind}_off.json" "$OUT/${kind}_on.json" "$kind" <<'PY' || exit 2
import json, sys
off, on, kind = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
bad = 0
for s in sorted(off["slots"], key=int):
    a, b = off["slots"][s]["tokens"], on["slots"][s].get("tokens", [])
    same = a == b
    print(f"  slot {s}: =0 {len(a)} tokens, =1 {len(b)} tokens - {'identical' if same else 'DIFFER'}")
    if not same:
        bad += 1
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                print(f"    first difference at token {i}: {x} != {y}")
                break
if kind == "check":
    if bad:
        sys.exit(f"FAIL: EXACTNESS - {bad} slot(s) differ: the thread scorer is bitwise the warp kernel's, the tokens must match")
    print("EXACTNESS: the thread scorer (=1) gives the same greedy tokens as the warp reference (=0) - exact end to end"
          " (the audit's premise holds; the bitwise evidence per kernel is test mode's qsa_scores_parity / qsa_topk_active_parity)")
else:
    if bad:
        sys.exit(f"FAIL: EXACTNESS - {bad} slot(s) differ: the thread scorer is bitwise the warp kernel's, the tokens must match")
    print("EXACTNESS: identical tokens (as check)")
    print("SPEED: grade the =1 arm's tok/s and wall time beside =0 above (POS/NEU/NEG into plans/q1/PORT-RESULTS.md);"
          " on a P40 expect NEU - +1..3% at 30-60K tokens is under the house bar, qsa_select.cu:1922-1924)")
PY
    fi
    ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi