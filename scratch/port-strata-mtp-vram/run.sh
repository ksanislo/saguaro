#!/usr/bin/env bash
# scratch/port-strata-mtp-vram/run.sh - the manager's card-window script for port-strata-mtp-vram
# (PLAN-port-strata-mtp-vram.md): Strata a97fe55c7 (REPORT-up-strata-1207 top-10 item 6, "the MTP VRAM reserve
# computed from chunk/context/slots + start ladder", q4_mtp_reserve.hpp).  The task ported the header into
# engines/qfn/include/strata/core/mtp_reserve.hpp (formulae and ladder verbatim, the q4_ prefix dropped - disclosed)
# and wired it into engines/qfn/src/program/generate.cpp behind SAGUARO_MTP_VRAM_RESERVE (default OFF: the plan
# changes what a start keeps - the reserve, the chunk, the slots, the drafter itself - so the run is not
# bit-identical to the default start).  The script grades the switch on the card:
#   off arm: SAGUARO_MTP_VRAM_RESERVE=0 (the default start: the fixed reserve, the drafter as asked)
#   on  arm: SAGUARO_MTP_VRAM_RESERVE=1 (the computed reserve; a card that cannot hold it walks the ladder -
#            fewer slots, then a smaller chunk, then no drafter - one "saguaro generate: note:" line per step)
# ONE build serves both arms: the switch is read at start, nothing else differs.
#
# NEVER run this on a worktree box: check/ab load a model on a card.  This run tested dry mode + the off-card
# paths only.
#
#   run.sh check  BIN CONFIG      exactness: the two arms' greedy tokens must be identical; prints the on arm's
#                                 ladder note lines and both arms' "expert cache auto:" lines
#   run.sh test   [BUILD_DIR]     the port's unit test (mtp_reserve_test, no GPU) in <BUILD_DIR>/qfn
#   run.sh ab     BIN CONFIG      speed: the check's two arms, per-request decode tok/s + wall time
#   run.sh build                  tools/build.py into a NEW dir (BACKEND=cuda|hip, ARCH)
#   run.sh dry   <mode> ...       print every command; run nothing
#
#   BIN       the saguaro-qfn engine binary (build mode below builds it: <dir>/qfn/saguaro-qfn)
#   CONFIG    the production config JSON, READ-ONLY.  Its "args" carry the model/kv settings; this script drops
#             what it replaces (--serve --batch --slots --ids --tokens --tokens-file --session-dir --batch-mtp
#             --batch-groups) and passes the rest through - INCLUDING --mtp / --spec / --max-context / --prefill /
#             --vram-reserve-mib, which are what the plan reads.  A config WITHOUT --mtp makes the plan a no-op
#             (the arms are then identical by construction - the script warns).  Its "env" is NOT applied:
#             pass what a run needs via ENVS.
#   PROMPT_TOK / PROMPT_FILE   the prompt's token ids (commas or whitespace on the command line, or one line
#                              of ids in the file)
#   MAXNEW    check/ab: tokens per request (default 32)
#   GPUS      the engine's --gpus (default 0)
#   READY_TIMEOUT / REQ_TIMEOUT  seconds: the engine's READY line (model load; default 900) / every request's
#             last line (default 300)
#   BACKEND/ARCH  build mode: cuda (default) or hip (tools/build.py --backend); the arch list
#             (75 on a T4, 61 on a P40 - Pascal needs a CUDA 12.x toolkit; gfx1201 on the 9070 XT).  test mode
#             reads BACKEND for the sub-build's reconfigure and the log name.
#   BUILD_DIR test mode: the root build dir whose qfn/ sub-build to test (default $OUT/build-$BACKEND)
#   ENVS      extra KEY=VALUE pairs (space-separated) for every engine run, both arms
#   PYTHON    python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT       output dir (default: <this script's dir>/out)
#   INSTALL   the install root the config's relative paths resolve against (default: the config's absolute
#             "cwd", else the caller's directory)
#
# host classes (PLAN's 12-07 rule - the change is host-side start arithmetic in the QFN engine's generate.cpp,
# compiled by every CUDA/HIP/Metal build of engines/qfn):
#   T4 sm_75 (CUDA):        APPLIES - the served class with the MTP drafter.  build BACKEND=cuda ARCH=75;
#                           check + ab on one T4 (--gpus 0).  The plan is arch-independent arithmetic; the card
#                           only grades whether the reserve it computes keeps a real start alive and the speed.
#   RX 9070 XT gfx1201 (HIP): APPLIES - build BACKEND=hip ARCH=gfx1201; check + ab.  Same arithmetic under the
#                           ROCm build (device_free_bytes reads the HIP device).
#   P40 sm_61 (CUDA):       APPLIES to a single-P40 QFN build (build BACKEND=cuda ARCH=61; needs a CUDA 12.x
#                           toolkit - tools/build.py refuses CUDA 13 for Pascal with the reason).  check + ab:
#                           the tight-card ladder is exactly the P40's everyday shape (16 GB? no - 24 GB, but a
#                           UD pack + 128K context + the drafter is tight); expect the note lines to fire there.
#   Mac Metal:              NOT APPLICABLE for grading - the Metal project (engines/qfn/metal/CMakeLists.txt:131)
#                           builds the same generate.cpp, so the block compiles there, but the fleet's Macs run
#                           the Metal window engine's own MTP draft layer (metal/src/engine/window.cpp), not this
#                           CUDA/HIP start path; the plan fires only with --mtp + the switch on a QFN start.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   test:  mtp_reserve_test Passed/Failed + the log path (no GPU: pure host arithmetic).
#   check: EXACTNESS - the two arms' greedy tokens identical (exit 2 on any difference, the first differing
#          token reported, the on arm's ladder note lines printed beside it: a ladder step that moved the chunk
#          or dropped the drafter is a legitimate divergence to read, not a silent one).  Plus: whether the plan
#          fired at all (note lines) and both arms' expert-cache slot counts (the reserve's effect).
#   ab:    SPEED on vs off - per-request decode tok/s (BDONE's ms) and the wall time, =1 beside =0.  On a config
#          with room expect NEU (the reserve shrinks the expert cache; the cache size changes no output bit and
#          the drafter still drafts).  The POS evidence this port exists for: a start that FAILED before
#          ("MTP init: ... out of memory" / "window graph instantiate: out of memory" on the tight cards) now
#          starts and serves - run the production config that used to fail and read the note lines.
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; the engine runs under --serve
# as this script's child (never touches the production install, never kills a process that is not its own);
# builds and test-target builds run under nice -n 19.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh check  BIN CONFIG     exactness: SAGUARO_MTP_VRAM_RESERVE=0 vs =1, greedy tokens identical
       run.sh test   [BUILD_DIR]    the port's unit test (mtp_reserve_test) in the qfn sub-build
       run.sh ab     BIN CONFIG     speed: the check's two arms, decode tok/s + wall time
       run.sh build                 tools/build.py into a NEW dir (BACKEND=cuda|hip, ARCH)
       run.sh dry   <mode> ...      print every command; run nothing
    the arguments and every knob (PROMPT_TOK, PROMPT_FILE, MAXNEW, GPUS, READY_TIMEOUT, REQ_TIMEOUT,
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

# ---- the config: read-only; its args filtered (check/ab only) ------------------------------------------------------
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

  # the engine's args: the config's, minus what this script replaces, plus --serve --gpus --batch 2.  KEPT on
  # purpose: --mtp / --spec / --max-context / --prefill / --vram-reserve-mib - the plan reads them.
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

  # the plan needs the MTP drafter: warn once when the config carries none (the arms are then identical by
  # construction - the plan never runs)
  if ! "$PYTHON" -c 'import json, sys; a = json.load(open(sys.argv[1])).get("args") or []; sys.exit(0 if "--mtp" in a and "--spec" in a else 1)' "$CONFIG"; then
    warn "the config carries no --mtp/--spec: the start's plan never runs and the two arms are identical by"
    warn "construction - grade a config that serves the MTP drafter for anything but a compile confirmation."
  fi

  # the request spec: the prompt (ids), the two-slot plan
  REQ=$("$PYTHON" - "$MAXNEW" "$PROMPT_TOK" "$PROMPT_FILE" <<'PY'
import json, sys
maxnew = int(sys.argv[1])
tok, file = sys.argv[2], sys.argv[3]
def ids(s):
    return [int(t) for t in s.replace(",", " ").split()]
prompt = ids(tok) if tok else ids(open(file).read()) if file else []
if not prompt:
    sys.exit("the prompt has no token ids")
reqs = [{"slot": 0, "max_new": maxnew, "ids": prompt},
        {"slot": 1, "max_new": maxnew, "ids": prompt}]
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

# the engine's stderr goes straight to the log file the manager reads (and the note lines are grepped from):
# an unread PIPE would both hide them and, past its buffer, block the engine on a long run.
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
    env_str="SAGUARO_MTP_VRAM_RESERVE=1 "
  else
    env_str="SAGUARO_MTP_VRAM_RESERVE=0 "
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
  if [ "$arm" = on ]; then env_str="SAGUARO_MTP_VRAM_RESERVE=1"; else env_str="SAGUARO_MTP_VRAM_RESERVE=0"; fi
  printf '   # arm %s (%s)\n' "$arm" "$env_str"
}

show_plan_lines() {   # show_plan_lines ARM LOG - the plan's observable output for one arm
  local arm=$1 log=$2
  [ -f "$log" ] || return 0
  if grep -q "saguaro generate: note:" "$log" 2>/dev/null; then
    echo "  the $arm arm's start notes (the plan's steps):"
    grep "saguaro generate: note:" "$log" | sed 's/^/    /'
  else
    echo "  the $arm arm logged no note lines: the plan ran with no step (the computed reserve is within the"
    echo "  reserve in effect) - or the switch/config kept it out (no --mtp, spec < 2, --repeatable)."
  fi
  grep -m1 "expert cache auto:" "$log" 2>/dev/null | sed 's/^/  the '"$arm"' arm: /'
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
    # the port's unit test (engines/qfn/CMakeLists.txt's header-only no-GPU block, beside vram_policy_test):
    # the reserve formulae and the ladder.  No GPU, but the manager runs it where the build is.
    RE='^mtp_reserve_test$'
    say "test ($BACKEND): mtp_reserve_test in $QFN"
    [ -d "$QFN" ] || die "no qfn sub-build at $QFN (run build mode first, or give BUILD_DIR)"
    listing() { ctest --test-dir "$QFN" -N 2>/dev/null | sed -n 's/^  Test  *#[0-9]*: //p'; }
    reconfigure() {
      # a HIP root build configures the sub-build with tests OFF: no mtp_reserve_test is registered.  Reconfigure
      # the sub-build in place (its cache carries the compiler/arch/ggml settings) with tests ON, and say so.
      say "reconfiguring $QFN with -DSAGUARO_BUILD_TESTS=ON (the root build left tests off)"
      [ "$DRY" = 1 ] && { printf 'nice -n 19 cmake -S %q -B %q -DSAGUARO_BUILD_TESTS=ON\n' "$ROOT/engines/qfn" "$QFN"; return 0; }
      ( cd "$ROOT" && nice -n 19 cmake -S engines/qfn -B "$QFN" -DSAGUARO_BUILD_TESTS=ON ) \
        || die "the sub-build's reconfigure failed"
    }
    NAMES=$(listing)
    if ! printf '%s\n' "$NAMES" | grep -qE "$RE"; then
      if [ "$DRY" = 1 ]; then
        reconfigure
        echo "  (dry: once mtp_reserve_test is registered this mode lists it, builds the target and runs ctest)"
        printf 'nice -n 19 cmake --build %q --target mtp_reserve_test\n' "$QFN"
        printf 'ctest --test-dir %q -R %q --output-on-failure\n' "$QFN" "$RE"
        exit 0
      fi
      reconfigure
      NAMES=$(listing)
      printf '%s\n' "$NAMES" | grep -qE "$RE" || die "the sub-build still does not register mtp_reserve_test"
    fi
    printf '%s\n' "$NAMES" | grep -E "$RE" | sed 's/^/  test: /'
    if [ "$DRY" = 1 ]; then
      printf 'nice -n 19 cmake --build %q --target mtp_reserve_test\n' "$QFN"
      printf 'ctest --test-dir %q -R %q --output-on-failure\n' "$QFN" "$RE"
      exit 0
    fi
    say "building the test target"
    ( cd "$ROOT" && nice -n 19 cmake --build "$QFN" --target mtp_reserve_test ) || die "the test target's build failed"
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
        verdict = "SKIPPED (exit 77: this build does not run the test)"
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
        sys.exit("FAIL: no test passed - the suite ran nothing here")
    sys.exit(f"FAIL: the suite's exit is {rc} - see {sys.argv[1]}")
PY
    ;;
  check|ab)
    kind=$MODE
    say "$kind: the MTP start's reserve plan, SAGUARO_MTP_VRAM_RESERVE=0 (the default start) vs =1 (the computed reserve + ladder)"
    for arm in off on; do
      say "$kind arm: SAGUARO_MTP_VRAM_RESERVE=$([ $arm = on ] && echo 1 || echo 0)"
      if [ "$DRY" = 1 ]; then
        engine_cmd "$arm"
        continue
      fi
      mkdir -p "$OUT"
      printf '%s\n' "$REQ" > "$OUT/${kind}_${arm}.req.json"
      run_driver "$OUT/${kind}_${arm}.req.json" "$OUT/${kind}_${arm}.json" "$arm" \
        || die "the $arm arm's run failed"
      show_plan_lines "$arm" "$OUT/${kind}_${arm}.err"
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
if bad:
    print("  (read the on arm's note lines above: a ladder step that moved the chunk, lowered the slots or")
    print("  dropped the drafter is a legitimate divergence to read, not a silent one)")
if kind == "check":
    if bad:
        sys.exit(f"FAIL: EXACTNESS - {bad} slot(s) differ between the two arms")
    print("EXACTNESS: the plan arm (=1) gives the same greedy tokens as the default start (=0) - the reserve it")
    print("computes changes what the start KEEPS, not the tokens (the expert cache's size changes no output bit;")
    print("a dropped drafter still verifies every emitted token)")
else:
    if bad:
        sys.exit(f"FAIL: EXACTNESS - {bad} slot(s) differ between the two arms")
    print("EXACTNESS: identical tokens (as check)")
    print("SPEED: grade the =1 arm's tok/s and wall time beside =0 above (POS/NEU/NEG into plans/q1/PORT-RESULTS.md).")
    print("On a config with room expect NEU (the reserve shrinks the expert cache; the drafter still drafts).")
    print("The POS evidence this port exists for: a start that FAILED before (\"MTP init: ... out of memory\" /")
    print("\"window graph instantiate: out of memory\") now starts and serves - run the production config that")
    print("used to fail and read the note lines.")
PY
    fi
    ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi