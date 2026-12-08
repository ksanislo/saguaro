#!/usr/bin/env bash
# scratch/port-maya-941-metal/run.sh - the manager's card-window script for port-maya-941-metal
# (PLAN-port-maya-941-metal.md): upstream PR #941's "preserve prompt state on interrupted requests"
# (ported: the server half e93f27e7a, the Metal half 72b4b1b66, the docs ae7d4fd0c).  Two halves:
#
#   the server half (serve/server.py): a cancelled / disconnected request on an engine that can pause
#     (READY ... pause) is stopped with "PAUSE keep" instead of "STOP" (SAGUARO_CANCEL_STOP=1 restores
#     the old STOP), so the engine keeps the conversation and the next turn re-reads none of it.  The
#     wire choice is pinned off-card by tests/test_glm_server_pause.py; what this script grades is the
#     ENGINE side of each wire on real hardware: the same prompt run uninterrupted (ref), then a run
#     cancelled mid-answer with each wire and its follow-up (the prompt + what was written), and the
#     follow-up's tokens / reuse / time.  EXACTNESS = the follow-up writes what the uninterrupted run
#     writes (part + rest == the ref's prefix - bit-identical tokens); SPEED = the follow-up's wall
#     time and reuse figure, PAUSE keep vs STOP.
#   the Metal half (src/metal, maya-metal only): the snapshot target (a prompt ending in the
#     <|assistant|><|think|> pair keeps its state at n-2), the pause_keep flag, and the opt-in SSD
#     slots (SAGUARO_METAL_SLOTS / _SLOT_DIR / _SLOT_MIN / _SLOT_GB, OFF by default - it may hold
#     conversation data; the report's deployment rule keeps it off).  "slots" mode grades that half on
#     the Mac: the four ported tests/metal tests on-target, tools/test_metal_serve.py (the plain-PAUSE
#     protocol on a real engine, unchanged by the port), and an in-process disk save/restore scenario
#     (prompt A, prompt B evicts and saves A, prompt A again restores A from disk: the tokens must be
#     A's and the reuse figure must show the disk restore; the slots-off arm proves the tokens too).
#
# NEVER run this on a worktree box: ab/slots load a model on a card (or, on the Mac, in unified
# memory).  This run tested dry mode only.
#
#   run.sh ab    BIN CONFIG      exactness + speed: ref / PAUSE keep arm / STOP arm, one engine each
#   run.sh slots BIN GGUF        the Mac batch: the four tests/metal tests + test_metal_serve.py +
#                                the in-process slots on/off scenario (maya-metal + a synthetic GGUF)
#   run.sh build                 configure + build maya-metal (+ its tests) into a NEW dir (GGML_DIR, JOBS)
#   run.sh dry   ab BIN CONFIG | dry slots BIN GGUF | dry build
#
#   BIN        the engine binary that speaks the --serve protocol (maya-metal on the Mac; the class's
#              pause-capable engine - GLM / DS4 / MM3 / Hy4 / IK2 - on the CUDA/HIP boxes).  The driver
#              checks READY's words: an engine without "pause" reports N/A and the arm is graded N/A.
#   CONFIG     the production config JSON, READ-ONLY (ab mode).  Its "args" pass through with --serve,
#              --ids and --session-dir dropped (the script drives GEN itself; no production session
#              state); its "env" is NOT applied (production env may point at install paths): pass what
#              a run needs via ENVS.
#   GGUF       slots mode's model (the fixture: data/glm5-synth.gguf; --max-context 256, as
#              tools/test_metal_serve.py uses it)
#   PROMPT_TOK ab mode: the prompt's token ids (commas or whitespace) - a production conversation's
#              works; it must generate at least PAUSE_AFTER tokens before an EOS for the cancel to land
#   GEN        the reference run's max_new (default 32; the follow-up gets GEN - the part's length)
#   PAUSE_AFTER  cancel after this many written tokens (default 8; 1 .. GEN-1)
#   ENVS       extra KEY=VALUE pairs (space-separated) for every engine run
#   TIMEOUT    seconds one engine process may take (default 3600; the STOP arm's full re-read of the
#              follow-up is the slowest run - keep PROMPT_TOK moderate for the speed arm if it must be)
#   GGML_DIR   build mode: a llama.cpp checkout at the pinned commit (empty: fetched)
#   JOBS       build mode's jobs (default nproc)
#   CXX        slots mode's compiler (default c++)
#   PYTHON     python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT        output dir (default: <this script's dir>/out)
#   INSTALL    the install root the config's relative paths resolve against (default: the config's
#              absolute "cwd", else the caller's directory; slots mode runs from the repo root)
#
# host classes (PLAN's 12-07 rule - which the change touches):
#   T4 sm_75 (CUDA):        APPLIES - the server half is host-wide Python, and every pause-capable
#                           engine (GLM/DS4/MM3/Hy4/IK2 all say "pause" in READY) already speaks the
#                           PAUSE keep wire (GLM's pause_snapshot with keep predates the port).  No
#                           build owed (no CUDA source changed): ab with the class's engine binary.
#   RX 9070 XT gfx1201 (HIP): APPLIES - the same, on the HIP engines (no HIP source changed either).
#   P40 sm_61 (CUDA):       APPLIES the same way, if a pause-capable single-P40 config exists.
#   Mac Metal:              APPLIES to BOTH halves - build (maya-metal), ab (maya-metal + a GLM pack),
#                           and slots (the Metal half's own batch).  This is the class the item exists
#                           for (upstream measured it on an M2 Ultra / M2 Max).
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   ab:    EXACTNESS - per arm: "part + rest == ref prefix: yes/no" (the follow-up's tokens are the
#          uninterrupted run's: bit-identical) + the cancel's finish + the reuse figures; SPEED - the
#          follow-up's wall time and reuse per arm (PAUSE keep vs STOP): the keep arm's follow-up reads
#          the kept state (reuse > 0, no re-read), the STOP arm's re-reads (upstream: 60,312/60,313
#          tokens reused vs ~103k reread; KL=0 at 1,415/12,015 - the token identity here is the
#          repo's own gate's shape, tools/test_metal_serve.py's).
#   slots: the four tests' PASS lines + test_metal_serve.py's PASS; the scenario's "A == A2: yes" in
#          both arms (slots on: exact across the disk restore; off: the slots change no tokens), and
#          the reuse figures (the on arm's A2 > 0 is the disk restore - 0 would mean it silently fell
#          back to a reread; the off arm's A2 = 0: nothing kept).
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; the engine runs one-shot
# (the driver's own child processes, QUIT at the end); never touches the production install, never kills
# a process that is not its own child.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh ab    BIN CONFIG   exactness + speed: ref / PAUSE keep / STOP arms, one engine each
       run.sh slots BIN GGUF     the Mac batch: tests/metal + test_metal_serve.py + the slots scenario
       run.sh build              configure + build maya-metal (+ tests) into a NEW dir (GGML_DIR, JOBS)
       run.sh dry   ab BIN CONFIG | dry slots BIN GGUF | dry build
                                 print every command; run nothing
  the arguments and every knob (PROMPT_TOK, GEN, PAUSE_AFTER, ENVS, TIMEOUT, GGML_DIR, JOBS, CXX,
  PYTHON, OUT, INSTALL): read the header of this file.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in ab|slots|build|dry) shift ;; *) usage; exit 1 ;; esac

GEN=${GEN:-32}
PAUSE_AFTER=${PAUSE_AFTER:-8}
PROMPT_TOK=${PROMPT_TOK:-}
ENVS=${ENVS:-}
TIMEOUT=${TIMEOUT:-3600}
GGML_DIR=${GGML_DIR:-}
JOBS=${JOBS:-$(nproc)}
CXX=${CXX:-c++}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
if [ -x "$PYTHON" ]; then :; else PYTHON=python3; fi
command -v "$PYTHON" >/dev/null 2>&1 || die "no python interpreter (tried $PYTHON and python3)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
OUT=${OUT:-$HERE/out}
INSTALL=${INSTALL:-}

abs() { "$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

BIN= CONFIG= GGUF= DRYMODE=
case "$MODE" in
  build)
    : ;;
  dry)
    DRYMODE=${1:-ab}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
        ;;
      ab|slots)
        [ $# -eq 3 ] || { usage; exit 1; }
        shift
        BIN=${1:-}
        [[ -n $BIN ]] || { usage; exit 1; }
        if [ "$DRYMODE" = ab ]; then
          CONFIG=${2:-}
          [[ -n $CONFIG ]] || { usage; exit 1; }
        else
          GGUF=${2:-}
          [[ -n $GGUF ]] || { usage; exit 1; }
        fi
        ;;
      *) usage; exit 1 ;;
    esac
    DRY=1
    MODE=$DRYMODE
    ;;
  *)
    case "$MODE" in
      ab)    [ $# -eq 2 ] || { usage; exit 1; }; BIN=${1:-}; CONFIG=${2:-}
             [[ -n $BIN && -n $CONFIG ]] || { usage; exit 1; } ;;
      slots) [ $# -eq 2 ] || { usage; exit 1; }; BIN=${1:-}; GGUF=${2:-}
             [[ -n $BIN && -n $GGUF ]] || { usage; exit 1; } ;;
    esac
    ;;
esac

[[ $GEN =~ ^[0-9]+$ ]] && [ "$GEN" -ge 2 ] || die "GEN must be 2 or more (got '$GEN')"
[[ $PAUSE_AFTER =~ ^[0-9]+$ ]] && [ "$PAUSE_AFTER" -ge 1 ] && [ "$PAUSE_AFTER" -lt "$GEN" ] \
  || die "PAUSE_AFTER must be 1 .. GEN-1 (got '$PAUSE_AFTER', GEN $GEN)"
[[ $JOBS =~ ^[0-9]+$ ]] && [ "$JOBS" -ge 1 ] || die "JOBS must be a positive integer (got '$JOBS')"
[[ $TIMEOUT =~ ^[0-9]+$ ]] && [ "$TIMEOUT" -ge 1 ] || die "TIMEOUT must be a positive integer (got '$TIMEOUT')"

OUT=$(abs "$OUT")
[ "$MODE" = build ] || BIN=$(abs "$BIN")
[ "$MODE" = slots ] && GGUF=$(abs "$GGUF")

# ---- the config (ab): read-only; its args filtered, its install resolved ------------------------------------------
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

  # what the script replaces or drops; everything else in the config's args passes through unchanged
  CFG_ARGS_OUT=$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
args = list(cfg.get("args") or [])
DROP_VALUE = {"--ids", "--session-dir", "--expert-profile-save", "--expert-profile-save-every"}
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
else
  CFG_ARGS=()
fi

ENVS_ARR=()
if [ -n "$ENVS" ]; then
  read -r -a ENVS_ARR <<< "$ENVS"
fi

# ---- the drivers (written only outside dry mode; dry prints the commands and writes nothing) ----------------------
write_drivers() {
  cat > "$OUT/driver_941.py" <<'PY'
# the port-maya-941-metal card driver: BIN --serve <args...> driven as serve/server.py drives it, one
# arm per process.  P941_MODE=ref: one full run.  P941_MODE=arm: a run cancelled mid-answer with
# P941_WIRE ("PAUSE keep" or "STOP") after P941_PAUSE tokens, then the follow-up (the prompt + what
# was written) - the two the server's cancel path now chooses between (SAGUARO_CANCEL_STOP unset:
# PAUSE keep; =1: the old STOP).  Prints the tokens' counts, the DONE fields and the wall times; with
# P941_REFFILE, compares part + rest against the ref's prefix.  No GPU knowledge: the protocol is the
# engines' (the same one tools/test_metal_serve.py speaks).
import os
import signal
import subprocess
import sys
import time

argv = sys.argv[1:]
if len(argv) < 2 or argv[1] != "--serve":
    print("driver: BIN --serve <args...>")
    sys.exit(1)
mode = os.environ.get("P941_MODE", "ref")
wire = os.environ.get("P941_WIRE", "PAUSE keep")
prompt = [int(x) for x in os.environ.get("P941_PROMPT", "").replace(",", " ").split()]
gen = int(os.environ.get("P941_GEN", "32"))
pause_after = int(os.environ.get("P941_PAUSE", "8"))
tag = os.environ.get("P941_TAG", mode)
reffile = os.environ.get("P941_REFFILE", "")
timeout = int(os.environ.get("P941_TIMEOUT", "3600"))
if not prompt:
    print("driver: P941_PROMPT is empty")
    sys.exit(1)

def onalrm(*_):
    print(f"{tag}: TIMEOUT after {timeout} s")
    os._exit(2)

signal.signal(signal.SIGALRM, onalrm)
signal.alarm(timeout)

p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     text=True, bufsize=1)
flags = []
for line in p.stdout:
    if line.startswith("READY"):
        flags = line.split()[2:]
        break
if not flags:
    print(f"{tag}: the engine exited before READY")
    sys.exit(3)
if "pause" not in flags:
    print(f"{tag}: N/A - the engine's READY says {' '.join(flags)}: no pause, the cancel wire does not apply")
    sys.exit(0)
if any(f.startswith("multi=") and f[6:].isdigit() and int(f[6:]) > 1 for f in flags):
    print(f"{tag}: WARN the engine announces multi: the driver speaks solo (GEN without rid)")

def gen_once(max_new, ids, wire_after=0):
    p.stdin.write(f"GEN {max_new} {','.join(map(str, ids))}\n")
    p.stdin.flush()
    toks = []
    t0 = time.monotonic()
    for line in p.stdout:
        if line.startswith("T "):
            toks.append(int(line.split()[-1]))
            if wire_after and len(toks) == wire_after:
                p.stdin.write(wire + "\n")
                p.stdin.flush()
        elif line.startswith("DONE"):
            return toks, line.split(), time.monotonic() - t0
        elif line.startswith("ERR"):
            print(f"{tag}: ERR {line.strip()}")
            sys.exit(4)
        # PP / STAT / RHB / NOTE / RESUME / INFO / VRAM / LP lines: not this arm's business
    print(f"{tag}: the engine exited mid-request")
    sys.exit(5)

def done_field(fields, i):
    return fields[i] if len(fields) > i else "?"

rc = 0
if mode == "ref":
    ref, done, wall = gen_once(gen, prompt)
    print(f"ref: {len(ref)} tokens, finish {done_field(done, 5)}, {wall:.2f} s")
    if reffile:
        with open(reffile, "w") as f:
            f.write(",".join(map(str, ref)))
else:
    part, done1, wall1 = gen_once(gen, prompt, pause_after)
    finish1 = done_field(done1, 5)
    if finish1 != "cancel":
        print(f"{tag}: CANCEL-MISSED - the run finished ({finish1}) before the wire landed: "
              f"the prompt generated {len(part)} token(s) of {gen}; pick a prompt that runs longer")
        rc = 6
    else:
        follow = prompt + part
        rest, done2, wall2 = gen_once(max(1, gen - len(part)), follow)
        reuse = done_field(done2, 8)
        print(f"{tag}: part {len(part)} (cancel, {wall1:.2f} s); follow-up {len(rest)} tokens, "
              f"reuse {reuse}, {wall2:.2f} s")
        if reffile and os.path.exists(reffile):
            with open(reffile) as f:
                ref = [int(x) for x in f.read().split(",") if x]
            n = len(part) + len(rest)
            same = ref[:n] == part + rest
            print(f"{tag}: part + rest == ref prefix ({n} tokens): {'yes' if same else 'NO'}")
            if not same:
                rc = 7
p.stdin.write("QUIT\n")
p.stdin.flush()
try:
    p.wait(timeout=60)
except subprocess.TimeoutExpired:
    p.terminate()
signal.alarm(0)
sys.exit(rc)
PY

  cat > "$OUT/slots_driver.py" <<'PY'
# the port-maya-941-metal slots scenario, one engine process, three requests: A (whose snapshot is
# saved to the slots when B arrives), B (evicts A's state and saves it), A again (restored from disk):
# the tokens must be A's, and A2's reuse figure must show the disk restore.  P941_TAG names the arm;
# the arm's SAGUARO_METAL_SLOT* env is the caller's (the script sets it for the on arm, leaves it
# unset for the off one).  P941_OUTFILE gets the two A runs' tokens for the caller's comparison.
import os
import signal
import subprocess
import sys

argv = sys.argv[1:]
tag = os.environ.get("P941_TAG", "slots")
timeout = int(os.environ.get("P941_TIMEOUT", "3600"))
outfile = os.environ.get("P941_OUTFILE", "")
A = list(range(1, 41))
B = list(range(50, 90))

def onalrm(*_):
    print(f"{tag}: TIMEOUT after {timeout} s")
    os._exit(2)

signal.signal(signal.SIGALRM, onalrm)
signal.alarm(timeout)

p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     text=True, bufsize=1)
for line in p.stdout:
    if line.startswith("READY"):
        break
else:
    print(f"{tag}: the engine exited before READY")
    sys.exit(3)

def gen(ids, max_new=4):
    p.stdin.write(f"GEN {max_new} {','.join(map(str, ids))}\n")
    p.stdin.flush()
    toks = []
    for line in p.stdout:
        if line.startswith("T "):
            toks.append(int(line.split()[-1]))
        elif line.startswith("DONE"):
            f = line.split()
            return toks, (f[8] if len(f) > 8 else "?")
        elif line.startswith("ERR"):
            print(f"{tag}: ERR {line.strip()}")
            sys.exit(4)
    print(f"{tag}: the engine exited mid-request")
    sys.exit(5)

ta, ra = gen(A)
tb, rb = gen(B)
ta2, ra2 = gen(A)
print(f"{tag}: A {len(ta)} tokens (reuse {ra}); B {len(tb)} (reuse {rb}); A2 {len(ta2)} (reuse {ra2})")
print(f"{tag}: A == A2: {'yes' if ta == ta2 else 'NO'}")
if outfile:
    with open(outfile, "w") as f:
        f.write(",".join(map(str, ta)) + "\n")
        f.write(",".join(map(str, ta2)) + "\n")
p.stdin.write("QUIT\n")
p.stdin.flush()
try:
    p.wait(timeout=60)
except subprocess.TimeoutExpired:
    p.terminate()
signal.alarm(0)
sys.exit(0 if ta == ta2 else 7)
PY
}

# ---- ab: the cancel wire's exactness + speed on this class's engine ------------------------------------------------
run_arm() {   # run_arm TAG MODE WIRE REFFILE
  local t=$1 m=$2 w=$3 rf=$4
  local envs=(P941_MODE="$m" P941_TAG="$t" P941_GEN="$GEN" P941_PAUSE="$PAUSE_AFTER"
              P941_PROMPT="$PROMPT_TOK" P941_TIMEOUT="$TIMEOUT")
  [ -n "$w" ] && envs+=(P941_WIRE="$w")
  [ -n "$rf" ] && envs+=(P941_REFFILE="$rf")
  [ ${#ENVS_ARR[@]} -gt 0 ] && envs+=("${ENVS_ARR[@]}")
  if [ "$DRY" = 1 ]; then
    printf 'ENVS:%s\n' "${envs[*]}"
    printf '%s %q %q --serve' "$PYTHON" "$OUT/driver_941.py" "$BIN"
    local a
    for a in ${CFG_ARGS[@]+"${CFG_ARGS[@]}"}; do printf ' %q' "$a"; done
    printf '\n'
    return 0
  fi
  ( cd "$INSTALL" && env "${envs[@]}" "$PYTHON" "$OUT/driver_941.py" "$BIN" --serve \
      ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} ) 2>&1 | tee "$OUT/arm_$t.log"
  return "${PIPESTATUS[0]}"
}

case "$MODE" in
  build)
    say "build (maya-metal + its tests, Release) into $OUT/build-metal"
    build_args=(-S "$ROOT" -B "$OUT/build-metal" -DMAYA_ENABLE_METAL=ON -DMAYA_METAL_TESTS=ON
                -DCMAKE_BUILD_TYPE=Release)
    [ -n "$GGML_DIR" ] && build_args+=(-DMAYA_GGML_DIR="$GGML_DIR")
    if [ "$DRY" = 1 ]; then
      printf 'cmake'
      printf ' %q' "${build_args[@]}"
      printf '\n'
      printf 'nice -n 19 cmake --build %q --target maya-metal -j %d\n' "$OUT/build-metal" "$JOBS"
    else
      [ -e "$OUT/build-metal" ] && die "$OUT/build-metal exists - build into a NEW dir (rm it or set OUT)"
      nice -n 19 cmake "${build_args[@]}" || die "cmake configure failed"
      nice -n 19 cmake --build "$OUT/build-metal" --target maya-metal -j "$JOBS" || die "build failed"
      echo "built: $OUT/build-metal/maya-metal"
    fi
    ;;
  ab)
    [ -n "$PROMPT_TOK" ] || die "ab needs PROMPT_TOK (the prompt's token ids)"
    if [ "$DRY" = 1 ]; then
      say "dry ab: $BIN (config $CONFIG); the drivers are embedded in this script, nothing written"
    else
      mkdir -p "$OUT"
      write_drivers
    fi
    say "ab: exactness + speed, $BIN"
    AB_RC=0
    run_arm ref ref "" "$OUT/ref_tokens.txt" || AB_RC=1
    say "ab arm: PAUSE keep (what the server's cancel path sends now)"
    run_arm on arm "PAUSE keep" "$OUT/ref_tokens.txt" || AB_RC=1
    say "ab arm: STOP (what SAGUARO_CANCEL_STOP=1 restores)"
    run_arm off arm "STOP" "$OUT/ref_tokens.txt" || AB_RC=1
    if [ "$DRY" = 1 ]; then
      echo "dry: the commands above; nothing run"
      exit 0
    fi
    say "ab summary (grade POS/NEU/NEG: exactness first, then the follow-up's speed on vs off)"
    cat "$OUT"/arm_*.log
    echo "  EXACTNESS: the 'part + rest == ref prefix: yes' lines (both arms; a NO is a broken keep)"
    echo "  SPEED:     the 'follow-up ... reuse N, T s' lines - PAUSE keep (on) vs STOP (off)"
    exit $AB_RC
    ;;
  slots)
    [ -f "$GGUF" ] || die "no GGUF at $GGUF"
    if [ "$DRY" != 1 ]; then
      mkdir -p "$OUT"
      write_drivers
    fi
    rc_all=0
    say "slots: the four ported tests/metal tests, compiled here ($CXX -std=c++20 -Wall -Wextra)"
    for t in slot_state_test slot_index_test slot_metal_test prefix_test; do
      extra=()
      [ "$t" = prefix_test ] && extra=(-DTEST_METAL_SLOTS -pthread)
      if [ "$DRY" = 1 ]; then
        printf '%s -std=c++20 -Wall -Wextra -O1 -I src/metal -DMAYA_VERSION="card"' "$CXX"
        for dry_x in ${extra[@]+"${extra[@]}"}; do printf ' %q' "$dry_x"; done
        printf ' %q -o %q\n' "tests/metal/$t.cpp" "$OUT/$t"
        printf '( cd %q && nice -n 19 %q )   # PASS expected\n' "$ROOT" "$OUT/$t"
        continue
      fi
      ( cd "$ROOT" && nice -n 19 "$CXX" -std=c++20 -Wall -Wextra -O1 -I src/metal \
          -DMAYA_VERSION='"card"' "${extra[@]}" "tests/metal/$t.cpp" -o "$OUT/$t" ) \
        || { warn "$t did not compile"; rc_all=1; continue; }
      if ( cd "$ROOT" && nice -n 19 "$OUT/$t" > "$OUT/$t.log" 2>&1 ); then
        echo "$t: PASS"
      else
        warn "$t: FAIL (rc $?; $OUT/$t.log)"; rc_all=1
      fi
    done
    say "slots: tools/test_metal_serve.py (the plain-PAUSE protocol on the real engine - unchanged by the port)"
    if [ "$DRY" = 1 ]; then
      printf '( cd %q && nice -n 19 %q tools/test_metal_serve.py %q %q )   # PASS expected\n' \
        "$ROOT" "$PYTHON" "$BIN" "$GGUF"
    elif ( cd "$ROOT" && nice -n 19 "$PYTHON" tools/test_metal_serve.py "$BIN" "$GGUF" ); then
      echo "test_metal_serve: PASS"
    else
      warn "test_metal_serve: FAIL (rc $?)"; rc_all=1
    fi
    say "slots: the in-process disk save/restore scenario (maya-metal, $GGUF, --max-context 256)"
    slot_dir="$OUT/slot-dir-DRY"
    [ "$DRY" != 1 ] && slot_dir=$(mktemp -d "$OUT/slot-dir-XXXXXX")
    for arm in on off; do
      envs=(P941_TAG="$arm" P941_TIMEOUT="$TIMEOUT" P941_OUTFILE="$OUT/slots_$arm.txt")
      if [ "$arm" = on ]; then
        envs+=(SAGUARO_METAL_SLOTS=2 SAGUARO_METAL_SLOT_MIN=1 SAGUARO_METAL_SLOT_DIR="$slot_dir"
               SAGUARO_METAL_SLOT_GB=1)
      fi
      [ ${#ENVS_ARR[@]} -gt 0 ] && envs+=("${ENVS_ARR[@]}")
      if [ "$DRY" = 1 ]; then
        printf '( cd %q && env' "$ROOT"
        for dry_e in "${envs[@]}"; do printf ' %q' "$dry_e"; done
        printf ' %q %q %q --serve --gguf %q --max-context 256 )   # PASS = "A == A2: yes", A2 reuse > 0 (on arm)\n' \
          "$PYTHON" "$OUT/slots_driver.py" "$BIN" "$GGUF"
        continue
      fi
      say "slots scenario: SAGUARO_METAL_SLOTS=$([ $arm = on ] && echo 2 || echo unset)"
      ( cd "$ROOT" && env "${envs[@]}" "$PYTHON" "$OUT/slots_driver.py" "$BIN" --serve --gguf "$GGUF" \
          --max-context 256 ) 2>&1 | tee "$OUT/arm_slots_$arm.log"
      [ "${PIPESTATUS[0]}" -eq 0 ] || { warn "the $arm arm failed (rc ${PIPESTATUS[0]})"; rc_all=1; }
    done
    if [ "$DRY" = 1 ]; then
      echo "dry: the commands above; nothing run"
      exit 0
    fi
    say "slots summary (grade POS/NEU/NEG)"
    cat "$OUT"/arm_slots_*.log 2>/dev/null || true
    echo "  EXACTNESS: 'A == A2: yes' in both arms (on: exact across the disk restore; off: the slots"
    echo "             change no tokens); the on arm's A2 reuse > 0 is the disk restore (0 = a silent"
    echo "             fallback to a reread - grade it so); the four tests' PASS lines + test_metal_serve"
    echo "             'PASS' are the port's own gates on-target"
    exit $rc_all
    ;;
esac