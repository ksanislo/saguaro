#!/usr/bin/env bash
# scratch/port-poly-hip-gdn-scan/run.sh - the manager's card-window script for port-poly-hip-gdn-scan
# (PLAN-port-poly-hip-gdn-scan.md): PolyStrata PR 558 (REPORT-up-poly-1207 top-10 item 5, closed unmerged,
# commit 5602b928c on base c297bf19c): the HIP prompt GDN state scan two columns a wave, 8 a block
# (gdn_state_multi_kernel<4, 2>), bitwise the same, STRATA_GDN_PAIR on by default (=0: the one-column
# gdn_state_reg_kernel).  Their scan 770.7 -> 389.9 ms and +1.8% prompt on an RX 5700 XT, same MD5.
#
# The task ported NO code: the audit found the optimization ALREADY HERE in this tree's own shape, and
# armed by default on both AMD classes.  Our prompt GDN path is prefill.cpp:4322 -> gdn_recurrence ->
# the Aurora S23 quad family (engines/qfn/src/prefill/kernels.cu, #if defined(__HIPCC__) :1238-1979),
# not upstream's gdn_state_reg_kernel (no landing site: no such kernel, no fused qkv-buffer interface,
# a different state layout - (i, head, col) col-fastest vs their (head, row, col)).  The two-columns-
# a-wave move itself is gdn_rec_quad2c_kernel (kernels.cu:1494, SAGUARO_GDN_PP=2, a4c30dc5c 2026-10-04,
# two months BEFORE the PR's commit: "Per column the same arithmetic in the same order (the same bits as
# gdn_rec_quad_kernel)"; one 16K chunk-layer 25.4 -> 16.9 ms bitwise, 64K prompt 1232.4 -> 1267.6 tok/s,
# ids identical at 8K and 64K).  It is on by default where it matters: arch_defaults.cpp's gfx1151 table
# (9708b549a) and gfx12/gfx1200/gfx1201 - the RX 9070 XT's family - table (dd106e7de + 7609cc18a,
# "Reported exact (identical answers) on an R9700 in #1478 and re-checked bitwise here", +0.8/+1.6/+1.8%
# prompt at 4K/16K/32K on an R9700) both carry SAGUARO_GDN_HEAD=1 + SAGUARO_GDN_PP=2.  The repo's exact
# bit-identity test is tests/hip/gdn_rec_head.cpp (e58d7fc84): variants {3, 1, 4, 5} - 5 being quad2c -
# against variant 0, y16 + final state bitwise, over eight chunk lengths from a nonzero state.
# So this script CONFIRMS the audit on hardware instead of grading a new switch:
#   test  mode: the repo's own bitwise gate (hip_gdn_rec_head) on the card,
#   ab    mode: the engine's greedy tokens PP=2 vs PP=0 identical (the PR's own "same MD5" gate, at
#               engine level) + prompt tok/s on vs off, and
#   defaults probe (inside ab): the card's own startup line, proving the feature is default-armed here.
# Base: saguaro/dev (no task commits touch code).  ONE engine build serves both arms: the switch is the
# engine's existing SAGUARO_GDN_PP env, set explicitly per arm (on: HEAD=1 PP=2 = the default shape;
# off: HEAD=1 PP=0 = the one-column quad kernel).
#
# NEVER run this on a worktree box: test/ab load a model on a card (build compiles only).  This run
# exercised dry + the error paths + the ab driver against a fake engine, no GPU.
#
#   run.sh test [BUILD]            the repo's own bit-for-bit gate: ctest -R ^hip_gdn_rec_head$ from
#                                  BUILD (default $OUT/build-hip; build mode makes it).  EXACTNESS:
#                                  variants 3/1/4/5 (4 = the register-fixed one-column kernel, 5 =
#                                  gdn_rec_quad2c_kernel, two columns a lane) vs 0 (the column-split
#                                  kernel): y16 + final state bitwise, T in {1,7,8,9,17,100,2048,2051}.
#                                  SPEED: the test's own timing lines (variant 0 vs 1, us per token at
#                                  T >= 2048).  Needs the card.  No model, no config.
#   run.sh build                   configure engines/qfn into a NEW dir ($OUT/build-hip) with
#                                  -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_ENABLE_HIP=ON
#                                  -DCMAKE_HIP_ARCHITECTURES=$ARCH (default gfx1201) under nice -n 19
#                                  and build hip_gdn_rec_head - the compile gate.  No GPU used, no model.
#   run.sh ab    BIN CONFIG        engine-level exactness + speed, REPEATS (default 2) with the arms
#                                  ALTERNATING (on: SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=2; off: HEAD=1
#                                  PP=0), one engine start each on the card's config (its args kept -
#                                  the arms differ in the switch and nothing else; --ids/--tokens/
#                                  --tokens-file/--session-dir/--prompt-cache* dropped, the script
#                                  supplies --serve --gpus --prompt-cache 0 and a fresh per-run
#                                  --session-dir under OUT so every run reads the whole prompt from
#                                  token 0; the config's "env" is NOT applied - production env may
#                                  point at install paths: pass what a run needs via ENVS), one greedy
#                                  GEN (temperature=0) of PROMPT_TOK at MAXNEW; the tokens must be
#                                  identical across every run of both arms (exit 2 on any difference -
#                                  the two kernels are bitwise the same, so the served tokens cannot
#                                  move), and each run prints prompt tok/s (DONE's prompt_tokens over
#                                  prompt_ms), the last PP line's fresh-read rate and decode tok/s.
#                                  A defaults probe runs first: one engine start with NO arm env, the
#                                  startup line read, the child stopped (the line prints at arg-parse
#                                  time, generate.cpp:3599, before any device query or model load) -
#                                  it must carry GDN_HEAD + GDN_PP on gfx1151/gfx12 (the audit's
#                                  "on by default" claim, confirmed on this card).
#   run.sh dry   test|build|ab [args]   print every command; run nothing
#
#   BIN       the saguaro-qfn engine binary built from this branch (e.g. tools/build.py into a fresh
#             dir, --backend hip; <dir>/qfn/saguaro-qfn).  ab does not build the engine.
#   CONFIG    the production config JSON, READ-ONLY (its "args" filtered as above).
#   PROMPT_TOK / PROMPT_FILE   the prompt's token ids (commas or whitespace, or one line of ids in the
#                              file).  ab needs it; a long prompt is where the scan shows (upstream
#                                  measured at 6,000 tokens, this tree at 16K/64K; the script warns
#                                  below 1024 - the GDN scan's share of a short prompt is small).
#   MAXNEW    ab: tokens per request (default 32)
#   REPEATS   ab: runs per arm, alternating (default 2)
#   GPUS      the engine's --gpus (default 0: the one card)
#   READY_TIMEOUT / REQ_TIMEOUT  seconds: the engine's READY line (default 900) / a request's DONE
#             (default 300); PROBE_TIMEOUT: the defaults probe's startup line (default 120)
#   ARCH      build mode: HIP arch (default gfx1201)
#   JOBS      build jobs (default nproc)
#   ENVS      extra KEY=VALUE pairs (space-separated) for every engine run (probe included)
#   PYTHON    python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT       output dir (default: <this script's dir>/out)
#   INSTALL   the install root the config's relative paths resolve against (default: the config's
#             absolute "cwd", else the caller's directory)
#
# host classes (PLAN's 12-07 rule - which the change touches; the audit changes none, and the feature it
# audits is the engine's existing SAGUARO_GDN_PP=2 kernel, HIP-only):
#   T4 sm_75 (CUDA):        NOT APPLICABLE - the quad family (quad, quad_pp, quad2c) is
#                           #if defined(__HIPCC__) (kernels.cu:1238-1979); a CUDA build never compiles
#                           it and SAGUARO_GDN_HEAD/PP do nothing there (variant 1 falls through to
#                           gdn_rec_cols_pipe_kernel).  Nothing to grade.
#   RX 9070 XT gfx1201 (HIP): APPLIES - the only AMD class, and the feature is on by default there
#                           (arch_defaults.cpp's gfx12 table).  build + test + ab (PROBE confirms the
#                           default; ab grades on vs off).
#   P40 sm_61 (CUDA):       NOT APPLICABLE - same reason as T4 (a CUDA build).
#   Mac Metal:              NOT APPLICABLE - PR 558 is HIP-only ("Limits: HIP only"); the Metal prompt
#                           GDN (engines/qfn/metal/kernels/gdn_prompt.metal) is separate source, and
#                           this item does not touch it.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   test: EXACTNESS - the repo's gate: variant 5 (the two-column kernel) and its siblings bitwise
#         equal to variant 0 (y16 + final state) over the eight lengths; FAIL = exit 2.
#         SPEED on vs off - the test's timing lines (variant 0 vs 1, us per token at T >= 2048).
#   ab:   EXACTNESS - every run's greedy tokens identical across both arms (exit 2 falsifies the
#         bit-identity claim; the PR's own gate was "the same MD5 in all four runs").
#         SPEED on vs off - prompt tok/s per arm from the DONE lines (the scan is prompt-only), the
#         fresh-read rate from the last PP line, decode tok/s as a sanity line; plus the probe's
#         default-armed confirmation.  Upstream's figures to grade against: scan 2x (770.7 -> 389.9
#         ms), prompt +1.8%; this tree's: 16K chunk-layer 25.4 -> 16.9 ms, 64K prompt +2.9% (gfx1151),
#         +0.8/+1.6/+1.8% at 4K/16K/32K (R9700, gfx12).
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; the engine runs under
# --serve as this script's child (never touches the production install, never kills a process that is
# not its own - the probe stops its own child right after the startup line).
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh test [BUILD]            the repo's bit-for-bit gate (hip_gdn_rec_head) in BUILD
       run.sh build                   configure engines/qfn (HIP, tests on) + build hip_gdn_rec_head
       run.sh ab    BIN CONFIG        exactness + speed: SAGUARO_GDN_PP=2 vs 0, tokens identical
       run.sh dry   test|build|ab [args]   print every command; run nothing
    the arguments and every knob (PROMPT_TOK, PROMPT_FILE, MAXNEW, REPEATS, GPUS, READY_TIMEOUT,
    REQ_TIMEOUT, PROBE_TIMEOUT, ARCH, JOBS, ENVS, PYTHON, OUT, INSTALL): read the file's header.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in test|build|ab|dry) shift ;; *) usage; exit 1 ;; esac

MAXNEW=${MAXNEW:-32}
REPEATS=${REPEATS:-2}
PROMPT_TOK=${PROMPT_TOK:-}
PROMPT_FILE=${PROMPT_FILE:-}
GPUS=${GPUS:-0}
READY_TIMEOUT=${READY_TIMEOUT:-900}
REQ_TIMEOUT=${REQ_TIMEOUT:-300}
PROBE_TIMEOUT=${PROBE_TIMEOUT:-120}
ARCH=${ARCH:-gfx1201}
JOBS=${JOBS:-$(nproc)}
ENVS=${ENVS:-}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
if [ -x "$PYTHON" ]; then :; else PYTHON=python3; fi
command -v "$PYTHON" >/dev/null 2>&1 || die "no python interpreter (tried $PYTHON and python3)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
QFN="$ROOT/engines/qfn"
OUT=${OUT:-$HERE/out}
INSTALL=${INSTALL:-}

abs() { "$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

BUILD= BIN= CONFIG= DRYMODE=
case "$MODE" in
  build)
    : ;;
  test)
    BUILD=${1:-}
    [ $# -le 1 ] || { usage; exit 1; }
    ;;
  dry)
    DRYMODE=${1:-ab}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
        ;;
      test)
        [ $# -le 2 ] || { usage; exit 1; }
        BUILD=${2:-}
        ;;
      ab)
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
[[ $REPEATS =~ ^[0-9]+$ ]] && [ "$REPEATS" -ge 1 ] || die "REPEATS must be a positive integer (got '$REPEATS')"
[[ $READY_TIMEOUT =~ ^[0-9]+$ ]] && [ "$READY_TIMEOUT" -ge 1 ] || die "READY_TIMEOUT must be positive"
[[ $REQ_TIMEOUT =~ ^[0-9]+$ ]] && [ "$REQ_TIMEOUT" -ge 1 ] || die "REQ_TIMEOUT must be positive"
[[ $PROBE_TIMEOUT =~ ^[0-9]+$ ]] && [ "$PROBE_TIMEOUT" -ge 1 ] || die "PROBE_TIMEOUT must be positive"
[ -n "$ARCH" ] || die "ARCH must not be empty (build mode: a HIP arch, e.g. gfx1201)"
if [ "$MODE" = ab ]; then
  if [ -n "$PROMPT_TOK" ] && [ -n "$PROMPT_FILE" ]; then
    die "give PROMPT_TOK or PROMPT_FILE, not both"
  fi
  if [ -z "$PROMPT_TOK" ] && [ -z "$PROMPT_FILE" ]; then
    die "ab needs PROMPT_TOK or PROMPT_FILE (the prompt's token ids)"
  fi
fi

OUT=$(abs "$OUT")
case "$OUT" in ""|.|..) die "OUT wants a dedicated folder, not '$OUT'" ;; esac

# ---- the config: read-only; its args filtered, the request built (ab) -------------------------------------------------
if [ "$MODE" = ab ]; then
  BIN=$(abs "$BIN")
  CONFIG=$(abs "$CONFIG")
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

  # the engine's args: the config's, minus what this script replaces or what writes outside OUT / injects a
  # prompt, plus --serve --gpus and the measurement's own checkpoint policy (fresh read per run)
  RUN_ARGS_JSON=$("$PYTHON" - "$CONFIG" "$GPUS" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
gpus = sys.argv[2]
args = list(cfg.get("args") or [])
DROP_VALUE = {"--ids", "--tokens", "--tokens-file", "--session-dir",
              "--prompt-cache", "--prompt-cache-every", "--prompt-cache-root"}
DROP_FLAG = {"--serve", "--greedy"}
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
kept += ["--gpus", gpus, "--prompt-cache", "0"]   # 0: every request reads its whole prompt again (the
                                                  # measurement's own policy: no checkpoint reuse)
print(json.dumps(kept))
PY
  ) || die "could not filter the config's args"
  BASE_ARGS_JSON=$RUN_ARGS_JSON

  # warn about an env that would keep the arms off the quad kernels (they would measure the wrong thing)
  "$PYTHON" - "$CONFIG" $ENVS <<'PY' || true
import sys
cfg_env = {}
try:
    import json
    cfg_env = json.load(open(sys.argv[1], encoding="utf-8")).get("env") or {}
except Exception:
    pass
for kv in sys.argv[2:]:
    k, _, v = kv.partition("=")
    if k:
        cfg_env[k] = v
for k, why in (
    ("SAGUARO_GDN_CHUNKED", "the chunked WMMA recurrence (other bits) takes the prompt instead of the quad kernels"),
    ("SAGUARO_GDN_REC_HEADS", "the serial one-block-per-head kernel takes the prompt instead of the quad kernels"),
):
    v = str(cfg_env.get(k, ""))
    if v not in ("", "0"):
        print(f"WARN: {k}={v} is set (config env or ENVS) - {why}; the arms would not measure quad2c")
PY

  # the request: the prompt's ids, one greedy GEN per run
  REQ=$("$PYTHON" - "$MAXNEW" "$PROMPT_TOK" "$PROMPT_FILE" <<'PY'
import json, sys
maxnew = int(sys.argv[1])
tok, file = sys.argv[2], sys.argv[3]
def ids(s):
    return [int(t) for t in s.replace(",", " ").split()]
prompt = ids(tok) if tok else ids(open(file).read()) if file else []
if not prompt:
    sys.exit("the prompt has no token ids")
if len(prompt) < 1024:
    print(f"NOTE: the prompt is {len(prompt)} tokens - under 1024 the GDN scan is a small share of the "
          "read; upstream measured at 6,000 and this tree at 16K/64K", file=sys.stderr)
print(json.dumps({"max_new": maxnew, "ids": prompt}))
PY
  ) || die "could not build the request spec"
fi

# ---- the probe: the card's own arch-defaults startup line (ab) ---------------------------------------------------------
probe_py() {
  "$PYTHON" - "$BIN" "$PROBE_TIMEOUT" "$1" <<'PY'
import os, signal, subprocess, sys, time
bin_path, timeout, errlog = sys.argv[1], float(sys.argv[2]), sys.argv[3]
args = __import__("json").loads(os.environ["QFN_RUN_ARGS"])
env = dict(os.environ)
for kv in os.environ.get("QFN_RUN_ENVS", "").split():
    k, _, v = kv.partition("=")
    if k:
        env[k] = v
# the probe's own env: NO arm switches - the engine's arch defaults decide, and the line says which
for k in ("SAGUARO_GDN_HEAD", "SAGUARO_GDN_PP"):
    env.pop(k, None)
errf = open(errlog, "w")
# stdin stays an open pipe: the engine must not see EOF and exit before the line is read (the line
# prints at arg-parse time, generate.cpp:3599 - the probe stops the child right after it)
proc = subprocess.Popen([bin_path, "--serve", *args], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                        stderr=errf, text=True, env=env, cwd=os.environ["QFN_INSTALL"])
NEEDLE = "exact speed switches on by default"

def read_log():
    try:
        with open(errlog, encoding="utf-8", errors="replace") as f:
            for line in f:
                if NEEDLE in line:
                    return line.rstrip()
    except OSError:
        pass
    return None

t0, found = time.monotonic(), None
try:
    while time.monotonic() - t0 < timeout:
        found = read_log()
        if found or proc.poll() is not None:
            break
        time.sleep(0.5)
    found = found or read_log()
finally:
    if proc.poll() is None:
        # the line prints at arg-parse time (generate.cpp:3599), before any device query or model load:
        # stopping the child here touches nothing but the child itself
        try:
            proc.send_signal(signal.SIGTERM)
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    errf.close()
if found:
    print(f"  the engine's own line: {found}")
    for name in ("SAGUARO_GDN_HEAD", "SAGUARO_GDN_PP"):
        # the line names the switches without the SAGUARO_ prefix (_GDN_HEAD _GDN_PP ...)
        print(f"  default-armed: {name} {'YES' if name.replace('SAGUARO_', '_') in found else 'no'}")
else:
    print("  the engine printed no arch-defaults line within the timeout (a CUDA build, or a card the "
          "table does not name: the feature is not default-armed here - the arms below still measure it)")
PY
}

# ---- the driver: one engine run under --serve; the spec file as argv, the result JSON on stdout --------------------------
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

# the engine's stderr goes straight to the log file the manager reads (and the defaults line is grepped
# from): an unread PIPE would both hide it and, past its buffer, block the engine on a long run.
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
    t0 = time.monotonic()
    proc.stdin.write(f"GEN {spec['max_new']} temperature=0 {','.join(str(t) for t in spec['ids'])}\n")
    proc.stdin.flush()
    buf = read_until(lambda l: l.startswith("DONE"), req_timeout, "GEN")
    tokens, resume, pp_last = [], 0, None
    for l in buf:
        if l.startswith("T ") and len(l.split()) == 2:
            tokens.append(int(l.split()[1]))
        elif l.startswith("RESUME ") and len(l.split()) == 2:
            resume = int(l.split()[1])
        elif l.startswith("PP "):
            pp_last = l
    done = None
    for l in buf:
        if l.startswith("DONE "):
            f = l.split()
            # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <accepted> <offered> <resume> ...
            if len(f) >= 5:
                done = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                        "decode_ms": float(f[4]), "finish": f[5]}
    result = {"ok": True, "tokens": tokens, "resume": resume, "pp_last": pp_last, "done": done,
              "wall_s": time.monotonic() - t0}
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
  local pp=2
  [ "$arm" = off ] && pp=0
  local env_str="SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=$pp "
  env_str+="${ENVS[*]:-}"
  errlog=${result%.json}.err
  QFN_RUN_ARGS=$RUN_ARGS_JSON QFN_RUN_ENVS=$env_str QFN_INSTALL=$INSTALL \
    driver_py "$spec" "$errlog" > "$result" 2> "${errlog}.drv" \
    || { echo "the $arm arm's driver errored (its stderr):" >&2; cat "${errlog}.drv" >&2
         echo "the engine's last stderr lines:" >&2; tail -5 "$errlog" >&2; return 1; }
}

engine_cmd() {   # engine_cmd ARM -> the command line, for dry mode
  local arm=$1 a
  printf '%s' "$BIN --serve"
  for a in $("$PYTHON" -c 'import json, sys; [print(x) for x in json.loads(sys.argv[1])]' "$RUN_ARGS_JSON"); do
    printf ' %q' "$a"
  done
  if [ "$arm" != probe ]; then
    local pp=2
    [ "$arm" = off ] && pp=0
    printf '   # arm %s, SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=%s' "$arm" "$pp"
  else
    printf '   # defaults probe: no arm env - the engine arch defaults decide'
  fi
  printf '\n'
}

show_run() {   # show_run RESULT_FILE -> the run's lines
  "$PYTHON" - "$1" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
d = r.get("done") or {}
pt, pms = d.get("prompt_tokens", 0), d.get("prompt_ms", 0.0)
dec = d.get("decode_ms", 0.0)
n = len(r.get("tokens", []))
print(f"  resume {r.get('resume', 0)}, {n} tokens, prompt {pt} tokens in {pms:.0f} ms"
      + (f" -> {pt / (pms / 1000.0):.1f} tok/s" if pms > 0 else ""))
if r.get("pp_last"):
    print(f"  last PP line: {r['pp_last']}")
if dec > 0 and n > 1:
    print(f"  decode {n} tokens in {dec:.0f} ms -> {(n - 1) / (dec / 1000.0):.1f} tok/s")
PY
}

# ---- the modes ----------------------------------------------------------------------------------------------------
case "$MODE" in
  build)
    say "build (hip, ARCH=$ARCH, jobs $JOBS) into $OUT/build-hip - the compile gate (no GPU used, no model)"
    cargs=(-S "$QFN" -B "$OUT/build-hip" -DCMAKE_BUILD_TYPE=Release -DSAGUARO_BUILD_TESTS=ON
           -DSAGUARO_ENABLE_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=$ARCH")
    if [ "$DRY" = 1 ]; then
      printf 'cmake'; printf ' %q' "${cargs[@]}"; printf '\n'
      printf 'nice -n 19 cmake --build %q --target hip_gdn_rec_head -j %d\n' "$OUT/build-hip" "$JOBS"
    else
      mkdir -p "$OUT" || die "cannot create $OUT"
      nice -n 19 cmake "${cargs[@]}" || die "cmake configure failed"
      nice -n 19 cmake --build "$OUT/build-hip" --target hip_gdn_rec_head -j "$JOBS" || die "build failed"
      echo "built: $OUT/build-hip/hip_gdn_rec_head (run it: run.sh test $OUT/build-hip)"
    fi
    ;;
  test)
    BUILD=${BUILD:-$OUT/build-hip}
    [ -n "$BUILD" ] || BUILD=$OUT/build-hip
    say "test: the repo's own bit-for-bit gate on the card (hip_gdn_rec_head: variants 3/1/4/5 vs 0)"
    if [ "$DRY" = 1 ]; then
      printf 'ctest --test-dir %q -N -R ^hip_gdn_rec_head$   (the listing pre-check: ctest exits 0 when it finds no tests)\n' "$BUILD"
      printf 'nice -n 19 ctest --test-dir %q -R ^hip_gdn_rec_head$ --output-on-failure\n' "$BUILD"
    else
      [ -d "$BUILD" ] || die "no build dir at $BUILD (build mode makes one: run.sh build)"
      # ctest exits 0 when it finds no tests: an unbuilt suite would pass silently - list the test first
      listed=$(nice -n 19 ctest --test-dir "$BUILD" -N -R '^hip_gdn_rec_head$' 2>/dev/null | grep -c 'Test  *#')
      [ "$listed" -ge 1 ] || die "the build dir has no hip_gdn_rec_head test - configure with -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_ENABLE_HIP=ON, then: cmake --build $BUILD --target hip_gdn_rec_head"
      mkdir -p "$OUT" || die "cannot create $OUT"
      rc=0
      out=$(nice -n 19 ctest --test-dir "$BUILD" -R '^hip_gdn_rec_head$' --output-on-failure 2>&1) || rc=$?
      printf '%s\n' "$out" | tee "$OUT/hip_gdn_rec_head.log"
      if [ $rc -ne 0 ]; then
        echo
        echo "FAIL EXACTNESS: hip_gdn_rec_head failed - the two-column kernel's bit-identity claim is"
        echo "falsified on this card (exit 2)"
        exit 2
      fi
      say "verdict (test) - grade into plans/q1/PORT-RESULTS.md per the plan's 12-07 rule"
      cat <<'V'
EXACTNESS: hip_gdn_rec_head PASSED on this class - the repo's own gate:
  variant 5 (gdn_rec_quad2c_kernel, two columns a lane - the kernel PR 558's idea, in this tree's shape),
  variant 4 (gdn_rec_quad_pp_kernel), variant 1 (gdn_rec_quad_kernel) and variant 3 all give variant 0's
  y16 and final state BITWISE, over T in {1, 7, 8, 9, 17, 100, 2048, 2051} from a nonzero state.
SPEED on vs off: the test's timing lines above (variant 0 vs 1, us per token at T >= 2048).  This tree's
  own figures for the two-column move: 16K chunk-layer 25.4 -> 16.9 ms bitwise (a4c30dc5c, gdn_probe14.hip),
  64K prompt 1232.4 -> 1267.6 tok/s (gfx1151), +0.8/+1.6/+1.8% at 4K/16K/32K (R9700, gfx12, 7609cc18a).
  Upstream (PR 558, RX 5700 XT): scan 770.7 -> 389.9 ms (2x), prompt +1.8%, same MD5.
V
    fi
    ;;
  ab)
    say "ab: engine-level exactness + speed, $REPEATS runs per arm alternating (SAGUARO_GDN_PP 2 vs 0)"
    if [ "$DRY" = 1 ]; then
      echo "probe: one engine start, no arm env, the startup line read, the child stopped:"
      engine_cmd probe
      for arm in on off; do
        echo "rep 1 arm $arm:"
        engine_cmd "$arm"
      done
      echo "(REPEATS=$REPEATS: the arms alternate that many times)"
      echo "verdict: tokens identical across every run (exit 2 on any difference), prompt tok/s per arm"
    else
      mkdir -p "$OUT" || die "cannot create $OUT"
      printf '%s\n' "$REQ" > "$OUT/ab.req.json"
      # the defaults probe: the card's own startup line - the audit's "on by default" claim, on hardware
      say "defaults probe: the card's arch-defaults line (the feature armed by default here?)"
      QFN_RUN_ARGS=$RUN_ARGS_JSON QFN_RUN_ENVS="$ENVS" QFN_INSTALL=$INSTALL \
        probe_py "$OUT/probe.err" || warn "the defaults probe errored (its stderr: $OUT/probe.err.drv)"
      rep= arm= bad=0
      for rep in $(seq 1 "$REPEATS"); do
        for arm in on off; do
          say "ab rep $rep arm $arm (SAGUARO_GDN_HEAD=1 SAGUARO_GDN_PP=$([ $arm = on ] && echo 2 || echo 0))"
          local_sess=$OUT/sessions_${arm}_${rep}
          mkdir -p "$local_sess"
          # the fresh per-run session dir goes in as an extra arg (the config's own was dropped); the
          # base args are kept aside so the flag is never duplicated across runs
          RUN_ARGS_JSON=$("$PYTHON" - "$BASE_ARGS_JSON" "$local_sess" <<'PY'
import json, sys
args = json.loads(sys.argv[1])
args += ["--session-dir", sys.argv[2]]
print(json.dumps(args))
PY
          ) || die "could not add the session dir"
          run_driver "$OUT/ab.req.json" "$OUT/ab_${arm}_${rep}.json" "$arm" \
            || die "the $arm arm's run failed (rep $rep)"
          show_run "$OUT/ab_${arm}_${rep}.json"
          grep -H "exact speed switches on by default" "$OUT/ab_${arm}_${rep}.err" 2>/dev/null | head -1 || true
        done
      done
      say "verdict (ab) - grade into plans/q1/PORT-RESULTS.md per the plan's 12-07 rule"
      "$PYTHON" - "$OUT" "$REPEATS" <<'PY' || exit 2
import json, sys, glob, os
out, repeats = sys.argv[1], int(sys.argv[2])
runs = {}
for f in sorted(glob.glob(os.path.join(out, "ab_*_*.json"))):
    base = os.path.basename(f)[3:-5]           # <arm>_<rep>
    arm, _, rep = base.rpartition("_")
    runs.setdefault(arm, {})[rep] = json.load(open(f))
bad = 0
ref = runs.get("on", {}).get("1", {}).get("tokens")
if not ref:
    sys.exit("FAIL: no runs recorded - the ab ran nothing")
for arm in sorted(runs):
    for rep in sorted(runs[arm], key=lambda r: int(r) if r.isdigit() else 0):
        toks = runs[arm][rep].get("tokens", [])
        same = toks == ref
        d = runs[arm][rep].get("done") or {}
        pt, pms = d.get("prompt_tokens", 0), d.get("prompt_ms", 0.0)
        rate = f"{pt / (pms / 1000.0):.1f} tok/s" if pms > 0 else "?"
        print(f"  arm {arm} rep {rep}: {len(toks)} tokens, prompt {rate} - "
              f"{'identical' if same else 'DIFFER'}")
        if not same:
            bad += 1
            for i, (x, y) in enumerate(zip(ref, toks)):
                if x != y:
                    print(f"    first difference vs arm on rep 1 at token {i}: {x} != {y}")
                    break
if bad:
    sys.exit(f"FAIL: EXACTNESS - {bad} run(s) differ: the two kernels are bitwise the same per column, "
             "so the greedy tokens cannot move (PR 558's own gate: the same MD5 in all runs)")
print("EXACTNESS: every run's greedy tokens identical across both arms - the two-column kernel is the")
print("  one-column kernel's bits at engine level (the repo's kernel-level gate: test mode)")
def arm_rates(arm):
    rs = []
    for rep in runs.get(arm, {}):
        d = runs[arm][rep].get("done") or {}
        pt, pms = d.get("prompt_tokens", 0), d.get("prompt_ms", 0.0)
        if pms > 0:
            rs.append(pt / (pms / 1000.0))
    return sum(rs) / len(rs) if rs else None
on_r, off_r = arm_rates("on"), arm_rates("off")
if on_r and off_r:
    delta = (on_r - off_r) / off_r * 100.0
    print(f"SPEED on vs off: prompt {on_r:.1f} tok/s (PP=2, two columns a lane) vs {off_r:.1f} tok/s "
          f"(PP=0) - {delta:+.2f}%")
else:
    print("SPEED: the DONE lines carry no prompt_ms - grade the per-run lines above")
print("  grade against: upstream scan 2x / prompt +1.8% (RX 5700 XT); this tree 16K chunk-layer")
print("  25.4 -> 16.9 ms, 64K prompt +2.9% (gfx1151), +0.8/+1.6/+1.8% at 4K/16K/32K (R9700, gfx12)")
PY
    fi
    ;;
  dry)
    : ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi