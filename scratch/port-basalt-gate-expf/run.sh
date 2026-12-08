#!/usr/bin/env bash
# scratch/port-basalt-gate-expf/run.sh - the manager's card-window script for port-basalt-gate-expf
# (PLAN-port-basalt-gate-expf.md): the GR/HC gate family's exp consistency fix (basalt 2bf7cb03 / PR #1580)
# behind SAGUARO_GR_EXPF_GATES - the fused hyper-connection read (fused_gr.cu) and the pending control-vector
# write (cvec.cu) move from __expf to the precise expf - A/B'd on a card (per-arm decode speed + the token
# divergence the move is expected to produce) with the family's parity gates on both arms and the KL gate's
# command sequence for the manager.  Base: saguaro/dev with the task's commits.
#
# NEVER run this on a worktree box: the ab and kl modes load a model on a card.  This run tested dry mode only.
#
#   run.sh parity BUILD_OFF BUILD_ON
#   run.sh ab     BIN_OFF BIN_ON MODEL CONFIG PORT
#   run.sh kl     BIN_OFF BIN_ON CONFIG
#   run.sh dry    BIN_OFF BIN_ON MODEL CONFIG PORT
#
#   BUILD_OFF   the engines/qfn cmake build dir built at the DEFAULT options (SAGUARO_GR_EXPF_GATES off -
#               today's __expf gate), with the test suite built (SAGUARO_BUILD_TESTS=ON)
#   BUILD_ON    the same, configured -DSAGUARO_GR_EXPF_GATES=ON (the precise-expf gate)
#   BIN_OFF     the saguaro-qfn engine binary from BUILD_OFF's tree (the strata target's output)
#   BIN_ON      the same, from BUILD_ON's tree
#   MODEL       the model GGUF (shard 1) - passed to the engine as --native (the path that enables the fused
#               read: --native sets gr_native_mmvf, layer.cpp's fused flag)
#   CONFIG      the production config JSON, READ-ONLY.  Its "args" carry the residency/kv settings; this
#               script drops what it replaces (--model --native --serve --batch --slots --tokens
#               --tokens-file --max-new --session-dir --window-hashes --expert-profile-save
#               --expert-profile-save-every) and passes the rest through.  Its "env" is NOT applied
#               (production env may point at install paths): pass what a run needs via ENVS.  Its "cwd"
#               (when absolute) and the PACK/INSTALL knobs below place the relative paths.
#   PORT        this instance's port.  The measurements run engine-direct and bind nothing; PORT is the
#               window's instance bookkeeping: the production port (PROD_PORT, default 5812) is refused and
#               an occupied port stops a real run (a stale test instance - clear it or pick another port).
#
# modes:
#   parity    the gate family's card gates on BOTH arms, one at a time, from each build dir via ctest:
#             cvec_parity (the pending write is bitwise the fused read's fold - the pair must move together),
#             gr_parity (the read against ref/gr.py's transcription; the fused multi-vs-single bitwise block),
#             hc_persist_parity + hc_persist_default_off (the persist path, and fused_gr_check's on-card
#             variant comparison).  EVERY ONE must pass on BOTH arms: the family moves together, so the
#             bitwise gates hold under either exp form - a red on either arm is the port breaking its own
#             invariant, not the move working.  The script accumulates the reds and exits non-zero if ANY gate
#             is red on ANY arm, so the exit status IS the verdict (not merely the last ctest's) - an automation
#             checking the exit code never grades a red port green.
#   ab      per repetition (REPEATS, default 2), arms alternating (off, on, ...): one engine run on
#           PROMPT_TOK (a pretokenized prompt file, commas or whitespace) with MAXNEW tokens generated.
#           Prints the decode/prefill tok/s per run, then the verdict.  Unlike an exactness port, the
#           cross-arm tokens are EXPECTED to differ (the gate's last bits move - upstream's PR measured a
#           divergence at generated token 29 on its non-FP8 pack); the script reports the first differing
#           position and the differing count per rep.  What FAILS (exit 2) is DETERMINISM WITHIN an arm:
#           an arm's own reps must agree token for token (greedy, same inputs) - a rep differing inside
#           one arm is an engine determinism problem, not the port.  The per-arm decode tok/s figures are
#           the ON arm's gate cost (the precise expf is a software sequence, __expf one SFU instruction).
#           The runs are one-shot (no server, nothing bound); each reloads the model, so a card window
#           pays the load per run - REPEATS 1 is the cheap shape, 2 the drift-guarded one.
#   kl      the KL gate's command sequence (tools/qfn/kl.py), PRINTED, not run: the derived per-arm configs
#           (the production config's "exe" pointed at BIN_OFF/BIN_ON) are written under OUT when the mode
#           runs for real, kl-set.json is built once (CPU), each arm runs the set, and OFF is the reference
#           the ON arm is compared against - the report's "the manager's KL gate before shipping" for any
#           build that turns SAGUARO_GR_EXPF_GATES on.  (kl.py run needs a card and the lead; run it in
#           the same window, after parity and ab are green.)
#   dry     print every command parity+ab+kl would run and the derived-config plan; run nothing real,
#           write nothing.
#
# host classes (the plan's 12-07 PER HOST CLASS rule - say which apply): the change is in engines/qfn's
# strata_kernels (fused_gr.cu, cvec.cu), compiled for CUDA and HIP, so it touches these classes:
#   T4 sm_75            APPLIES
#   P40 sm_61           APPLIES
#   RX 9070 XT gfx1201  APPLIES (HIP)
#   MI50 gfx906         optionally (the #ifdef is compiler-agnostic - both spellings exist under HIP; the
#                       REPORT's section 5 optional HIP compile covers it)
#   Mac Metal           NOT APPLICABLE - the Metal engine stubs fused_gr_read/gr_read
#                       (engines/qfn/metal/src/engine/stubs.cpp:202-218) and runs its own MSL gr_read
#                       (engines/qfn/metal/src/engine/window.cpp:895), which this port does not touch.
# Per class, run this script on that class's two build dirs: parity = the exactness figures (the gates on both
# arms; the KL gate is the exactness verdict for a numerics-changing switch), ab = the speed on vs off (the
# per-arm decode tok/s).  The manager grades POS/NEU/NEG per class into plans/q1/PORT-RESULTS.md.
#
# env:
#   PROMPT_TOK  the prompt's token ids file (commas or whitespace separated) - required by a real ab run
#   MAXNEW      tokens to generate (default 256)
#   REPEATS     ab's repetitions per arm, arms alternating (default 2)
#   KL_SET      the kl-set.json to reuse (default: $OUT/kl-set.json, built by the kl mode if missing)
#   PACK        tokenizer pack dir (default: the config's "tokenizer", resolved against INSTALL)
#   INSTALL     the root the config's relative paths resolve against and the engine's cwd (default: the
#               config's "cwd" when absolute, else the caller's directory)
#   OUT         output dir (default: <this script's dir>/out)
#   ENVS        extra KEY=VALUE pairs (space-separated, no spaces inside a value) for every engine run
#   PYTHON      python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   PROD_PORT   the production port to refuse (default 5812)
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT (the engine runs with
# --session-dir under OUT and without --expert-profile-save, so a one-shot run persists nothing of its own
# outside OUT); never writes, signals or binds anything of the production install; never kills a process
# that is not its own engine child.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh parity BUILD_OFF BUILD_ON
       run.sh ab     BIN_OFF BIN_ON MODEL CONFIG PORT
       run.sh kl     BIN_OFF BIN_ON CONFIG
       run.sh dry    BIN_OFF BIN_ON MODEL CONFIG PORT
   parity  the gate family's card gates (cvec_parity, gr_parity, hc_persist_parity, hc_persist_default_off)
           on both arms' build dirs, one at a time - every one must pass on BOTH arms; the script exits
           non-zero if any gate is red on any arm
  ab      off/on A/B on PROMPT_TOK: decode tok/s per arm + the expected cross-arm token divergence;
          determinism WITHIN an arm is the verdict (exit 2 when an arm's own reps differ)
  kl      BIN_OFF BIN_ON CONFIG: the derived per-arm configs (the production config's "exe" at each
          binary) and tools/qfn/kl.py's command sequence for the two arms (OFF the reference, ON compared)
  dry     print every command the three modes would run; run nothing real
  the arguments and every knob (PROMPT_TOK, MAXNEW, REPEATS, KL_SET, PACK, INSTALL, OUT, ENVS,
  PYTHON, PROD_PORT): read the header of this file.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
case "$MODE" in parity|ab|kl|dry) shift ;; *) usage; exit 1 ;; esac

PROD_PORT=${PROD_PORT:-5812}
PACK=${PACK:-}
INSTALL=${INSTALL:-}
OUT=${OUT:-}
PROMPT_TOK=${PROMPT_TOK:-}
MAXNEW=${MAXNEW:-256}
REPEATS=${REPEATS:-2}
KL_SET=${KL_SET:-}
ENVS=${ENVS:-}
PYTHON=${PYTHON:-/opt/llm/saguaro/.venv/bin/python}
if [ -x "$PYTHON" ]; then :; else warn "default venv interpreter not executable - using python3 (set PYTHON to override)"; PYTHON=python3; fi
command -v "$PYTHON" >/dev/null 2>&1 || die "no python interpreter (tried $PYTHON and python3)"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[ -n "$OUT" ] || OUT=$HERE/out

# every path the ENGINE sees must be absolute: its cwd is INSTALL, not the caller's directory
abs() { "$PYTHON" -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; }

# BUILD_OFF/BUILD_ON keep their env values (dry mode takes them from the env); the rest come from the positionals
BUILD_OFF=${BUILD_OFF:-}; BUILD_ON=${BUILD_ON:-}
BIN_OFF= BIN_ON= MODEL= CONFIG= PORT=
case "$MODE" in
  kl)
    [ $# -eq 3 ] || { usage; exit 1; }
    BIN_OFF=${1:-${BIN_OFF:-}}
    BIN_ON=${2:-${BIN_ON:-}}
    CONFIG=${3:-${CONFIG:-}}
    [ -n "$BIN_OFF" ] && [ -n "$BIN_ON" ] && [ -n "$CONFIG" ] || { usage; exit 1; }
    ;;
  parity)
    [ $# -eq 2 ] || { usage; exit 1; }
    BUILD_OFF=${1:-${BUILD_OFF:-}}
    BUILD_ON=${2:-${BUILD_ON:-}}
    [ -n "$BUILD_OFF" ] && [ -n "$BUILD_ON" ] || { usage; exit 1; }
    ;;
  *)
    [ $# -eq 5 ] || { usage; exit 1; }
    BIN_OFF=${1:-${BIN_OFF:-}}
    BIN_ON=${2:-${BIN_ON:-}}
    MODEL=${3:-${MODEL:-}}
    CONFIG=${4:-${CONFIG:-}}
    PORT=${5:-${PORT:-}}
    [ -n "$BIN_OFF" ] && [ -n "$BIN_ON" ] && [ -n "$MODEL" ] && [ -n "$CONFIG" ] && [ -n "$PORT" ] || { usage; exit 1; }
    ;;
esac

OUT=$(abs "$OUT")

[[ $MAXNEW =~ ^[0-9]+$ ]] && [ "$MAXNEW" -ge 1 ] || die "MAXNEW must be a positive integer (got '$MAXNEW')"
[[ $REPEATS =~ ^[0-9]+$ ]] && [ "$REPEATS" -ge 1 ] || die "REPEATS must be a positive integer (got '$REPEATS')"

if [ "$MODE" != parity ]; then
  [ -n "$BIN_OFF" ] && BIN_OFF=$(abs "$BIN_OFF")
  [ -n "$BIN_ON" ]  && BIN_ON=$(abs "$BIN_ON")
  [ "$MODE" != kl ] && MODEL=$(abs "$MODEL")
  CONFIG=$(abs "$CONFIG")
  [ -n "$PROMPT_TOK" ] && PROMPT_TOK=$(abs "$PROMPT_TOK")

  if [ "$MODE" = ab ] || [ "$MODE" = dry ]; then
    [[ $PORT =~ ^[0-9]+$ ]] && [ "$PORT" -ge 1024 ] && [ "$PORT" -le 65535 ] \
      || die "PORT must be an integer in 1024..65535 (got '$PORT')"
    [ "$PORT" != "$PROD_PORT" ] \
      || die "PORT $PORT is the production port - this script never touches the production install"

    port_in_use() { timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$PORT" 2>/dev/null; }
    if port_in_use; then
      if [ "$MODE" = dry ]; then
        warn "port $PORT is occupied - a real run would refuse it (a stale test instance? clear it or pick another port)"
      else
        die "port $PORT is occupied - a stale test instance? clear it or pick another port"
      fi
    fi
  fi
fi

# ---- the config: read-only; its args filtered, its paths resolved ---------------------------------------------
CFG_ARGS=()
CFG_INSTALL= CFG_TOK=
if [ "$MODE" != parity ]; then
  [ -f "$CONFIG" ] || die "no config at $CONFIG"
  CFG_META=$("$PYTHON" - "$CONFIG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
cwd = cfg.get("cwd") or ""
# the install root the config's relative paths hang off: an explicit INSTALL env wins, else the config's
# absolute "cwd", else the caller's directory (".")
install = os.environ.get("INSTALL") or (cwd if os.path.isabs(cwd) else "") or "."
print(install)
print(cfg.get("tokenizer") or "")
PY
  ) || die "could not parse the config $CONFIG"
  mapfile -t CFG_META_LINES <<< "$CFG_META"
  CFG_INSTALL=${CFG_META_LINES[0]}
  CFG_TOK=${CFG_META_LINES[1]}

  # INSTALL is the engine's cwd and the base for the config's relative paths; make it concrete (absolute) so a
  # relative PACK or a session path under OUT cannot drift between the caller's directory and the engine's.
  [ -n "$INSTALL" ] || INSTALL=$CFG_INSTALL
  case "$INSTALL" in /*) : ;; *) INSTALL=$(abs "$INSTALL") ;; esac

  # PACK: the env wins (resolved against the caller's directory, the way a person means it); otherwise the
  # config's "tokenizer", which hangs off the install root.  Either way the engine sees an absolute --pack.
  if [ -n "$PACK" ]; then
    case "$PACK" in /*) : ;; *) PACK=$(abs "$PACK") ;; esac
  elif [ -n "$CFG_TOK" ]; then
    case "$CFG_TOK" in /*) PACK=$CFG_TOK ;; *) PACK=$(abs "$INSTALL/$CFG_TOK") ;; esac
  fi

  # what the script replaces or drops; everything else in the config's args passes through unchanged
  # (one arg per line - an engine arg is a path or a number, never a newline).  The gate family only runs
  # on the fused read's path (--native); a config carrying --no-fused-gr (or the stage-timing/dump knobs
  # that also disable it) makes an ab run measure the unfused gr_read on both arms - warned about below.
  CFG_ARGS_OUT=$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
args = list(cfg.get("args") or [])
DROP_VALUE = {"--model", "--native", "--tokens", "--tokens-file", "--max-new",
              "--session-dir", "--window-hashes",
              "--expert-profile-save", "--expert-profile-save-every", "--batch", "--slots"}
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
  if [ -n "$CFG_ARGS_OUT" ]; then
    while IFS= read -r a || [ -n "$a" ]; do CFG_ARGS+=("$a"); done < <(printf '%s\n' "$CFG_ARGS_OUT")
  fi

  for a in "${CFG_ARGS[@]:-}"; do
    case "$a" in
      --no-fused-gr|--gpu-stages|--stage-timing|--dump-layers|--dump-halves)
        warn "the config carries $a - the fused read (the path this port changes) stays off and the ab run measures the unfused gr_read on both arms" ;;
    esac
  done

  if [ -n "$PACK" ] && [ ! -d "$PACK" ]; then
    if [ "$MODE" = dry ] || [ "$MODE" = kl ]; then warn "the pack dir $PACK does not exist here"
    else die "the pack dir $PACK does not exist (set PACK, or the config's \"tokenizer\" is wrong)"; fi
  fi
  if [ "$MODE" = ab ] || [ "$MODE" = dry ] || [ "$MODE" = kl ]; then
    [ -x "$BIN_OFF" ] || { { [ "$MODE" = dry ] || [ "$MODE" = kl ]; } && warn "no engine at $BIN_OFF" || die "no engine at $BIN_OFF"; }
    [ -x "$BIN_ON" ]  || { { [ "$MODE" = dry ] || [ "$MODE" = kl ]; } && warn "no engine at $BIN_ON"  || die "no engine at $BIN_ON"; }
    # MODEL and PROMPT_TOK are ab-only knobs: kl builds its own prompt set (tools/qfn/kl.py) and takes no model,
    # so kl is exempt here exactly as the BIN checks above exempt it (INSTALL stays - kl.py runs the engine from it).
    [ -f "$MODEL" ]      || { { [ "$MODE" = dry ] || [ "$MODE" = kl ]; } && warn "no model at $MODEL"      || die "no model at $MODEL"; }
    [ -d "$INSTALL" ]    || { [ "$MODE" = dry ] && warn "INSTALL $INSTALL does not exist here" || die "INSTALL $INSTALL does not exist (the engine's cwd and the config's relative paths)"; }
    [ -f "$PROMPT_TOK" ] || { { [ "$MODE" = dry ] || [ "$MODE" = kl ]; } && warn "PROMPT_TOK $PROMPT_TOK does not exist here" || die "PROMPT_TOK $PROMPT_TOK does not exist (a pretokenized prompt file: commas or whitespace)"; }
  fi
fi

CHILD=""
on_term() { [ -n "$CHILD" ] && kill "$CHILD" 2>/dev/null; exit 130; }
trap on_term INT TERM

# the engine command prefix: the manager's ENVS, then the binary, the pack, the config's args (all before the
# binary's own - env(1) reads NAME=VALUE only up to the command); the callers add the run's own args
cmd_prefix() {
  RUN_CMD=(env)
  local kv
  for kv in $ENVS; do RUN_CMD+=("$kv"); done
  RUN_CMD+=("$1")
  [ -n "$PACK" ] && RUN_CMD+=(--pack "$PACK")
  [ ${#CFG_ARGS[@]} -gt 0 ] && RUN_CMD+=("${CFG_ARGS[@]}")
}

print_cmd() { printf '%q ' "${RUN_CMD[@]}"; printf '\n'; }

# run_cmd <description> <logfile> <errfile> - runs RUN_CMD (built by the callers) with the engine's cwd at INSTALL
run_cmd() {
  local desc=$1 out=$2 err=$3 rc t0
  say "$desc"
  t0=$SECONDS
  ( cd "$INSTALL" && exec "${RUN_CMD[@]}" ) >"$out" 2>"$err" &
  CHILD=$!
  wait "$CHILD"; rc=$?
  CHILD=""
  if [ "$rc" != 0 ]; then
    warn "$desc: the engine exited $rc - last of $err:"
    tail -20 "$err" >&2
    die "$desc: engine run failed (log: $out)"
  fi
  echo "   done in $((SECONDS - t0)) s (engine log: $out)"
}

# the engine's own figures: "output  : <ids>", "decode ... -> X tok/s", "prefill ... -> X tok/s (time to first token Y ms)"
out_line()   { sed -nE 's/^output  :[[:space:]]*//p' "$1" | head -1; }
decode_fig() { awk '$1 == "decode"  {print $2, $5, $8; exit}' "$1"; }
prefill_fig() { awk '$1 == "prefill" {print $2, $5, $8, $(NF-1); exit}' "$1"; }

plan_ab() {
  local rep arm bin
  for rep in $(seq 1 "$REPEATS"); do
    for arm in off on; do
      if [ "$arm" = off ]; then bin=$BIN_OFF; else bin=$BIN_ON; fi
      cmd_prefix "$bin"
      RUN_CMD+=(--native "$MODEL" --tokens-file "$PROMPT_TOK" --max-new "$MAXNEW"
                --session-dir "$OUT/sessions")
      if [ "$MODE" = dry ]; then
        printf '# ab: rep %s arm %s\n' "$rep" "$arm"
        print_cmd
      else
        run_cmd "ab: rep $rep arm $arm ($bin)" "$OUT/ab-$arm-$rep.out" "$OUT/ab-$arm-$rep.err"
      fi
    done
  done
  [ "$MODE" = dry ] || report_ab
}

report_ab() {
  local rep arm out dec pre
  printf '\n%-8s %-5s %-12s %-12s %-12s %-12s\n' "arm" "rep" "decode_ms" "decode_tps" "prefill_tps" "ttft_ms"
  for rep in $(seq 1 "$REPEATS"); do
    for arm in off on; do
      out="$OUT/ab-$arm-$rep.out"
      dec=$(decode_fig "$out"); pre=$(prefill_fig "$out")
      [ -n "$dec" ] || { tail -20 "$out" >&2; die "arm $arm rep $rep: no decode figure (did the run generate?)"; }
      printf '%-8s %-5s %-12s %-12s %-12s %-12s\n' "$arm" "$rep" \
             "$(echo "$dec" | awk '{print $2}')" "$(echo "$dec" | awk '{print $3}')" \
             "$(echo "$pre" | awk '{print $3}')" "$(echo "$pre" | awk '{print $4}')"
    done
  done
  # determinism WITHIN each arm (the verdict), the cross-arm divergence (the measurement, expected)
  local arm first cur bad=0 rep
  for arm in off on; do
    first=""
    for rep in $(seq 1 "$REPEATS"); do
      out="$OUT/ab-$arm-$rep.out"
      cur=$(out_line "$out")
      if [ -z "$cur" ]; then
        warn "arm $arm rep $rep: the engine printed no output line (log: $out)"
        bad=1
      elif [ -z "$first" ]; then
        first=$cur
      elif [ "$cur" != "$first" ]; then
        warn "arm $arm rep $rep: the tokens differ from the arm's own first run"
        bad=1
      fi
    done
  done
  if [ "$bad" != 0 ]; then
    echo "DETERMINISM: FAILED - an arm's own reps differ (an engine determinism problem, not the port)"
    exit 2
  fi
  echo "DETERMINISM: OK - every arm's $REPEATS run(s) produced identical tokens"
  # the cross-arm divergence: expected, reported per rep (first differing position, differing count)
  "$PYTHON" - "$OUT" "$REPEATS" <<'PY'
import pathlib, sys
out, reps = pathlib.Path(sys.argv[1]), int(sys.argv[2])
def toks(p):
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("output  :"):
            return line.split(":", 1)[1].split()
    return None
print("\ncross-arm divergence (expected - the gate's last bits move; this is the measurement):")
for r in range(1, reps + 1):
    a, b = toks(out / f"ab-off-{r}.out"), toks(out / f"ab-on-{r}.out")
    if a is None or b is None:
        print(f"  rep {r}: a run printed no output line")
        continue
    n = min(len(a), len(b))
    diffs = [i for i in range(n) if a[i] != b[i]]
    if not diffs:
        print(f"  rep {r}: identical over {n} tokens (the move did not reach this prompt)")
    else:
        print(f"  rep {r}: first difference at token {diffs[0]} of {n}; {len(diffs)} differing positions")
PY
  # speed: the per-arm decode tok/s figures (the ON arm's is the gate's cost)
  {
    for arm in off on; do
      local tps n min max
      tps=$(for rep in $(seq 1 "$REPEATS"); do decode_fig "$OUT/ab-$arm-$rep.out" | awk '{print $3}'; done)
      n=$(printf '%s\n' "$tps" | wc -l)
      min=$(printf '%s\n' "$tps" | sort -g | head -1)
      max=$(printf '%s\n' "$tps" | sort -g | tail -1)
      printf '%-8s decode tok/s over %s run(s): %s (min %s, max %s)\n' "$arm" "$n" \
             "$(printf '%s\n' "$tps" | awk '{s+=$1} END {printf "%.2f", s/NR}')" "$min" "$max"
    done
  } | tee "$OUT/ab-summary.txt"
  echo "(summary: $OUT/ab-summary.txt; the runs' logs: $OUT/ab-<arm>-<rep>.out)"
  echo "next: the KL gate before any SAGUARO_GR_EXPF_GATES=ON build ships - run.sh kl $BIN_OFF $BIN_ON $CONFIG"
}

plan_parity() {
  local t rc
  if [ -z "$BUILD_OFF" ] || [ -z "$BUILD_ON" ]; then
    if [ "$MODE" = dry ]; then warn "BUILD_OFF/BUILD_ON are not set - no parity gates to print (a real run needs them)"
    else die "BUILD_OFF and BUILD_ON are both required (the configured cmake build dirs)"; fi
    return 0
  fi
  BUILD_OFF=$(abs "$BUILD_OFF"); BUILD_ON=$(abs "$BUILD_ON")
  for d in "$BUILD_OFF" "$BUILD_ON"; do
    if [ ! -d "$d" ] && [ "$MODE" != dry ]; then die "build dir $d does not exist"; fi
  done
  # ctest exits 0 when it finds no tests - an unbuilt suite (SAGUARO_BUILD_TESTS=OFF, or the configure that
  # never finished) would pass silently; require every gate to be LISTED in each arm's build first
  if [ "$MODE" != dry ]; then
    local d t
    for arm in off on; do
      if [ "$arm" = off ]; then d=$BUILD_OFF; else d=$BUILD_ON; fi
      local listed
      listed=$(ctest --test-dir "$d" -N 2>/dev/null)
      for t in cvec_parity gr_parity hc_persist_parity hc_persist_default_off; do
        printf '%s\n' "$listed" | grep -qw "$t" \
          || die "arm $arm ($d): no test $t listed - build the suite there (SAGUARO_BUILD_TESTS=ON, cmake --build $d)"
      done
    done
  fi
  local failed=0
  for t in cvec_parity gr_parity hc_persist_parity hc_persist_default_off; do
    for arm in off on; do
      if [ "$arm" = off ]; then d=$BUILD_OFF; else d=$BUILD_ON; fi
      if [ "$MODE" = dry ]; then
        printf '# parity: arm %s %s\n' "$arm" "$t"
        printf '%q ' ctest --test-dir "$d" -R "^$t\$" --output-on-failure; printf '\n'
      else
        say "parity: arm $arm ctest $t"
        ctest --test-dir "$d" -R "^$t\$" --output-on-failure
        rc=$?
        if [ "$rc" != 0 ]; then
          failed=$((failed + 1))
          warn "ctest $t (arm $arm) exited $rc"
          warn "a red on EITHER arm is the port breaking its own invariant (the family must move together) - not the move working; the logs are above"
        fi
      fi
    done
  done
  # the mode's contract (header): EVERY gate on BOTH arms - accumulate the reds and fail the script, so the exit
  # status IS the verdict and not merely the last ctest's (an automation checking the exit code would otherwise
  # grade a red port green).  dry only prints commands and runs nothing, so it never accumulates.
  if [ "$failed" != 0 ]; then
    die "parity: $failed gate/arm run(s) FAILED - a red on either arm is the port breaking its own invariant, not the move working"
  fi
}

plan_kl() {
  # kl.py lives in the repo's tools/ (the script sits in the repo's scratch/); resolve it, not the caller's cwd
  REPO=$(cd "$HERE/../.." && pwd)
  KL_PY=$REPO/tools/qfn/kl.py
  [ -f "$KL_PY" ] || { [ "$MODE" = dry ] && warn "no $KL_PY here" || die "no $KL_PY"; }
  # the derived per-arm configs: the production config's "exe" pointed at each arm's binary, written under OUT
  [ -n "$KL_SET" ] || KL_SET="$OUT/kl-set.json"
  KL_SET=$(abs "$KL_SET")
  if [ "$MODE" = dry ]; then
    printf '# kl: the sequence below; the derived configs (%s/kl-off.json, %s/kl-on.json) are the\n' "$OUT" "$OUT"
    printf '#     production config with "exe" replaced, written when this mode runs for real.\n'
    printf '#     kl.py run needs a card and the lead - the manager runs it in this window.\n'
    printf '%q ' "$PYTHON" "$KL_PY" build --out "$KL_SET"; printf '\n'
    printf '%q ' "$PYTHON" "$KL_PY" run --config "$OUT/kl-off.json" --set "$KL_SET" --out "$OUT/kl-off"; printf '\n'
    printf '%q ' "$PYTHON" "$KL_PY" run --config "$OUT/kl-on.json" --set "$KL_SET" --out "$OUT/kl-on"; printf '\n'
    printf '%q ' "$PYTHON" "$KL_PY" compare "$OUT/kl-off" "$OUT/kl-on"; printf '\n'
    return 0
  fi
  mkdir -p "$OUT" || die "cannot create $OUT"
  "$PYTHON" - "$CONFIG" "$BIN_OFF" "$OUT/kl-off.json" "$BIN_ON" "$OUT/kl-on.json" <<'PY' || die "could not write the derived configs"
import json, sys
cfg = json.load(open(sys.argv[1]))
for exe, dst in ((sys.argv[2], sys.argv[3]), (sys.argv[4], sys.argv[5])):
    cfg["exe"] = exe
    json.dump(cfg, open(dst, "w"), indent=1)
PY
  say "kl: building the prompt set (CPU, once; skipped when $KL_SET exists)"
  if [ -f "$KL_SET" ]; then
    echo "   reusing $KL_SET"
  else
    "$PYTHON" "$KL_PY" build --out "$KL_SET" || die "kl.py build failed"
  fi
  say "kl: the OFF arm (the reference)"
  "$PYTHON" "$KL_PY" run --config "$OUT/kl-off.json" --set "$KL_SET" --out "$OUT/kl-off" || die "the OFF arm's run failed"
  say "kl: the ON arm"
  "$PYTHON" "$KL_PY" run --config "$OUT/kl-on.json" --set "$KL_SET" --out "$OUT/kl-on" || die "the ON arm's run failed"
  say "kl: ON against OFF (the verdict table)"
  "$PYTHON" "$KL_PY" compare "$OUT/kl-off" "$OUT/kl-on"
}

# ---- go ----------------------------------------------------------------------------------------------------------
if [ "$MODE" = ab ]; then
  mkdir -p "$OUT" "$OUT/sessions" || die "cannot create $OUT"
  : > "$OUT/ab-summary.txt"
fi

case "$MODE" in
  parity) plan_parity ;;
  ab) plan_ab ;;
  kl) plan_kl ;;
  dry)
    printf '# dry run: nothing is executed, nothing is written.\n'
    printf '# BUILD_OFF=%s BUILD_ON=%s\n' "${BUILD_OFF:-<unset>}" "${BUILD_ON:-<unset>}"
    printf '# BIN_OFF=%s BIN_ON=%s MODEL=%s CONFIG=%s PORT=%s INSTALL=%s PACK=%s OUT=%s\n' \
           "$BIN_OFF" "$BIN_ON" "$MODEL" "$CONFIG" "$PORT" "$INSTALL" "${PACK:-<engine default>}" "$OUT"
    printf '# PROMPT_TOK=%s MAXNEW=%s REPEATS=%s KL_SET=%s\n' "${PROMPT_TOK:-<unset>}" "$MAXNEW" "$REPEATS" "$KL_SET"
    plan_parity
    plan_ab
    plan_kl
    ;;
esac