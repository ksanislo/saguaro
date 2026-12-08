#!/usr/bin/env bash
# scratch/port-ds4-layer-yield/run.sh - the manager's card-window script for port-ds4-layer-yield
# (PLAN-port-ds4-layer-yield.md): upstream PR #1390's DS4_LAYER_YIELD (ported as ce1a0d426 -> this tree's
# SAGUARO_DS4_LAYER_YIELD / SAGUARO_DS4_LAYER_YIELD_MS, default OFF) - a long prompt's read pauses between a
# chunk's layers for the running answers' round; the exactness gate is the ported --yield-check (the read's
# logits bit for bit, the answers' tokens the same), the speed A/B is tools/ds4/agent_bench.py on vs off.
# Base: saguaro/dev with the task's commits.  ONE build serves both arms: the switch is an env, and OFF is
# base's behaviour by construction (every hunk gated on it; the lend_hold -> hold_lent split keeps the
# between-parts path's operations).
#
# NEVER run this on a worktree box: check/ab load a model on a card.  This run tested dry mode only.
#
#   run.sh check BIN CONFIG        (PROMPT_TOK, GPUS, PARALLEL, LY_MS, ENVS)
#   run.sh ab    BIN CONFIG        (GPUS, AGENTS, TURNS, SEED, CTX, ENVS)
#   run.sh build                   (BACKEND=cuda|hip, ARCH, JOBS)
#   run.sh dry   check|ab BIN CONFIG
#
#   BIN       the saguaro-ds4 engine binary (the cmake target maya-ds4; build mode below builds it)
#   CONFIG    the production config JSON, READ-ONLY.  Its "args" carry the residency/prompt settings; this
#             script drops what it replaces (--pack --model --native --gpus --parallel --ids --yield-check
#             --no-expert-cache --serve --session-dir) and passes the rest through.  Its "env" is NOT
#             applied (production env may point at install paths): pass what a run needs via ENVS.
#   PROMPT_TOK  check mode: the --ids prompt's token ids (commas or whitespace; a chunk or more - the
#               pauses need a chunked read; --yield-check's own words: "a prompt of a chunk or more")
#   GPUS      the engine's --gpus (default 0: ONE GPU - the port refuses several, "one GPU only", and says
#             so once; a multi-GPU arm measures nothing)
#   PARALLEL  check mode's --parallel (default 4; 2..8)
#   LY_MS     SAGUARO_DS4_LAYER_YIELD_MS for both arms' env (default 100 - upstream's tuned value)
#   AGENTS/TURNS/SEED/CTX  ab mode's agent_bench agents / turns / seed / --max-context (4 / 8 / 1 / the
#             tool's default)
#   BACKEND/ARCH/JOBS  build mode: cuda (default) or hip; CMAKE_CUDA_ARCHITECTURES (75 on a T4, 61 on a
#             P40; empty: the tree's native detection); build jobs (default nproc)
#   ENVS      extra KEY=VALUE pairs (space-separated) for every engine run
#   PYTHON    python interpreter (default /opt/llm/saguaro/.venv/bin/python, falling back to python3)
#   OUT       output dir (default: <this script's dir>/out)
#   INSTALL   the install root the config's relative paths resolve against (default: the config's absolute
#             "cwd", else the caller's directory)
#
# host classes (PLAN's 12-07 rule - which the change touches):
#   T4 sm_75 (CUDA):        APPLIES.  build BACKEND=cuda ARCH=75; check + ab on one T4 (--gpus 0),
#                           DS4 single-card (the 4x T4 boxes run their DS4 A/B on one card at a time).
#   RX 9070 XT gfx1201 (HIP): APPLIES - the same .cu sources compile for HIP (the port adds no CUDA-only
#                           name; tools/check_hip_compat.py rc 0).  build BACKEND=hip; check + ab as above.
#   P40 sm_61 (CUDA):       APPLIES to a single-P40 DS4 build (build BACKEND=cuda ARCH=61; the port adds
#                           no sm_70+ intrinsic - tools/check_pre75.py rc 0).  No P40 row in the survey's
#                           owed batches; run it if a single-P40 DS4 config exists.
#   Mac Metal:              NOT APPLICABLE - DeepSeek-V4.1-Flash has no Metal path (the change is CUDA/HIP
#                           source only; src/metal serves the other engines).  Nothing to grade here.
#
# print-out per class (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md):
#   check: EXACTNESS - the ON arm's --yield-check line (the read's logits "the same bit for bit", the
#          answers' "tokens the same: yes", rounds > 0) + the OFF arm's sanity line (rounds "(none:") -
#          with borrowed slots (SAGUARO_DS4_BORROW, on by default on one GPU) the answers' LAST bits can
#          follow the CPU lane during a round; the check counts the rows and the tokens decide.
#   ab:    SPEED on vs off - agent_bench's "first token" p50 (the ttft median the port exists for:
#          upstream 4.62 -> 0.47 s at --parallel 3 on one 7900 XTX) and p95 per arm, and the turn-done
#          figures beside them.
#
# safety: reads CONFIG (and the model/pack it names) and writes only under OUT; the engine runs one-shot
# (check) or under agent_bench's own launcher (ab, which binds its own ephemeral ports); never touches the
# production install, never kills a process that is not its own child.
set -u -o pipefail

(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }

usage() {
  cat >&2 <<'USAGE'
usage: run.sh check BIN CONFIG     exactness: --yield-check with the switch on (exit 0 expected) and off
                                     (the "(none:" sanity line), one GPU
       run.sh ab    BIN CONFIG     speed: agent_bench with the switch off vs on (_MS=LY_MS), ttft p50/p95
       run.sh build                configure + build maya-ds4 into a NEW dir (BACKEND=cuda|hip, ARCH, JOBS)
       run.sh dry   check|ab BIN CONFIG   print every command; run nothing
  the arguments and every knob (PROMPT_TOK, GPUS, PARALLEL, LY_MS, AGENTS, TURNS, SEED, CTX, BACKEND,
  ARCH, JOBS, ENVS, PYTHON, OUT, INSTALL): read the header of this file.
USAGE
}

die()  { echo "FAIL: $*" >&2; exit 1; }
warn() { echo "WARN: $*" >&2; }
say()  { printf '\n== %s ==\n' "$*"; }

MODE=${1:-}
DRY=0
case "$MODE" in check|ab|build|dry) shift ;; *) usage; exit 1 ;; esac

GPUS=${GPUS:-0}
PARALLEL=${PARALLEL:-4}
LY_MS=${LY_MS:-100}
AGENTS=${AGENTS:-4}
TURNS=${TURNS:-8}
SEED=${SEED:-1}
CTX=${CTX:-}
PROMPT_TOK=${PROMPT_TOK:-}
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

BIN= CONFIG= DRYMODE=
case "$MODE" in
  build)
    : ;;
  dry)
    DRYMODE=${1:-check}
    case "$DRYMODE" in
      build)
        [ $# -eq 1 ] || { usage; exit 1; }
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

[[ $LY_MS =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "LY_MS must be a non-negative number (got '$LY_MS')"
[[ $PARALLEL =~ ^[0-9]+$ ]] && [ "$PARALLEL" -ge 2 ] && [ "$PARALLEL" -le 8 ] \
  || die "PARALLEL must be 2..8 (got '$PARALLEL')"
[[ $AGENTS =~ ^[0-9]+$ ]] && [ "$AGENTS" -ge 2 ] || die "AGENTS must be 2 or more (got '$AGENTS')"
[[ $TURNS =~ ^[0-9]+$ ]] && [ "$TURNS" -ge 1 ] || die "TURNS must be positive (got '$TURNS')"
[[ $JOBS =~ ^[0-9]+$ ]] && [ "$JOBS" -ge 1 ] || die "JOBS must be positive (got '$JOBS')"
case "$BACKEND" in cuda|hip) ;; *) die "BACKEND must be cuda or hip (got '$BACKEND')" ;; esac
[ -n "$CTX" ] && { [[ $CTX =~ ^[0-9]+$ ]] || die "CTX must be an integer (got '$CTX')"; }

OUT=$(abs "$OUT")

if [ "$MODE" != build ]; then
  BIN=$(abs "$BIN")
  CONFIG=$(abs "$CONFIG")
fi

# ---- the config: read-only; its args filtered, its paths resolved ---------------------------------------------
if [ "$MODE" != build ]; then
  [ -f "$CONFIG" ] || die "no config at $CONFIG"
  CFG_META=$("$PYTHON" - "$CONFIG" <<'PY'
import json, os, sys
cfg = json.load(open(sys.argv[1]))
cwd = cfg.get("cwd") or ""
install = os.environ.get("INSTALL") or (cwd if os.path.isabs(cwd) else "") or "."
print(install)
print(cfg.get("tokenizer") or "")
env = cfg.get("env") or {}
bad = [k for k in env if "DS4_READER" in k and str(env[k]) not in ("0", "")]
print(",".join(bad))
PY
  ) || die "could not parse the config $CONFIG"
  mapfile -t CFG_META_LINES <<< "$CFG_META"
  CFG_INSTALL=${CFG_META_LINES[0]}
  CFG_TOK=${CFG_META_LINES[1]}
  CFG_RD=${CFG_META_LINES[2]:-}

  [ -n "$INSTALL" ] || INSTALL=$CFG_INSTALL
  case "$INSTALL" in /*) : ;; *) INSTALL=$(abs "$INSTALL") ;; esac

  PACK=${PACK:-}
  if [ -n "$PACK" ]; then
    case "$PACK" in /*) : ;; *) PACK=$(abs "$PACK") ;; esac
  elif [ -n "$CFG_TOK" ]; then
    case "$CFG_TOK" in /*) PACK=$CFG_TOK ;; *) PACK=$(abs "$INSTALL/$CFG_TOK") ;; esac
  fi

  # what the script replaces or drops; everything else in the config's args passes through unchanged
  CFG_ARGS_OUT=$("$PYTHON" - "$CONFIG" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
args = list(cfg.get("args") or [])
DROP_VALUE = {"--pack", "--model", "--native", "--gpus", "--parallel", "--ids", "--session-dir",
              "--expert-profile-save", "--expert-profile-save-every"}
DROP_FLAG = {"--serve", "--yield-check", "--no-expert-cache"}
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

  if [ -n "$CFG_RD" ]; then
    warn "the config's env turns on DS4_READER ($CFG_RD): a background read's pauses are its pieces' - the port's between-layer pauses do not run for them (the port's own !bgr gate); the ab arms then measure nothing. Drop it for this A/B or accept a NEU."
  fi
fi

# ---- the runs ----------------------------------------------------------------------------------------------------
ENVS_ARR=()
if [ -n "$ENVS" ]; then
  read -r -a ENVS_ARR <<< "$ENVS"
fi

check_arms() {
  local arm rc=0
  [ -n "$PROMPT_TOK" ] || die "check needs PROMPT_TOK (the --ids prompt's token ids)"
  for arm in on off; do
    say "check arm: SAGUARO_DS4_LAYER_YIELD=$([ $arm = on ] && echo 1 || echo unset), _MS=$LY_MS"
    local envs=(SAGUARO_DS4_LAYER_YIELD_MS="$LY_MS")
    [ "$arm" = on ] && envs=(SAGUARO_DS4_LAYER_YIELD=1 SAGUARO_DS4_LAYER_YIELD_MS="$LY_MS")
    [ ${#ENVS_ARR[@]} -gt 0 ] && envs+=("${ENVS_ARR[@]}")
    local log=$OUT/check_$arm.log
    if [ "$DRY" = 1 ]; then
      printf 'ENVS:%s\n' "${envs[*]}"
      printf '%s' "$BIN"
      printf ' --pack %q --gpus %q --parallel %q --no-expert-cache --yield-check --ids %q' "$PACK" "$GPUS" "$PARALLEL" "$PROMPT_TOK"
      local a
      for a in ${CFG_ARGS[@]+"${CFG_ARGS[@]}"}; do printf ' %q' "$a"; done
      printf '\n'
      continue
    fi
    ( cd "$INSTALL" && env "${envs[@]}" "$BIN" --pack "$PACK" --gpus "$GPUS" --parallel "$PARALLEL" \
        --no-expert-cache --yield-check --ids "$PROMPT_TOK" ${CFG_ARGS[@]+"${CFG_ARGS[@]}"} ) >"$log" 2>&1
    rc=$?
    local line
    line=$(grep "yield check:" "$log" | tail -1)
    echo "$line"
    if [ -z "$line" ]; then
      warn "the $arm arm printed no 'yield check:' line (rc $rc) - the engine failed before the check; see $log"
    elif [ "$arm" = on ]; then
      if [ $rc -ne 0 ]; then
        warn "the ON arm exited $rc - if the line above says '(none:', the run never paused: one GPU only, the flow only (SAGUARO_DS4_FLOW), no DS4_ENGRAM_PREFETCH, a GGUF's borrowable slots (not an EXL3 pack's). The engine says which once ('not used for this run')."
      elif ! grep -q "the same bit for bit" <<< "$line" || ! grep -q "their tokens the same: yes" <<< "$line"; then
        warn "the ON arm's check did not report the read's logits bit-identical / the tokens the same - grade on the line above"
      else
        echo "EXACTNESS (ON): the read's logits the same bit for bit, the answers' tokens the same, rounds between the layers - exact"
      fi
    else
      if [ $rc -ne 1 ] || ! grep -q "(none:" <<< "$line"; then
        warn "the OFF arm did not behave as the default-off switch says (rc $rc, line above) - the switch is not what arms the pauses"
      else
        echo "EXACTNESS (OFF sanity): no rounds without the switch - the default path is base's"
      fi
    fi
  done
}

ab_arms() {
  local arm
  for arm in off on; do
    say "ab arm: SAGUARO_DS4_LAYER_YIELD=$([ $arm = on ] && echo 1 || echo 0-unset), _MS=$LY_MS"
    local bench_args=(--pack "$PACK" --exe "$BIN" --gpus "$GPUS" --agents "$AGENTS" --turns "$TURNS" --seed "$SEED")
    [ -n "$CTX" ] && bench_args+=(--ctx "$CTX")
    [ -n "$CONFIG" ] && bench_args+=(--config "$CONFIG")
    if [ "$arm" = on ]; then
      bench_args+=(--env "SAGUARO_DS4_LAYER_YIELD=1" --env "SAGUARO_DS4_LAYER_YIELD_MS=$LY_MS")
    fi
    local a
    for a in "${ENVS_ARR[@]:-}"; do [ -n "$a" ] && bench_args+=(--env "$a"); done
    local log=$OUT/ab_$arm.log
    if [ "$DRY" = 1 ]; then
      printf '%s' "$PYTHON tools/ds4/agent_bench.py"
      printf ' %q' "${bench_args[@]}"
      printf '\n'
      continue
    fi
    mkdir -p "$OUT"
    ( cd "$HERE/../../.." && "$PYTHON" tools/ds4/agent_bench.py "${bench_args[@]}" ) >"$log" 2>&1
    local rc=$?
    grep -E "first token|turn done" "$log" || true
    [ $rc -eq 0 ] || warn "agent_bench exited $rc on the $arm arm"
  done
  say "ab verdict"
  cat <<'VERDICT'
grade the arms' "first token" p50 (the ttft median the port exists for) and p95 above: ON beside OFF is
the speed figure (upstream: 4.62 -> 0.47 s at --parallel 3 on one 7900 XTX; the read itself runs 7-17%
longer at _MS=100). If ON shows no improvement, look in the engine's log for
"SAGUARO_DS4_LAYER_YIELD=1 not used for this run: <why>" - the arm never armed (one GPU only, the flow
only, the Engram prefetch, an EXL3 pack's borrowed slots) - and for a DS4_READER config (the port's !bgr
gate: a background read's pauses are its pieces').
VERDICT
}

case "$MODE" in
  build)
    say "build ($BACKEND, ARCH=${ARCH:-native}, jobs $JOBS) into $OUT/build-$BACKEND"
    local_args=(-S "$HERE/../../.." -B "$OUT/build-$BACKEND" -DCMAKE_BUILD_TYPE=Release)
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
      printf 'nice -n 19 cmake --build %q --target maya-ds4 -j %d\n' "$OUT/build-$BACKEND" "$JOBS"
    else
      nice -n 19 cmake "${local_args[@]}" || die "cmake configure failed"
      nice -n 19 cmake --build "$OUT/build-$BACKEND" --target maya-ds4 -j "$JOBS" || die "build failed"
      echo "built: $OUT/build-$BACKEND/maya-ds4 (the binary's name: saguaro-ds4)"
    fi
    ;;
  check)
    [ -n "$PACK" ] || die "no pack: set PACK or the config's tokenizer"
    check_arms
    ;;
  ab)
    [ -n "$PACK" ] || die "no pack: set PACK or the config's tokenizer"
    ab_arms
    ;;
esac

if [ "$DRY" != 1 ]; then
  say "done - logs under $OUT"
fi