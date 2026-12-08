#!/usr/bin/env bash
# scratch/port-maya-960/run.sh - the manager's card script for the GLM keep-paid-experts port
# (upstream PR #960, c8c934cca + 34e45f68b, ported; top-10 item 5 of REPORT-up-maya-1207):
# SAGUARO_GLM_DEMOTE=all (a VRAM victim always moves into the RAM tier instead of only when its aged count
# beats the RAM tier's least-used) and SAGUARO_GLM_ADMIT=all (a decode's disk read with no free RAM slot takes
# the least recently used HELD expert's slot of a layer the token has passed, instead of landing in staging and
# being dropped after its route).  Both default off, as upstream ships them.
#
# ONE build serves both arms: the switches are envs (the test config's "env" block carries them), and the OFF
# arm (unset) is base by construction.
#
# The switches matter only where experts SPILL (a RAM tier + disk reads): a config whose pool holds every
# expert never fires them.  The tier-diag lines show it - identical drops/evictions/demotions on both arms
# means the config is not spilling and the arms measure nothing.
#
# HOST CLASSES this port touches (the plan's 12-07 rule):
#   T4 sm_75 (4x)      - APPLIES, the served class: GLM-5.3-Flash's only SPEEDS.md row (17.3/364, Maya-L
#                        IQ3_S), and the survey's fit for #960 ("GLM spilled decode on 4x T4 / 9070 XT").
#                        Modes: ab (exactness + speed), build (ARCH=75).
#   RX 9070 XT gfx1201 - build only: GLM is not served there (docs/SPEEDS.md's GLM column is empty), so no
#                        exactness/speed is owed; the build proves the ported host-side tier code compiles
#                        under ROCm's clang (the same .cu sources; tools/check_hip_compat.py rc 0).  The
#                        survey's 9070 XT mention is a spill-decode class: if a spilled GLM config is run
#                        there, ab applies as always (BIN/CFG).  Mode: build BUILD_KIND=hip BUILD_ARCH=gfx1201.
#   P40 sm_61          - build only: GLM runs on a P40 with its own kernels (MODELS.md #212) but has no
#                        served SPEEDS.md row.  The port is host-side C++ - no sm_70+ intrinsic, no CUDA-only
#                        name (tools/check_pre75.py).  Mode: build BUILD_KIND=cuda BUILD_ARCH=61 (a CUDA 12.x
#                        toolkit; CUDA 13 refuses sm_61).
#   Mac Metal          - NOT APPLICABLE: the Metal engine is src/metal/glm_metal* (its own expert handling);
#                        glm_fast_path.cu is not in the Metal build.  Nothing to grade here.
#
# Per class the script prints: EXACTNESS - the two arms' greedy answers: bit-identical, or the first differing
# character + a snippet per question (upstream's caveat: the answers are the same except for which experts the
# CPU lane computes, and with SAGUARO_GLM_CPU_LANE=0 they are bit for bit the same; this tree has no GLM KL
# tool - tools/qfn/kl.py is QFN's - so the diff positions + the tier-diag lines are the evidence), and SPEED
# on vs off - the engine log's per-request stat lines' decode tok/s per arm (the engine's stderr: "glm stat:"
# single-conversation, "glm multi: request N done" multi; the serve DONE lines go to the engine's stdout,
# which serve.server consumes in-process and never mirrors to the log) - plus the TIER EVIDENCE (each arm's
# last "glm tier diag" line: VRAM drops / RAM evictions / demotions - DEMOTE=all moves drops into demotions,
# ADMIT=all keeps the reads that staging would drop).  Verdicts: PASS exit 0; an arm's own reps disagreeing (non-determinism)
# exit 2; anything else exit 1.  A cross-arm answer difference is NOT a failure here - it is the measurement
# the manager grades POS/NEU/NEG into plans/q1/PORT-RESULTS.md (upstream documents the CPU-lane exception).
#
# Usage (env vars, the house card-script way):
#   MODE=ab|build|dry \
#   BIN=<this branch's saguaro-glm> CFG=<the card's GLM config JSON> \
#   [PORT=8094] [OUT=scratch/port-maya-960/out] [REPEATS=2] [MAXNEW=128] [ENVS=""] \
#   [TIER_DIAG=1] [BUILD_KIND=cuda] [BUILD_ARCH=75] [JOBS=16] \
#   ./scratch/port-maya-960/run.sh
#
# ab:   per repetition (REPEATS, default 2) with the arms ALTERNATING (on = SAGUARO_GLM_DEMOTE=all +
#       SAGUARO_GLM_ADMIT=all; off = neither set), one engine start each on a test copy of the card's GLM
#       config (the card's own args kept - the arms differ in the switches and nothing else; exe/log/slot-dir
#       rewritten into a test copy, api_key dropped), a short warm-up request, then two fixed greedy questions
#       (temperature 0, MAXNEW tokens).  SAGUARO_GLM_TIER_DIAG=1 goes into both arms' env (stderr-only
#       counters; TIER_DIAG=0 to skip) so the script can print each arm's tier line.  ENVS adds KEY=VALUE
#       pairs to BOTH arms - e.g. ENVS="SAGUARO_GLM_RAM_EVICT=lru" reproduces upstream's measured triple (they
#       pair the two new switches with RAM_EVICT=lru).
# build: a fresh cmake configure + build of the maya target (saguaro-glm) into OUT/build-<kind>-<arch> under
#       nice -n 19 (the PR ships no test target; cuda: ARCH 75 or 61, hip: gfx1201).  A build only - no GPU
#       is used, no model loaded.
# dry:  prints every command the modes would run and runs nothing.
#
# The production config JSON is read-only; everything written lands under OUT.  The production port
# (PROD_PORT, default 5812) and an occupied port are refused.  Needs: for ab, the GLM model set up (CFG),
# curl, a python (the install's .venv when present); for build, the toolchain.
# NEVER run the ab mode on a worktree box: it loads a model on a card.

set -eu
(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) \
  || { echo "needs bash >= 4.4 (empty-array expansion under set -u)" >&2; exit 1; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
. tools/card_tests/health.sh

MODE=${MODE:?MODE=ab|build|dry}
OUT=${OUT:-scratch/port-maya-960/out}
PORT=${PORT:-8094}
PROD_PORT=${PROD_PORT:-5812}
PYTHON=${PYTHON:-$([ -x /opt/llm/saguaro/.venv/bin/python ] && echo /opt/llm/saguaro/.venv/bin/python || echo python3)}
CFG=${CFG:-}
BIN=${BIN:-}
REPEATS=${REPEATS:-2}
MAXNEW=${MAXNEW:-128}
ENVS=${ENVS:-}
TIER_DIAG=${TIER_DIAG:-1}
BUILD_KIND=${BUILD_KIND:-cuda}
BUILD_ARCH=${BUILD_ARCH:-75}
JOBS=${JOBS:-16}

case "$OUT" in ""|.|..) echo "OUT wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
[ "$PORT" != "$PROD_PORT" ] || { echo "refusing the production port $PROD_PORT"; exit 1; }

port_pids() {
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}
SRV_PID=""
cleanup() {
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}
trap cleanup EXIT

fail() { echo "FAIL: $*" >&2; exit 1; }

# the two fixed greedy questions (tools/card_tests/dflash_vs_mtp.py's pair)
Q1='Write a Python function `fizzbuzz(n)` that returns a list of the strings for 1..n (multiples of 3 -> "Fizz", of 5 -> "Buzz", of both -> "FizzBuzz"). Code only.'
Q2='In two sentences, what does a graphics card'"'"'s VRAM do, and why does a large language model care?'

# write a test copy of the card's config: exe -> $3, log -> $4, slot dir under $5, api_key dropped, and the
# arm's switches (+ any extra KEY=VALUE) into its "env".  The card's own args are kept: the arms differ in
# the switches and in nothing else.
write_test_config() {   # write_test_config <src cfg> <dst cfg> <exe> <engine log> <session dir> <extra env...>
    "$PYTHON" - "$@" <<'PY'
import json, sys
src, dst, exe, log, sess = sys.argv[1:6]
extra = dict(kv.split("=", 1) for kv in sys.argv[6:])
cfg = json.load(open(src, encoding="utf-8"))
cfg["exe"] = exe
cfg["log"] = log
cfg.pop("api_key", None)
env = cfg.setdefault("env", {})
slot = [k for k in env if k.endswith("_SLOT_DIR")]
for k in slot:
    env[k] = sess
if not slot:
    env["SAGUARO_GLM_SLOT_DIR"] = sess
env.update(extra)
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PY
}

# warn about a config env that keeps the switches inert or changes the exactness expectation
warn_inert() {   # warn_inert <cfg json>
    "$PYTHON" - "$1" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
env = cfg.get("env") or {}
WARN = {
    "SAGUARO_GLM_COMPLETE_POOL": "the whole pool is in VRAM: no expert spills, DEMOTE/ADMIT never fire",
    "SAGUARO_GLM_RAM_RESIDENT": "RAM-resident mode: nothing drops to disk and the demotion path is skipped (resident skips); DEMOTE/ADMIT stay idle",
    "SAGUARO_GLM_DISK_SKIP_W": "Turbo disk-skip on: misses are left out of the token, so fewer reads reach the RAM tier",
    "SAGUARO_GLM_MISS_SKIP_W": "Turbo miss-skip on: misses are left out of the token, so fewer reads reach the RAM tier",
}
for k, why in WARN.items():
    v = str(env.get(k, ""))
    if v not in ("", "0"):
        print(f"WARN: the config's env sets {k}={v} - {why}")
if str(env.get("SAGUARO_GLM_CPU_LANE", "")) == "0":
    print("NOTE: SAGUARO_GLM_CPU_LANE=0 - upstream: with the CPU lane off the answers are bit for bit the")
    print("      same with the switches on; a difference here would be unexpected (grade it as such)")
print("NOTE: the switches fire only where experts spill (the pack larger than VRAM + the RAM tier);")
print("      the tier-diag lines below show whether they fired at all")
PY
}

ask_greedy() {
    "$PYTHON" - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, urllib.request
port, prompt_file, max_new, model = sys.argv[1:5]
body = {"model": model, "temperature": 0, "max_tokens": int(max_new),
        "messages": [{"role": "user", "content": open(prompt_file, encoding="utf-8").read()}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=3600) as r:
    reply = json.loads(r.read())
ch = (reply.get("choices") or [{}])[0]
sys.stdout.write((ch.get("message") or {}).get("content") or "")
PY
}

model_id() {
    "$PYTHON" - "$1" <<'PY'
import json, sys, urllib.request
print(json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/v1/models"))["data"][0]["id"])
PY
}

wait_ready() {   # wait_ready <engine log>: poll /health until ready; fail on "failed" or a dead server
    local ELOG=$1 i st
    for i in $(seq 1 240); do
        st=$(health_status "$PORT")
        [ "$st" = ready ] && return 0
        [ "$st" = failed ] && fail "the model failed to load - /health says so; log tail: $(tail -5 "$ELOG" 2>/dev/null)"
        kill -0 "$SRV_PID" 2>/dev/null || fail "the server died while loading; see $OUT/serve.log"
        sleep 5
    done
    fail "no /health after 20 min"
}

stop_server() {
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    local i
    for i in $(seq 1 60); do
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    [ -z "$(port_pids)" ] || fail "port $PORT stayed held - an engine child did not go"
}

# one engine run of one arm over the two questions; prints the two questions' decode tok/s (the engine's own
# per-request decode lines on its stderr - "glm stat: decode X ms/tok (Y tok/s)" single-conversation, the
# default, or "glm multi: request N done (...): ... (Z tok/s)" with SAGUARO_GLM_SEQS>1 - which serve.server
# redirects to the engine log; the serve DONE lines go to the engine's stdout, consumed in-process, and never
# reach the log) and writes the answers to $OUT/ans_<arm>_<rep>_q<1|2>.txt
run_arm() {   # run_arm <arm: on|off> <rep>
    local ARM=$1 REP=$2
    local CFG_T=$OUT/config_${ARM}_${REP}.json ELOG=$OUT/engine_${ARM}_${REP}.log SESS=$OUT/sessions_${ARM}_${REP}
    mkdir -p "$SESS"
    local -a ARM_ENV=()
    if [ "$ARM" = on ]; then
        ARM_ENV=(SAGUARO_GLM_DEMOTE=all SAGUARO_GLM_ADMIT=all)
    fi
    if [ "$TIER_DIAG" != 0 ]; then
        ARM_ENV+=(SAGUARO_GLM_TIER_DIAG=1)
    fi
    local -a EXTRA=()
    [ -n "$ENVS" ] && read -r -a EXTRA <<< "$ENVS"
    write_test_config "$CFG" "$CFG_T" "$BIN" "$ELOG" "$SESS" ${ARM_ENV[@]+"${ARM_ENV[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} \
        || fail "could not write the test config for $ARM rep $REP"
    [ -z "$(port_pids)" ] || fail "port $PORT is held by $(port_pids | tr '\n' ' ') - stop whatever is on it first"
    : > "$ELOG"   # serve.server APPENDS to the engine log: a re-run with the same OUT would otherwise stack
                  # the previous run's stat lines on top and the warm-up skip below would grab stale ones
    nohup "$PYTHON" -m serve.server --config "$CFG_T" --port "$PORT" >>"$OUT/serve.log" 2>&1 &
    SRV_PID=$!
    echo "  [$ARM rep $REP] server pid $SRV_PID on :$PORT (loading the model ...)" >&2
    wait_ready "$ELOG"
    local MODEL
    MODEL=$(model_id "$PORT") || fail "no model id on :$PORT"
    printf 'Reply with the word OK.' > "$OUT/prompt_warm.txt"
    ask_greedy "$PORT" "$OUT/prompt_warm.txt" 8 "$MODEL" >/dev/null || fail "warm-up failed ($ARM rep $REP)"
    local q
    for q in 1 2; do
        if [ $q = 1 ]; then printf '%s' "$Q1" > "$OUT/prompt_q1.txt"; else printf '%s' "$Q2" > "$OUT/prompt_q2.txt"; fi
        ask_greedy "$PORT" "$OUT/prompt_q${q}.txt" "$MAXNEW" "$MODEL" \
            > "$OUT/ans_${ARM}_${REP}_q${q}.txt" || fail "question $q failed ($ARM rep $REP)"
    done
    stop_server
    "$PYTHON" - "$ELOG" <<'PY'
import re, sys
# the engine's own per-request decode lines - on the engine's STDERR, which serve.server redirects to the
# config's log (serve/server.py runs the engine with stdout=PIPE, consumed in-process, and stderr=log), so
# these are what the log holds.  The serve DONE lines do NOT land here: they go to the engine's stdout
# (generate.cpp:2843 single-conversation, :3424 multi), which serve.server never mirrors to the log.
# One line per request in arrival order (warm-up, q1, q2), so the warm-up skip carries over:
#   single conversation (the default, seq_count()=1; generate.cpp:2854):
#     glm stat: decode X ms/tok (Y tok/s) | vram hit ...
#   multi conversation (SAGUARO_GLM_SEQS>1; generate.cpp:3447):
#     glm multi: request N done (finish): X tokens in Y s (Z tok/s), ... running
# (the "glm multi: request N's prompt ... tok/s there" gap line at generate.cpp:4206 does not match: no "done (")
STAT_RE = re.compile(r"^glm stat: decode \d+(?:\.\d+)? ms/tok \((\d+(?:\.\d+)?) tok/s\)")
MULTI_RE = re.compile(r"^glm multi: request \d+ done \([^)]*\): \d+ tokens in \d+(?:\.\d+)? s \((\d+(?:\.\d+)?) tok/s\)")
toks = []
for l in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = STAT_RE.match(l) or MULTI_RE.match(l)
    if m:
        toks.append(m.group(1))
# the warm-up's line first, then the two questions' (a missing line prints nothing; mode_ab shows "?")
for t in toks[1:3]:
    print(f"{float(t):.2f}")
PY
}

# the arm's last cumulative tier-diag line (VRAM drops / RAM evictions / demotions / resident skips + the
# disk reads by cause), or nothing when the run printed none (fewer than 64 boundaries)
tier_line() {   # tier_line <arm> <rep>
    grep "glm tier diag CUDA" "$OUT/engine_$1_$2.log" 2>/dev/null | tail -1 || true
}

mode_ab() {
    [ -n "$BIN" ] && [ -n "$CFG" ] || fail "MODE=ab wants BIN and CFG"
    [ -f "$CFG" ] || fail "no config at $CFG"
    case "$REPEATS" in ""|*[!0-9]*) fail "REPEATS wants a number" ;; esac
    [ "$REPEATS" -ge 1 ] || fail "REPEATS wants at least 1"
    mkdir -p "$OUT"
    warn_inert "$CFG" || true
    echo "== ab: exactness + speed, the arms alternating (GLM keep-paid-experts port: SAGUARO_GLM_DEMOTE=all + SAGUARO_GLM_ADMIT=all vs unset) =="
    local rep arm toks tok1 tok2
    for rep in $(seq 1 "$REPEATS"); do
        for arm in on off; do
            toks=$(run_arm "$arm" "$rep")
            tok1=$(printf '%s\n' "$toks" | sed -n 1p)
            tok2=$(printf '%s\n' "$toks" | sed -n 2p)
            echo "  [$arm rep $rep] decode tok/s: q1 ${tok1:-?}  q2 ${tok2:-?}"
        done
    done
    # determinism: each arm's own reps must agree token for token (greedy; a difference is a real failure -
    # the cross-arm comparison below is the measurement, not this check)
    local q f h arm bad=0
    for arm in on off; do
        for q in 1 2; do
            h=$(sha256sum "$OUT/ans_${arm}_1_q${q}.txt" | awk '{print $1}')
            for f in "$OUT"/ans_${arm}_*_q${q}.txt; do
                [ "$(sha256sum "$f" | awk '{print $1}')" = "$h" ] || { echo "  [$f] differs from ans_${arm}_1_q${q}.txt" >&2; bad=2; }
            done
        done
    done
    [ "$bad" = 0 ] || { echo; echo "FAIL determinism: an arm's own reps disagree - non-determinism, not the port's measurement"; exit 2; }
    # exactness: the two arms' answers (rep 1; the reps agree above)
    local diff_q=0 line_on line_off
    for q in 1 2; do
        if cmp -s "$OUT/ans_on_1_q${q}.txt" "$OUT/ans_off_1_q${q}.txt"; then
            echo "  q${q}: identical on both arms"
        else
            diff_q=1
            line_on=$(head -c 80 "$OUT/ans_on_1_q${q}.txt" | tr '\n' ' ')
            line_off=$(head -c 80 "$OUT/ans_off_1_q${q}.txt" | tr '\n' ' ')
            local n cmp_n
            n=$(wc -c < "$OUT/ans_on_1_q${q}.txt")
            cmp_n=$("$PYTHON" - "$OUT/ans_on_1_q${q}.txt" "$OUT/ans_off_1_q${q}.txt" <<'PY'
import sys
a = open(sys.argv[1], "rb").read()
b = open(sys.argv[2], "rb").read()
i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
print(i)
PY
)
            echo "  q${q}: DIFFERS - first difference at character ${cmp_n} of ${n}; on: ${line_on}... / off: ${line_off}..."
        fi
    done
    # tier evidence: each arm's last cumulative tier-diag line (the last rep's engine)
    local t_on t_off
    t_on=$(tier_line on "$REPEATS")
    t_off=$(tier_line off "$REPEATS")
    echo
    echo "== verdict (grade POS/NEU/NEG into plans/q1/PORT-RESULTS.md) =="
    if [ "$diff_q" = 0 ]; then
        echo "EXACTNESS: bit-identical - every greedy answer identical across all runs of both arms"
        echo "      (the survey's 'same bits' confirmed on this class; with the CPU lane on the residency"
        echo "       shift can still move the last bits - upstream's caveat - and here it did not)"
    else
        echo "EXACTNESS: the arms' answers differ (positions above) - upstream's caveat applies: the answers"
        echo "      are the same except for which experts the CPU lane computes; with SAGUARO_GLM_CPU_LANE=0"
        echo "      they are bit for bit the same.  This tree has no GLM KL tool (tools/qfn/kl.py is QFN's),"
        echo "      so the diff positions + the tier lines below are the exactness evidence."
    fi
    echo "SPEED on vs off: the per-arm decode tok/s above (off vs on).  Upstream: DEMOTE=all alone - GLM-5.3-"
    echo "      Flash UD-IQ3_XXS, 2x RTX 5090, 8 GB pools + 50 GB RAM tier, decode 16.1 -> 18.7 tok/s (disk"
    echo "      0.305 -> 0.236 GB a token), 19.2 with RAM_EVICT=lru; + ADMIT=all - Maya-XS, 60 GB RAM tier,"
    echo "      the three together 9.7 -> 11.7 tok/s (disk 55.4 -> 39.7 reads a token).  A pack that fits the"
    echo "      pool shows NEU by construction (nothing spills)."
    echo "TIER EVIDENCE (the switches' effect on residency; identical lines = the config is not spilling):"
    echo "      off: ${t_off:-<no tier-diag line - fewer than 64 boundaries; raise MAXNEW or TIER_DIAG_EVERY>}"
    echo "      on:  ${t_on:-<no tier-diag line - fewer than 64 boundaries; raise MAXNEW or TIER_DIAG_EVERY>}"
    if [ -n "$t_on" ] && [ "$t_on" = "$t_off" ]; then
        echo "      WARN: the two arms' tier lines are identical - the switches changed nothing; check the"
        echo "            config spills (the pool holds every expert on a pack that fits)"
    fi
}

mode_build() {
    mkdir -p "$OUT"
    local BD=$OUT/build-${BUILD_KIND}-${BUILD_ARCH}
    echo "== build: maya (saguaro-glm), ${BUILD_KIND} arch ${BUILD_ARCH} (a build only - no GPU is used, no model loaded) =="
    local -a conf=(cmake -G Ninja -S . -B "$BD" -DCMAKE_BUILD_TYPE=Release)
    local -a bld
    if [ "$BUILD_KIND" = cuda ]; then
        conf+=(-DMAYA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${BUILD_ARCH}")
        bld=(cmake --build "$BD" --target maya -j "$JOBS")
        [ "$BUILD_ARCH" = 61 ] && echo "  note: a CUDA 12.x toolkit builds sm_61; CUDA 13 refuses it"
    elif [ "$BUILD_KIND" = hip ]; then
        conf+=(-DMAYA_ENABLE_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=${BUILD_ARCH}")
        bld=(cmake --build "$BD" --target maya -j "$JOBS")
    else
        fail "BUILD_KIND wants cuda or hip"
    fi
    echo "  ${conf[*]}"
    echo "  ${bld[*]}"
    nice -n 19 "${conf[@]}" || fail "the ${BUILD_KIND} configure failed"
    nice -n 19 "${bld[@]}" || fail "the ${BUILD_KIND} build failed"
    echo "  PASS: built for ${BUILD_KIND} arch ${BUILD_ARCH}"
    if [ "$BUILD_KIND" = hip ]; then
        echo "      (the ported host-side tier code compiles under ROCm - the same .cu sources; GLM is not"
        echo "       served on this class, so no exactness/speed applies; run ab there only with a spilled GLM config)"
    else
        echo "      (run MODE=ab BIN=$BD/maya CFG=<the card's GLM config> on the card for the A/B)"
    fi
}

mode_dry() {
    echo "== dry: the commands each mode would run (nothing is run) =="
    echo "ab:      for rep in 1..$REPEATS, arm in on,off alternating:"
    echo "         serve.server --config \$OUT/config_<arm>_<rep>.json --port $PORT   (test copy of CFG:"
    echo "         exe=<BIN>, log+slot-dir under \$OUT, api_key dropped, env += SAGUARO_GLM_DEMOTE=all"
    echo "         SAGUARO_GLM_ADMIT=all (on arm only) + SAGUARO_GLM_TIER_DIAG=1 + ENVS;"
    echo "         the card's own args kept)"
    echo "         warm-up 8 tokens, then the two fixed greedy questions at MAXNEW=$MAXNEW;"
    echo "         determinism across each arm's reps (exit 2 on any difference), the arms' answers compared"
    echo "         (a difference is reported, not failed - upstream's CPU-lane caveat), the engine log's"
    echo "         per-request stat-line tok/s per arm (the engine's stderr; DONE goes to its stdout),"
    echo "         the last 'glm tier diag' line per arm"
    echo "build:   cmake -G Ninja -S . -B \$OUT/build-<kind>-<arch> -DCMAKE_BUILD_TYPE=Release"
    echo "         -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$BUILD_ARCH   (cuda: --target maya)"
    echo "         -DMAYA_ENABLE_HIP=ON -DCMAKE_HIP_ARCHITECTURES=$BUILD_ARCH      (hip:  --target maya)"
    echo "         each under nice -n 19"
}

case "$MODE" in
    ab)    mode_ab ;;
    build) mode_build ;;
    dry)   mode_dry ;;
    *)     echo "unknown MODE=$MODE (ab|build|dry)"; exit 1 ;;
esac