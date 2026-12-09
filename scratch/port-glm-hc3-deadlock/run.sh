#!/usr/bin/env bash
# scratch/port-glm-hc3-deadlock/run.sh - the manager's card script for the GLM hc3 cooperative-launch port
# (upstream PR #1545 / 303c5e839 + 7dfbda196, freeze-1447: the hc2/hc3/hc3_rows grid spin barrier now launches
# only via cudaLaunchCooperativeKernel, refusing a grid it cannot make fully coresident and falling back to the
# barrier-free hc_kernel - the deadlock that pinned a card at 100% and wedged the host in draft_finish cannot
# recur; the kernel bodies are untouched, so a launch that succeeds is bit-identical to the old path).
#
# HOST CLASSES this port touches (PLAN-port-glm-hc3-deadlock.md, the 12-07 rule):
#   T4 sm_75 (4x)      - the primary class: GLM DFlash2 is served here (docs/SPEEDS.md 17.3/364 row).
#                        Modes: ab (exactness + speed), stress (the deadlock scenario), test (the bitwise test).
#   RX 9070 XT gfx1201 - build only: GLM is not served there (docs/SPEEDS.md's GLM column is empty), so there is
#                        no exactness/speed to print; the build proves the hip_compat mapping (step 1) compiles
#                        under ROCm's clang - the break upstream's own commit 1 had. Mode: build BUILD_KIND=hip.
#   P40 sm_61          - build only: GLM is not served there either; the change is arch-neutral (cooperative
#                        launch is sm_60+). Mode: build BUILD_KIND=cuda BUILD_ARCH=61 (a CUDA 12.x toolkit;
#                        CUDA 13 refuses sm_61).
#   Mac Metal          - NOT APPLICABLE: the port is CUDA/HIP sources only; the Metal path is untouched.
#
# Per class the script prints: exactness (the greedy answers identical across the pre-port and post-port
# binaries - the port has no switch, so "on vs off" is before vs after) and speed (the DONE lines' decode
# tok/s per arm). Verdicts: PASS exit 0, exactness falsified exit 2, anything else exit 1.
#
# Usage (env vars, the house card-script way):
#   MODE=ab|stress|test|build|dry \
#   BIN_BEFORE=<saguaro/dev build's saguaro-glm> BIN_AFTER=<this branch's saguaro-glm> \
#   CFG=<the card's GLM config JSON> [PORT=8093] [OUT=scratch/port-glm-hc3-deadlock/out] \
#   [REPEATS=2] [MAXNEW=128] [ROUNDS=3] [PAR=4] [STRESS_MAXNEW=512] [ALLOW_BEFORE_STRESS=0] \
#   [BUILD_DIR=scratch/build-port-glm-hc3] [BUILD_KIND=cuda] [BUILD_ARCH=75] \
#   ./scratch/port-glm-hc3-deadlock/run.sh
#
# ab: per repetition (REPEATS, default 2) with the arms ALTERNATING, one engine start each on the card's config
#     (its args kept - the only difference between arms is the binary; exe/log/slot-dir rewritten into a test
#     copy, api_key dropped), a short warm-up request (the first of a fresh engine pays the graph builds), then
#     two fixed greedy questions (the dflash_vs_mtp pair, temperature 0, MAXNEW tokens). The greedy answers must
#     be identical across every run of both arms (exit 2 if any differs); the per-arm decode tok/s come from the
#     engine's own DONE lines. The post-port engines' logs are also searched for "cooperative launch refused" -
#     a refusal on an idle card means the fallback ran, which the manager should know about.
# stress: the deadlock scenario (REPORT-up-maya-1207.md's S8: "hc3 deadlock stress with DFlash2 ON, long decode
#     + cancel storm"): ROUNDS x PAR concurrent long requests (STRESS_MAXNEW), the first half's clients killed
#     mid-stream (the cancel storm), then a health poll and one final short question that must be answered. The
#     POST-port binary only unless ALLOW_BEFORE_STRESS=1 - the pre-port binary is exactly the one that can pin
#     the card and hang (upstream #1447), so running it is the manager's explicit choice.
# test: ctest -R glm_rows_kernels_test from BUILD_DIR (the repo's own bitwise test: hc_rows' one-launch rows vs
#     hc() a row - the port's bit-identity claim on the card). BUILD_DIR must be configured -DMAYA_BUILD_TESTS=ON.
# build: a fresh cmake configure + build of the maya target (saguaro-glm) into OUT/build-<kind>-<arch>:
#     BUILD_KIND=cuda BUILD_ARCH=75 (or 61 with a CUDA 12.x toolkit) / BUILD_KIND=hip BUILD_ARCH=gfx1201.
#     No GPU is used by a build; no model is loaded.
# dry: prints every command the modes would run and runs nothing.
#
# The production config JSON is read-only; everything written lands under OUT. The production port (PROD_PORT,
# default 5812) and an occupied port are refused. Needs: the GLM model set up (CFG), curl, a python (the
# install's .venv when present), and for stress/test the card itself.

set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
. tools/card_tests/health.sh

MODE=${MODE:?MODE=ab|stress|test|build|dry}
OUT=${OUT:-scratch/port-glm-hc3-deadlock/out}
PORT=${PORT:-8093}
PROD_PORT=${PROD_PORT:-5812}
PYTHON=${PYTHON:-$([ -x /opt/llm/saguaro/.venv/bin/python ] && echo /opt/llm/saguaro/.venv/bin/python || echo python3)}
CFG=${CFG:-}
BIN_BEFORE=${BIN_BEFORE:-}
BIN_AFTER=${BIN_AFTER:-}
REPEATS=${REPEATS:-2}
MAXNEW=${MAXNEW:-128}
ROUNDS=${ROUNDS:-3}
PAR=${PAR:-4}
STRESS_MAXNEW=${STRESS_MAXNEW:-512}
ALLOW_BEFORE_STRESS=${ALLOW_BEFORE_STRESS:-0}
BUILD_DIR=${BUILD_DIR:-scratch/build-port-glm-hc3}
BUILD_KIND=${BUILD_KIND:-cuda}
BUILD_ARCH=${BUILD_ARCH:-75}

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

# write a test copy of the card's config: exe -> $3, log -> $4, slot dir under $5, api_key dropped.
# The card's own args are kept: the arms differ in the binary and in nothing else.
write_test_config() {   # write_test_config <src cfg> <dst cfg> <exe> <engine log> <session dir>
    "$PYTHON" - "$1" "$2" "$3" "$4" "$5" <<'PY'
import json, sys
src, dst, exe, log, sess = sys.argv[1:6]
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
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
PY
}

# one greedy chat-completions request; the answer text on stdout. $1 port, $2 prompt file, $3 max_new, $4 model id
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
# DONE lines) and writes the answers to $OUT/ans_<arm>_<rep>_q<1|2>.txt
run_arm() {   # run_arm <arm: before|after> <rep> <bin>
    local ARM=$1 REP=$2 BIN=$3
    local CFG_T=$OUT/config_${ARM}_${REP}.json ELOG=$OUT/engine_${ARM}_${REP}.log SESS=$OUT/sessions_${ARM}_${REP}
    mkdir -p "$SESS"
    write_test_config "$CFG" "$CFG_T" "$BIN" "$ELOG" "$SESS" || fail "could not write the test config for $ARM rep $REP"
    [ -z "$(port_pids)" ] || fail "port $PORT is held by $(port_pids | tr '\n' ' ') - stop whatever is on it first"
    nohup "$PYTHON" -m serve.server --config "$CFG_T" --port "$PORT" >>"$OUT/serve.log" 2>&1 &
    SRV_PID=$!
    echo "  [$ARM rep $REP] server pid $SRV_PID on :$PORT (loading the model ...)"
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
# DONE generated prompt_tokens prompt_ms decode_ms finish accepted offered reused [...]
DONE_RE = re.compile(r"^DONE\s+(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\d+)\s+(\d+)")
done = [DONE_RE.match(l) for l in open(sys.argv[1], encoding="utf-8", errors="replace")]
done = [m for m in done if m]
# the warm-up's DONE line first, then the two questions': tok/s = generated / (decode_ms / 1000)
for m in done[1:3]:
    gen, dec = int(m.group(1)), float(m.group(4))
    print(f"{gen / (dec / 1000.0):.2f}" if dec else "n/a")
PY
}

mode_ab() {
    [ -n "$BIN_BEFORE" ] && [ -n "$BIN_AFTER" ] || fail "MODE=ab wants BIN_BEFORE and BIN_AFTER"
    [ -n "$CFG" ] || fail "MODE=ab wants CFG (the card's GLM config JSON)"
    case "$REPEATS" in ""|*[!0-9]*) fail "REPEATS wants a number" ;; esac
    [ "$REPEATS" -ge 1 ] || fail "REPEATS wants at least 1"
    mkdir -p "$OUT"
    echo "== ab: exactness + speed, the arms alternating (GLM hc3 cooperative-launch port, T4 sm_75 class) =="
    local rep arm bin toks tok1 tok2
    for rep in $(seq 1 "$REPEATS"); do
        for arm in before after; do
            bin=$BIN_BEFORE
            [ "$arm" = after ] && bin=$BIN_AFTER
            toks=$(run_arm "$arm" "$rep" "$bin")
            tok1=$(printf '%s\n' "$toks" | sed -n 1p)
            tok2=$(printf '%s\n' "$toks" | sed -n 2p)
            echo "  [$arm rep $rep] decode tok/s: q1 ${tok1:-?}  q2 ${tok2:-?}"
        done
    done
    # the exactness verdict: every answer identical across every run of both arms
    local h1 h2 f bad=0
    h1=$(sha256sum "$OUT/ans_before_1_q1.txt" | awk '{print $1}')
    h2=$(sha256sum "$OUT/ans_before_1_q2.txt" | awk '{print $1}')
    for f in "$OUT"/ans_*.txt; do
        case "$f" in
            *_q1.txt) [ "$(sha256sum "$f" | awk '{print $1}')" = "$h1" ] || bad=1 ;;
            *_q2.txt) [ "$(sha256sum "$f" | awk '{print $1}')" = "$h2" ] || bad=1 ;;
        esac
    done
    # the post-port logs' evidence: did the cooperative launch ever get refused on this card?
    local refused
    refused=$(cat "$OUT"/engine_after_*.log 2>/dev/null | grep -c "cooperative launch refused" || true)
    echo
    echo "== verdict (T4 sm_75 class) =="
    if [ "$bad" = 0 ]; then
        echo "PASS exactness: every greedy answer identical across all runs of both arms"
        echo "      (the port has no switch: a successful cooperative launch runs the identical kernel on the"
        echo "       identical grid, so the tokens cannot move; the fallback only replaces a deadlock)"
    else
        echo "FAIL exactness: an answer differs between the arms or across runs - the port's claim is falsified"
    fi
    echo "      cooperative-launch refusals seen on this card: ${refused:-0} (0 = the coop path always ran)"
    echo "      speed: per-arm decode tok/s above (before vs after; the coop launch adds a host-side API call per"
    echo "      hc launch - the delta is the port's speed cost, expected ~0)"
    [ "$bad" = 0 ] || exit 2
}

mode_stress() {
    [ -n "$BIN_AFTER" ] || fail "MODE=stress wants BIN_AFTER"
    if [ "$ALLOW_BEFORE_STRESS" = 1 ] && [ -z "$BIN_BEFORE" ]; then
        fail "ALLOW_BEFORE_STRESS=1 wants BIN_BEFORE too"
    fi
    [ -n "$CFG" ] || fail "MODE=stress wants CFG"
    mkdir -p "$OUT"
    local arms=after
    [ "$ALLOW_BEFORE_STRESS" = 1 ] && arms="before after"
    echo "== stress: the deadlock scenario (DFlash2 ON per the config; long decode + cancel storm) =="
    if [ "$ALLOW_BEFORE_STRESS" = 1 ]; then
        echo "  WARNING: the PRE-port binary is included (ALLOW_BEFORE_STRESS=1) - it is exactly the one that can"
        echo "           pin the card at 100% and hang (upstream #1447). Watch the card; Ctrl-C recovers the host"
    fi
    # the storm's client: one long greedy request, answer to /dev/null (the point is the engine, not the answer)
    cat > "$OUT/stress_client.py" <<'PY'
import json, sys, urllib.request
port, prompt_file, max_new, model = sys.argv[1:5]
body = {"model": model, "temperature": 0, "max_tokens": int(max_new),
        "messages": [{"role": "user", "content": open(prompt_file, encoding="utf-8").read()}]}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
urllib.request.urlopen(req, timeout=3600).read()
PY
    local arm
    for arm in $arms; do
        local bin=$BIN_AFTER
        [ "$arm" = before ] && bin=$BIN_BEFORE
        local CFG_T=$OUT/config_stress_${arm}.json ELOG=$OUT/engine_stress_${arm}.log SESS=$OUT/sessions_stress_${arm}
        mkdir -p "$SESS"
        write_test_config "$CFG" "$CFG_T" "$bin" "$ELOG" "$SESS" || fail "could not write the stress config for $arm"
        [ -z "$(port_pids)" ] || fail "port $PORT is held"
        nohup "$PYTHON" -m serve.server --config "$CFG_T" --port "$PORT" >>"$OUT/serve.log" 2>&1 &
        SRV_PID=$!
        echo "  [$arm] server pid $SRV_PID on :$PORT (loading ...)"
        wait_ready "$ELOG"
        local MODEL
        MODEL=$(model_id "$PORT") || fail "no model id on :$PORT"
        printf 'Count from 1 to 300 slowly, one number per line, thinking about each number first. Start.' \
            > "$OUT/prompt_stress.txt"
        printf 'Reply in exactly one sentence: what is a grid barrier?' > "$OUT/prompt_stress_final.txt"
        local round par half pid pids
        for round in $(seq 1 "$ROUNDS"); do
            pids=()
            for par in $(seq 1 "$PAR"); do
                "$PYTHON" "$OUT/stress_client.py" "$PORT" "$OUT/prompt_stress.txt" "$STRESS_MAXNEW" "$MODEL" \
                    >/dev/null 2>&1 &
                pids+=($!)
            done
            # the cancel storm: half the round's clients die mid-stream
            sleep 3
            half=$(( PAR / 2 ))
            for par in $(seq 1 "$half"); do
                pid=${pids[$((par - 1))]}
                [ -n "$pid" ] && kill "$pid" 2>/dev/null || true
            done
            for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
            echo "  [$arm] round $round done (the first $half clients cut mid-stream)"
        done
        # the engine must still be alive and answering
        local i st2
        st2=loading
        for i in $(seq 1 60); do
            st2=$(health_status "$PORT")
            [ "$st2" = ready ] && break
            sleep 2
        done
        [ "$st2" = ready ] || fail "the engine stopped answering /health after the storm ($arm) - the deadlock is back"
        ask_greedy "$PORT" "$OUT/prompt_stress_final.txt" 64 "$MODEL" \
            > "$OUT/ans_stress_final_${arm}.txt" || fail "the final question after the storm was not answered ($arm)"
        echo "  [$arm] final answer after the storm: $(head -c 100 "$OUT/ans_stress_final_${arm}.txt")"
        stop_server
        local refused
        refused=$(grep -c "cooperative launch refused" "$ELOG" 2>/dev/null || true)
        echo "  [$arm] PASS: the engine survived the storm and answered; cooperative-launch refusals: ${refused:-0}"
    done
    echo "== verdict: the post-port engine took the storm (a deadlock would have pinned the card and stopped /health) =="
}

mode_test() {
    mkdir -p "$OUT"
    echo "== test: the repo's own bitwise test on the card (hc_rows' one-launch rows vs hc() a row) =="
    [ -d "$BUILD_DIR" ] || fail "BUILD_DIR $BUILD_DIR does not exist (configure it with -DMAYA_BUILD_TESTS=ON)"
    echo "  ctest --test-dir $BUILD_DIR -R ^glm_rows_kernels_test$ --output-on-failure"
    ctest --test-dir "$BUILD_DIR" -R "^glm_rows_kernels_test$" --output-on-failure \
        || fail "glm_rows_kernels_test failed - the port's bit-identity claim is falsified on this card"
    echo "  PASS: glm_rows_kernels_test (the cooperative-launch rows produce hc()'s bits)"
}

mode_build() {
    mkdir -p "$OUT"
    local BD=$OUT/build-${BUILD_KIND}-${BUILD_ARCH}
    echo "== build: saguaro-glm, ${BUILD_KIND} arch ${BUILD_ARCH} (a build only - no GPU is used, no model loaded) =="
    local -a conf=(cmake -G Ninja -S . -B "$BD" -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON)
    if [ "$BUILD_KIND" = cuda ]; then
        conf+=(-DMAYA_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=${BUILD_ARCH}")
        [ "$BUILD_ARCH" = 61 ] && echo "  note: a CUDA 12.x toolkit builds sm_61; CUDA 13 refuses it"
    elif [ "$BUILD_KIND" = hip ]; then
        conf+=(-DMAYA_ENABLE_HIP=ON "-DCMAKE_HIP_ARCHITECTURES=${BUILD_ARCH}")
    else
        fail "BUILD_KIND wants cuda or hip"
    fi
    local -a bld=(cmake --build "$BD" --target maya -j 16)
    echo "  ${conf[*]}"
    echo "  ${bld[*]}"
    nice -n 19 "${conf[@]}" || fail "the ${BUILD_KIND} configure failed"
    nice -n 19 "${bld[@]}" || fail "the ${BUILD_KIND} build failed"
    echo "  PASS: saguaro-glm built for ${BUILD_KIND} arch ${BUILD_ARCH}"
    if [ "$BUILD_KIND" = hip ]; then
        echo "      (the hip_compat mapping compiles under ROCm - the break upstream's commit 1 had;"
        echo "       GLM is not served on this class, so no exactness/speed applies)"
    fi
}

mode_dry() {
    echo "== dry: the commands each mode would run (nothing is run) =="
    echo "ab:    for rep in 1..$REPEATS, arm in before,after alternating:"
    echo "         serve.server --config \$OUT/config_<arm>_<rep>.json --port $PORT   (test copy of CFG:"
    echo "         exe=<BIN>, log+slot-dir under \$OUT, api_key dropped; the card's own args kept)"
    echo "         warm-up 8 tokens, then the two fixed greedy questions at MAXNEW=$MAXNEW;"
    echo "         answers compared across all runs (exit 2 on any difference), DONE-line tok/s per arm"
    echo "stress: $ROUNDS rounds x $PAR concurrent $STRESS_MAXNEW-token requests, the first half's clients cut"
    echo "         mid-stream, then /health + one final question (post-port binary only unless ALLOW_BEFORE_STRESS=1)"
    echo "test:    ctest --test-dir $BUILD_DIR -R ^glm_rows_kernels_test$ --output-on-failure"
    echo "build:   cmake -G Ninja -S . -B \$OUT/build-<kind>-<arch> ... + cmake --build ... --target maya"
}

case "$MODE" in
    ab)     mode_ab ;;
    stress) mode_stress ;;
    test)   mode_test ;;
    build)  mode_build ;;
    dry)    mode_dry ;;
    *)      echo "unknown MODE=$MODE (ab|stress|test|build|dry)"; exit 1 ;;
esac