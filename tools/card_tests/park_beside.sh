#!/usr/bin/env bash
# tools/card_tests/park_beside.sh - T4 card test: does a decoding chat KEEP STREAMING while another
# conversation gets parked beside it?  (S7/S8 moved a conversation's park/restore off the serve thread -
# ref/REPORT-s7-mm3-park-offthread.md, ref/REPORT-s8-ds4-park-offthread.md.  Their unmeasured claim is exactly
# this: the queued card reads and the park's file write now run while another conversation decodes.)
#
# The run, once per arm (in the style of park.sh): a TEST COPY of the newest saguaro-<model>.json (or CFG=),
# its own PORT (default 8093), its own --session-dir and its own logs under --out - the install's files are
# only read.  The model loads ONCE per arm.  Conversation A: a prompt of SIZE tokens (default 16000, built by
# tools/card_tests/park_build.py so the size is measured, not guessed), answered briefly.  Conversation B: a
# short prompt with a LONG streamed answer (max_tokens 600, stream=true); park_beside_stream.py times every
# token and, the moment B's first TRIGGER (50) tokens have landed, sends conversation C from a side thread - a
# third conversation the engine must make room for, which is where A gets set aside (an engine that parks only
# at the switch parks A on the way in already; C then restores nothing until A is re-sent, so A is re-sent
# after C: that is its restore).  Then the arm stops and the helper reports B's max / p99 inter-token gap
# during the park window against before it, the log lines that prove which path ran, and A's reused tokens.
#
# ARMS="on off" (the default): two arms in one invocation, each a fresh load.  The off arm sets
# SAGUARO_DS4_PARK_GB=0 (ds4) or SAGUARO_MM3_PARK_MB=0 (mm3) in the test copy's env, which is the escape hatch
# both reports document - the park back on the serve thread.  PASS (verdict at the end): the on arm's max
# inter-token gap is well below the off arm's (below GAP_RATIO times it, both printed) AND A restored.
#
# The engine kind comes from the config's exe: only ds4 and mm3 have the off-thread park this tests; any
# other engine is refused politely.  SAGUARO_TEST_EXE= runs a built engine instead of the installed one.
# Everything writes under --out; on exit whatever still holds the port is killed (the engine child outlives
# its launcher).
#
#   ./tools/card_tests/park_beside.sh                                   # port 8093, SIZE 16000, both arms
#   ARMS=on SIZE=30000 ./tools/card_tests/park_beside.sh --out scratch/pb-1
#   CFG=saguaro-some.json PORT=8095 SAGUARO_TEST_EXE=build/qfn/saguaro-ds4 ./tools/card_tests/park_beside.sh
#
# Needs: the model already set up, curl + a python (the install's .venv is used when present), a loaded card.
# The parsing/stats half is unit-tested without a GPU by tools/card_tests/test_park_beside.py.
set -eu
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
OUT=scratch/park-beside-card
while [ $# -gt 0 ]; do
    case "$1" in
        --out) OUT=${2:?--out wants a folder}; shift 2 ;;
        *) echo "unknown argument: $1 (see the header)"; exit 1 ;;
    esac
done
case "$OUT" in ""|.|..) echo "--out wants a dedicated folder, not '$OUT'"; exit 1 ;; esac
PORT=${PORT:-8093}
SIZE=${SIZE:-16000}                  # conversation A's prompt, measured by park_build.py
ARMS=${ARMS:-"on off"}               # "on" = the engine's own park setting, "off" = the inline park
TRIGGER=${TRIGGER:-50}               # B's tokens before C goes in (C must arrive mid-stream, not at token 1)
B_MAX_TOKENS=${B_MAX_TOKENS:-600}    # B's long streamed answer
GAP_RATIO=${GAP_RATIO:-0.6}          # PASS: on arm's max gap below GAP_RATIO times the off arm's
PY=${PY:-$([ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)}
HELPER="$(dirname "$0")/park_beside_stream.py"
. "$(dirname "$0")/health.sh"        # readiness: ready / loading / failed (PLAN-p124t2)
WORK=$OUT
CFG_SRC=${CFG:-$(ls -t saguaro-*.json 2>/dev/null | head -1 || true)}
[ -n "$CFG_SRC" ] || { echo "no saguaro-<model>.json here: set the model up first, or point CFG= at the config (see the header)"; exit 1; }
[ -f "$CFG_SRC" ] || { echo "CFG=$CFG_SRC is not a file"; exit 1; }

ENGINE=$("$PY" - "$CFG_SRC" <<'PYEOF'
import json, sys
from pathlib import Path
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
exe = Path(str(cfg.get("exe") or "")).name.lower().replace(".exe", "")
print("ds4" if "ds4" in exe else ("mm3" if "mm3" in exe else "other"))
PYEOF
)
case "$ENGINE" in
    ds4) PARK_OFF=SAGUARO_DS4_PARK_GB=0 ;;   # (S8: 0 spawns no mover thread, slot_save stays synchronous)
    mm3) PARK_OFF=SAGUARO_MM3_PARK_MB=0 ;;   # (S7: 0 turns the background park off, every save inline)
    *)   echo "This test watches the off-thread conversation park (S8 for DeepSeek, S7 for MiniMax).";
         echo "The config $CFG_SRC runs a different engine, and that engine has no such path to measure yet";
         echo "- declining politely. Run it against a ds4 or mm3 config (park.sh is the test for the others).";
         exit 1 ;;
esac

rm -rf "$WORK"; mkdir -p "$WORK"
SRV_PID=""

port_pids() {   # whatever still holds the port (a previous run's engine child outlived its launcher)
    ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE "pid=[0-9]+" | cut -d= -f2
    lsof -nP -t -i "TCP:$PORT" -s TCP:LISTEN 2>/dev/null
    true
}

cleanup() {   # on exit the port is ours again: kill the server and whatever still holds it (its engine child)
    [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null
    for p in $(port_pids); do kill "$p" 2>/dev/null; done
    true
}
trap cleanup EXIT

say() { printf '\n== %s\n' "$*"; }

api() { "$PY" - "$1" <<'PYEOF'
import json, sys, urllib.error, urllib.request
port = int(__import__("os").environ.get("PORT", "8093"))
body = json.dumps(json.load(open(sys.argv[1], encoding="utf-8")), ensure_ascii=False).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code} {e.reason}: {e.read().decode('utf-8', 'replace')}", file=sys.stderr)
    sys.exit(1)
print(out["choices"][0]["message"]["content"])
PYEOF
}

start_copy() {   # $1 arm: test copy of the config (own port/sessions/log; the off arm also gets the park switch)
    local A=$1 LOG=$WORK/$1/engine.log SRV=$WORK/$1/server.log CFG=$WORK/$1/config.json
    mkdir -p "$WORK/$1/sessions"
    "$PY" - "$CFG_SRC" "$CFG" "$PORT" "$WORK/$1/sessions" "$LOG" "${PARK_OFF_ENV:-}" <<'PYEOF'
import json, os, sys
src, dst, port, sess, log, offenv = sys.argv[1:7]
cfg = json.load(open(src, encoding="utf-8"))
args = [a for a in cfg.get("args", [])]
if "--session-dir" in args:                          # the test copy parks its conversations in its own folder
    i = args.index("--session-dir"); args[i + 1] = sess
else:
    env = cfg.setdefault("env", {})                  # (DS4/MM3 name it in the env: *_SLOT_DIR)
    slot = [k for k in env if k.endswith("_SLOT_DIR")]
    for k in slot:
        env[k] = sess
    if not slot:
        args += ["--session-dir", sess]
cfg["args"] = args
cfg["port"] = int(port)
cfg.pop("api_key", None)                             # (a test copy: no key, the readiness poll needs none)
cfg["log"] = log                                     # the engine's stderr: the park lines are read from here
if os.environ.get("SAGUARO_TEST_EXE"):               # a built engine, to test a candidate
    cfg["exe"] = os.environ["SAGUARO_TEST_EXE"]
if offenv:                                           # the off arm: the inline park (S8/S7's escape hatch)
    k, _, v = offenv.partition("=")
    cfg.setdefault("env", {})[k] = v
json.dump(cfg, open(dst, "w", encoding="utf-8"), indent=1)
print(f"test config {dst}: port {port}, sessions {sess}, log {log}, park {offenv or 'the config value'}")
PYEOF
    for _ in $(seq 1 60); do                         # start only on a free port
        [ -z "$(port_pids)" ] && break
        sleep 1
    done
    [ -z "$(port_pids)" ] || { echo "port $PORT is still held by $(port_pids | tr '\n' ' ') - stop the server on it first"; exit 1; }
    say "arm $A: starting the test copy on port $PORT (the model loads - watch $SRV)"
    "$PY" saguaro.py --config "$CFG" --port "$PORT" > "$SRV" 2>&1 &
    SRV_PID=$!
    for _ in $(seq 1 240); do
        case "$(health_status "$PORT")" in
            ready) return 0 ;;
            failed) echo "arm $A: the model failed to load; the last 20 lines of $SRV:"; tail -n 20 "$SRV"; exit 1 ;;
        esac
        kill -0 $SRV_PID 2>/dev/null || { echo "arm $A: the server died while loading; see $SRV"; tail -n 20 "$SRV"; exit 1; }
        sleep 5
    done
    echo "arm $A: the API did not come up in 20 min; see $SRV"; exit 1
}

run_arm() {   # $1 arm: A briefly, B streamed with C fired at token TRIGGER, A re-sent, then stop and report
    local A=$1 LOG=$WORK/$1/engine.log SRV=$WORK/$1/server.log
    say "arm $A: A of $SIZE tokens, B streamed, C at token $TRIGGER, A again"
    start_copy "$A"
    local LOG_FROM SRV_FROM
    LOG_FROM=$(( $(wc -l < "$LOG" 2>/dev/null || echo 0) ))
    SRV_FROM=$(( $(wc -l < "$SRV" 2>/dev/null || echo 0) ))

    PORT=$PORT "$PY" "$(dirname "$0")/park_build.py" "$WORK/$1/a.json"  "$SIZE" "conv-A-$A" \
        "What does this reference say about the weather? Answer in one word."
    A_REPLY=$(PORT=$PORT api "$WORK/$1/a.json" || true)
    [ -n "$A_REPLY" ] || echo "arm $A: WARNING - conversation A got no answer (its size may not fit; see $SRV)"

    PORT=$PORT "$PY" "$(dirname "$0")/park_build.py" "$WORK/$1/b.json" 200 "conv-B-$A" \
        "Write the numbers from 1 to 400, one per line, without skipping any and without stopping early."
    PORT=$PORT "$PY" "$(dirname "$0")/park_build.py" "$WORK/$1/c.json" 200 "conv-C-$A" \
        "This is a brand new conversation. Answer with the single word: here"

    PORT=$PORT "$PY" "$HELPER" stream --body-b "$WORK/$1/b.json" --body-c "$WORK/$1/c.json" \
        --out "$WORK/$1/timings.json" --trigger "$TRIGGER" --max-tokens "$B_MAX_TOKENS" \
        || echo "arm $A: WARNING - B did not stream; the numbers below say what arrived"
    "$PY" - "$WORK/$1/timings.json" <<'PYEOF'
import json, sys
t = json.load(open(sys.argv[1], encoding="utf-8"))
print(f"  C: sent={t['c_fired']} answered={t['c_ok']} {t.get('c_err', '')}")
PYEOF

    PORT=$PORT "$PY" "$(dirname "$0")/park_build.py" "$WORK/$1/a2.json" "$SIZE" "conv-A-$A" \
        "And about the rain? One word." "$A_REPLY"
    PORT=$PORT api "$WORK/$1/a2.json" > /dev/null || echo "arm $A: WARNING - the re-send of A failed to answer"
    sleep 3                                            # let the restore's NOTE lines reach the logs

    say "arm $A: stopping the test copy"               # (the engine's last stderr lines are part of the evidence)
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    sleep 2

    say "arm $A: B's inter-token gaps (the park window opens when C's request was sent)"
    if [ -f "$WORK/$1/timings.json" ]; then
        "$PY" "$HELPER" stats --timings "$WORK/$1/timings.json" --out "$WORK/$1.stats"
    else
        echo "  no timings file - B never reached the stream loop"
    fi

    say "arm $A: the log lines that prove which path ran"
    "$PY" "$HELPER" evidence --engine "$ENGINE" --logs "$LOG" "$SRV" --from "$LOG_FROM" "$SRV_FROM" \
        --out "$WORK/$1.evid"
}

for ARM in $ARMS; do
    case "$ARM" in
        on)  PARK_OFF_ENV="" ;;
        off) PARK_OFF_ENV="$PARK_OFF" ;;
        *)   echo "ARMS wants on/off, not '$ARM'"; exit 1 ;;
    esac
    export PARK_OFF_ENV
    run_arm "$ARM"
done

say "the verdict ($ENGINE, SIZE=$SIZE, TRIGGER=$TRIGGER, B_MAX_TOKENS=$B_MAX_TOKENS)"
if [ -f "$WORK/on.stats" ] && [ -f "$WORK/off.stats" ]; then
    RESTORED=$(grep -E "^restore=" "$WORK/on.evid" 2>/dev/null | cut -d= -f2 || true)
    "$PY" "$HELPER" verdict --on "$WORK/on.stats" --off "$WORK/off.stats" \
        --restored "${RESTORED:-0}" --gap-ratio "$GAP_RATIO"
else
    echo "both arms ('on off' in ARMS) are needed for the PASS comparison; ran: $ARMS"
    echo "per-arm numbers: $(for a in $ARMS; do printf '%s %s ' "$a" "$(grep '^max_gap=' "$WORK/$a.stats" 2>/dev/null || echo no-stats)"; done)"
fi
echo "everything is under $WORK (timings.json, .stats, .evid per arm); the test copy is stopped."
