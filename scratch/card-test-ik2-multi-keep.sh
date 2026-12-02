#!/usr/bin/env bash
# scratch/card-test-ik2-multi-keep.sh - the 1.2.7 multi-keep (the a2 parity audit §4) on the card, engine
# direct (no server, no other conversation): under --parallel a reader that a plain STOP cut keeps what it
# read - READY says `keepread`, the log says the rows stand at the pass it reached, and the SAME prompt sent
# again reads only the rest: its first PP and its DONE report the kept tokens as reused, and the PP lines
# carry the read's own new_read= / read_ms= pair (a2 §4 "S").
#
#   BIN=/path/to/build/saguaro-ik2 MODEL=/path/to/inkling2.gguf scratch/card-test-ik2-multi-keep.sh
#   EXTRA="--gpus 1"        the layout this card needs (--parallel runs where every expert stays resident
#                           on ONE GPU and each slot has >= 4096 positions; the engine says so with a NOTE)
#   CTX=65536 PAR=2         per-slot context = CTX/PAR; TOKENS+CUT must fit a slot
#
# Phases (one engine start each):
#   ON : READY must carry `stop pause multi=$PAR keepread`; a GEN rid=1 of a TOKENS-token prompt is STOPped
#        once a PP passes CUT; the engine's log must say "stopped rid 1 in the read at"; the same GEN again
#        (rid=2) must report reused >= CUT-CHUNK on its FIRST PP (field 7) and on its DONE, and its PP lines
#        must carry new_read= / read_ms=.
#   OFF: SAGUARO_IK2_KEEP_READ=0 - READY says no keepread; the same cut, and the re-send starts from 0
#        (first PP reused = 0, the STOP slot_reset it).
# One model load per phase, max_new 8, no benchmarks, nothing written outside this folder.
set -u -o pipefail

BIN=${BIN:?the saguaro-ik2 binary}
MODEL=${MODEL:?the Inkling-2-Mini GGUF}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DIR="$HERE/ik2-multi-keep"
CTX=${CTX:-65536}
PAR=${PAR:-2}
TOKENS=${TOKENS:-20000}
CUT=${CUT:-12000}
CHUNK=${CHUNK:-2048}
EXTRA=${EXTRA:-}
LOAD_S=${LOAD_S:-900}
mkdir -p "$DIR"

fail() { echo "FAIL: $*" >&2; [ -n "${PID:-}" ] && kill "$PID" 2>/dev/null; echo "--- last of $LOG ---"
         tail -30 "$LOG" 2>/dev/null; exit 1; }

wait_grep() {   # wait_grep PATTERN FILE SECONDS
    local end=$((SECONDS + $3))
    while [ $SECONDS -lt $end ]; do grep -q "$1" "$2" && return 0; sleep 0.2; done
    return 1
}

prompt_file="$DIR/prompt.txt"
[ -f "$prompt_file" ] || seq 5000 $((4999 + TOKENS)) | paste -sd, - > "$prompt_file"   # plain ids, no specials
PROMPT=$(cat "$prompt_file")

run_phase() {   # run_phase on|off
    local mode=$1 extra_env=()
    LOG="$DIR/$mode.log"
    : > "$LOG"
    [ "$mode" = off ] && extra_env=(SAGUARO_IK2_KEEP_READ=0)
    local in="$DIR/$mode.in"
    rm -f "$in"; mkfifo "$in"
    env "${extra_env[@]}" "$BIN" --serve --model "$MODEL" --max-context "$CTX" --parallel "$PAR" $EXTRA \
        < "$in" > "$LOG" 2>&1 &
    PID=$!
    exec 3>"$in"                                   # keep the fifo open for the whole phase
    wait_grep "^READY" "$LOG" "$LOAD_S" || fail "$mode: no READY within ${LOAD_S}s (the load? the layout?)"
    local ready
    ready=$(grep -m1 "^READY" "$LOG")
    echo "$mode: $ready"
    if [ "$mode" = on ]; then
        echo "$ready" | grep -q "keepread" || fail "on: READY says no keepread"
    else
        echo "$ready" | grep -q "keepread" && fail "off: READY still says keepread"
    fi
    echo "GEN 8 rid=1 $PROMPT" >&3
    # let it read past CUT, then cut it with a plain STOP
    local end=$((SECONDS + 600)) cut_pos=0
    while [ $SECONDS -lt $end ]; do
        cut_pos=$(awk -v c="$CUT" '$1=="PP" && $2=="1" && $3+0>=c {print $3; exit}' "$LOG")
        [ -n "$cut_pos" ] && break
        kill -0 "$PID" 2>/dev/null || fail "$mode: the engine ended while reading"
        sleep 0.2
    done
    [ -n "$cut_pos" ] || fail "$mode: PP never passed $CUT tokens"
    echo "STOP 1" >&3
    wait_grep "^DONE 1 " "$LOG" 120 || fail "$mode: no DONE for the stopped read"
    if [ "$mode" = on ]; then
        grep -q "stopped rid 1 in the read at" "$LOG" || fail "on: the STOP said no keep line"
    fi
    echo "GEN 8 rid=2 $PROMPT" >&3
    wait_grep "^PP 2 " "$LOG" 120 || fail "$mode: the re-send never reported a PP"
    local reused
    reused=$(awk '$1=="PP" && $2=="2" {print $7; exit}' "$LOG")
    echo "$mode: the resumed read's first PP reports reused=$reused"
    wait_grep "^DONE 2 " "$LOG" 600 || fail "$mode: the re-send never finished"
    grep -q "new_read=" "$LOG" || fail "$mode: PP lines carry no new_read=/read_ms="
    if [ "$mode" = on ]; then
        [ "$reused" -ge $((cut_pos - CHUNK)) ] || fail "on: reused $reused is not the kept part of $cut_pos"
    else
        [ "$reused" -eq 0 ] || fail "off: the STOP kept $reused tokens it must have dropped"
    fi
    echo "QUIT" >&3
    wait "$PID" 2>/dev/null
    exec 3>&-
    PID=""
}

run_phase on
[ "${SKIP_OFF:-0}" = 1 ] || run_phase off
echo "PASS: --parallel keeps a STOPped read (READY keepread, rows kept at the pass reached, the re-send"
echo "      reads only the rest with new_read=/read_ms=), and SAGUARO_IK2_KEEP_READ=0 says and does otherwise"
