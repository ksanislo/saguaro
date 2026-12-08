#!/bin/bash
# save-tuning step 4 - the manager's card script (PLAN-save-tuning).  Four sections, run what the box needs:
#
#   host    the CPU-only parts, anywhere (this is what the development run executed green): the four
#           session-dir test modules built and run one at a time (turn_save_test 126, session_dir_test 174,
#           session_log_test 85, park_release_test 25 checks), the serve's note test (serve.test_park_budget,
#           18), and the step-1 replay harness on its calibrated stand-in (--selftest, --synth --validate,
#           then --synth writes synth.log and the Pareto sweep runs over it).
#   replay  the measured columns on the real logs (the production logs live outside the worktree; this runs
#           where they are):  ./scratch/save-tuning/run.sh replay /path/to/log [log ...]
#           runs replay.py --fit --policies over them - the byte model fitted to each log's own turn-save
#           lines, the Pareto sweep over the log's own traffic.
#   card    the agent-like replay per policy on the box (needs a GPU and a run config):
#             SAGUARO_TEST_EXE=<candidate build> ./scratch/save-tuning/run.sh card <config.json> [port]
#           card_run.py drives it: per policy (today, delay120, delay120reuse, evict, min1024, budget64,
#           exitoff; --policies overrides) a fresh test copy of the config (cardrun: its own log + session
#           folder), the policy's env, 12 conversations x 3 turns with 3-120 s pauses (agent_replay.py, same
#           seed every policy), and the plan's two figures - the writes from the process tree's
#           /proc/<pid>/io write_bytes (cross-checked against the session folder's growth) and the
#           returning turns' time-to-first-token - plus the engine's own turn-saved/turn-dropped/ckpt_use
#           counts from the two logs.  mangonel (CUDA) and mortar (HIP) each run it with their candidate.
#   all     host, then card (the usual box run: build the candidate, set SAGUARO_TEST_EXE, pass the config).
#
# Overrides: PY (the interpreter; auto-detected: the run rules' venv when it is there - serve.test_park_budget
# and card_run need its deps, jinja2 and friends - else python3), CXX (the compiler; the host tests are plain
# C++), CARD_ARGS (extra arguments for card_run.py, e.g. "--convs 12 --turns 4").  Nothing here touches a GPU
# except the card section's server, on the box.
set -u
cd "$(dirname "$0")/../.." || exit 1

CXX=${CXX:-g++}
# the interpreter: the box's venv when it is where the run rules name it (serve.test_park_budget and card_run
# need its deps - jinja2 and friends), else whatever python3 is; override with PY=
if [ -z "${PY:-}" ]; then
    if [ -x /opt/llm/saguaro/.venv/bin/python ]; then PY=/opt/llm/saguaro/.venv/bin/python; else PY=python3; fi
fi
mkdir -p scratch/save-tuning

run_host() {
    local SRC="engines/qfn/src/core/session_dir.cpp engines/qfn/src/core/session_log.cpp engines/qfn/src/core/conversation_file.cpp"
    local t
    for t in turn_save_test session_dir_test session_log_test park_release_test; do
        echo "== $t"
        $CXX -std=c++20 -Wall -Wextra -O1 -Iengines/qfn/include -pthread \
            engines/qfn/src/core/$t.cpp $SRC -o scratch/save-tuning/$t || return 1
        ./scratch/save-tuning/$t || return 1
    done
    echo "== serve.test_park_budget"
    $PY -m unittest serve.test_park_budget || return 1
    echo "== replay.py --selftest"
    $PY scratch/save-tuning/replay.py --selftest || return 1
    echo "== replay.py --synth --validate"
    $PY scratch/save-tuning/replay.py --synth --validate || return 1
    echo "== replay.py --synth (the calibrated stand-in), then the Pareto sweep over it"
    $PY scratch/save-tuning/replay.py --synth || return 1
    $PY scratch/save-tuning/replay.py scratch/save-tuning/synth.log --policies || return 1
}

run_replay() {
    [ $# -ge 1 ] || { echo "usage: run.sh replay <log> [log ...]" >&2; return 2; }
    $PY scratch/save-tuning/replay.py --fit --policies "$@"
}

run_card() {
    local cfg=${1:-} port=${2:-8391}
    [ -n "$cfg" ] || { echo "usage: run.sh card <config.json> [port]" >&2; return 2; }
    [ -f "$cfg" ] || { echo "no such config: $cfg" >&2; return 2; }
    [ -n "${SAGUARO_TEST_EXE:-}" ] || echo "note: SAGUARO_TEST_EXE is not set - the config's own exe runs (cardrun's rule: name the candidate)" >&2
    # shellcheck disable=SC2086
    $PY scratch/save-tuning/card_run.py --config "$cfg" --port "$port" ${CARD_ARGS:-}
}

case "${1:-}" in
    host)   run_host ;;
    replay) shift; run_replay "$@" ;;
    card)   shift; run_card "$@" ;;
    all)    shift; run_host && run_card "$@" ;;
    *) sed -n '2,27p' "$0"; exit 2 ;;
esac