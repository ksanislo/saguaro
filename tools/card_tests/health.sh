# tools/card_tests/health.sh - the readiness probe the card tests share (PLAN-p124t2): GET /health as one word.
#
# serve/server.py answers on the port from the first second of every start (its "starting" service, issue #20):
#   while the engine loads   503 {"status": "loading", ...}
#   the model failed to load 503 {"status": "failed", "error": ...}   (LoadState.fail / LoadState.health - the
#       process then STANDS with the page that says what went wrong, so a readiness poll that only takes a 200
#       as ready waits its full 20 min through a dead engine, the cards idle)
#   the model is there       200 (the real Service has taken the port over)
#
#   . "$(dirname "$0")/health.sh"                       # from a script in tools/card_tests/, after its cd to ROOT
#   case "$(health_status "$PORT")" in
#       ready)  ... break ;;                            # the API is up
#       failed) ... exit 1 ;;                           # stop at once: print the server log's last 20 lines
#       loading) ... ;;                                 # keep waiting: still starting, or nothing answers the
#                                                       # port yet - a dead server process is the loop's own
#                                                       # kill -0 check, never a /health answer
#   esac
#
# Needs curl.  Tested without a card or a model by tools/test_card_tools.py (a fake /health answering each state).

health_status() {   # $1: the port -> prints "ready", "loading" or "failed"; nothing else, always exit 0
    local out code body
    out=$(curl -s -m 5 -w '\n%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null) || { echo loading; return 0; }
    code=${out##*$'\n'}
    body=${out%$'\n'*}
    if [ "$code" = "200" ]; then
        echo ready
    elif printf '%s' "$body" | grep -qE '"status"[[:space:]]*:[[:space:]]*"failed"'; then
        echo failed
    else
        echo loading
    fi
}

# The card hold (PLAN card-hold): the test holds the cards for as long as THIS script runs - every production start
# on the box (llama-swap's, systemd's) refuses at once instead of loading into them; the hold ends with the
# script's process (however it ends - a kill -9 too) or after CARD_HOLD_FOR (default 6h), whichever is first.  The
# token goes into the environment, so the script's own test servers pass the hold.  A hold someone else has: the
# script stops here (their cards).  Call once, after PYTHON is set:   card_hold_take "<who>" "<reason>" [cards]
_CARD_HOLD_PY="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/card_hold.py"
card_hold_take() {
    local tok
    if [ -n "${SAGUARO_HOLD_TOKEN:-}" ]; then return 0; fi   # (a parent run's hold already covers this one)
    tok=$("${PYTHON:-python3}" "$_CARD_HOLD_PY" take --who "$1" --reason "$2" --cards "${3:-all}" \
          --for "${CARD_HOLD_FOR:-6h}" --pid $$) || { echo "the cards are not this test's - stopping" >&2; exit 1; }
    export SAGUARO_HOLD_TOKEN="$tok"
}
