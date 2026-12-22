#!/usr/bin/env python3
"""tools/test_card_tools.py - PLAN-p124t2, no card and no model: the card tests' readiness probe
(tools/card_tests/health.sh) must SEE the failed-load state of /health and let the loop stop at once,
instead of waiting the full 20 min while the server stands with the error page (serve/server.py's
LoadState: 503 {"status": "failed", "error": ...}; while loading 503 {"status": "loading", ...}; the
running Service answers 200).  A fake /health on 127.0.0.1 answers each state and health_status, run
under bash with curl, must name it.  This is also the bash -n gate for every tools/card_tests script - and, from
PLAN-g3-baseline-tag-build, the 3.2-safe lint for layer_pause.sh: the Mac's /bin/bash is 3.2.57, and this host's
bash -n parses with bash 5, so the lint catches the bash-4-only syntax statically.

    /opt/llm/saguaro/.venv/bin/python tools/test_card_tools.py     (or python3; needs bash and curl)"""
import http.server
import re
import subprocess
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CARD_TESTS = ROOT / "tools" / "card_tests"
HEALTH_SH = CARD_TESTS / "health.sh"
LAYER_PAUSE_SH = CARD_TESTS / "layer_pause.sh"

# bash-4+ syntax macOS's /bin/bash (3.2.57 - the shell layer_pause.sh runs under on the Mac) cannot parse or run.
# This host's bash -n is a bash 5 parser, which accepts all of it, so the static lint below is the check that
# stands in for a 3.2 parser.  The patterns are the high-confidence bash-4+ ones: mapfile/readarray and
# associative arrays and coproc (4.0), the ${v,,}/${v^^} case-modification (4.0) and ${v@...} transformation
# (4.3), negative array subscripts (not 3.2's), wait -n (5.0), EPOCHREALTIME (5.0) and SRANDOM (5.1).
BASH4_ONLY = (
    (r"\bmapfile\b", "mapfile is bash 4.0+"),
    (r"\breadarray\b", "readarray is bash 4.0+"),
    (r"\b(?:declare|typeset|local)\s+-[A-Za-z]*A\b", "associative arrays are bash 4.0+"),
    (r"\bcoproc\b", "coproc is bash 4.0+"),
    (r"\$\{[A-Za-z_][A-Za-z0-9_]*[,\^@]", "case-modification / @-transformation is bash 4.0+/4.3+"),
    (r"\$\{[A-Za-z_][A-Za-z0-9_]*\[\s*-", "negative array subscripts are not bash 3.2's"),
    (r"\bwait\s+-n\b", "wait -n is bash 5.0+"),
    (r"\bEPOCHREALTIME\b", "EPOCHREALTIME is bash 5.0+"),
    (r"\bSRANDOM\b", "SRANDOM is bash 5.1+"),
)


def strip_shell_comments(text: str) -> str:
    """The text without `#` comments: a `#` starts one at a line's start or after whitespace and only outside
    single/double quotes (the quote state is tracked per line; a `#` inside a quoted string is literal).  The
    heredoc bodies and multi-line strings the card tests use are not modelled - a `#` or a quote inside them is
    read as the line's own - and none of them carries a bash-4 pattern or an unbalanced quote that would matter
    here."""
    out = []
    for line in text.splitlines():
        quote = ""
        cut = len(line)
        i = 0
        while i < len(line):
            c = line[i]
            if quote:
                if c == quote:
                    quote = ""
                elif c == "\\" and quote == '"':
                    i += 1                      # (an escaped char inside double quotes is not the closing quote)
            else:
                if c in "'\"":
                    quote = c
                elif c == "#" and (i == 0 or line[i - 1] in " \t"):
                    cut = i
                    break
            i += 1
        out.append(line[:cut])
    return "\n".join(out)


def health_status_for(body, code):
    """The word health_status prints for a /health answering exactly (code, body)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        return probe("health_status %d" % srv.server_address[1])
    finally:
        srv.shutdown()
        srv.server_close()


def probe(command):
    """Run bash with health.sh sourced the way the card tests source it, under set -eu like park.sh."""
    out = subprocess.run(["bash", "-c", 'set -eu; . "%s"; %s' % (HEALTH_SH, command)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


class ReadinessProbeTest(unittest.TestCase):
    def test_failed_load_is_seen_at_once(self):
        # the failed-load /health, the shape LoadState.fail + LoadState.health send (issue #20): the readiness
        # loop takes this as its stop signal instead of waiting 240 x 5 s for a 200 that will never come
        body = ('{"status": "failed", "model": "qwen3.8-flash-next", "elapsed_s": 41, '
                '"line": "the engine exited before it was ready", "supervisor": null, '
                '"error": "the engine exited before it was ready (see scratch/x/engine.log)"}')
        self.assertEqual(health_status_for(body, 503), "failed")

    def test_still_loading_keeps_the_loop_waiting(self):
        body = ('{"status": "loading", "model": "m", "elapsed_s": 3, "line": "loading the model ...", '
                '"supervisor": null}')
        self.assertEqual(health_status_for(body, 503), "loading")

    def test_the_running_service_is_ready(self):
        self.assertEqual(health_status_for('{"status": "ok", "max_context": 131072, "model": "m"}', 200),
                         "ready")

    def test_a_closed_port_is_loading_not_failed(self):
        # a server that EXITED ends the loop through the script's own kill -0 check, not through /health
        import socket
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        self.assertEqual(probe("health_status %d" % port), "loading")

    def test_no_other_state_reads_as_failed(self):
        # a loading answer whose engine line merely mentions a failed something stays "loading"
        body = ('{"status": "loading", "model": "m", "elapsed_s": 9, "line": "layer 7 failed to warm, '
                'retrying", "supervisor": null}')
        self.assertEqual(health_status_for(body, 503), "loading")

    def test_health_sh_is_bash_clean(self):
        subprocess.run(["bash", "-n", str(HEALTH_SH)], check=True)

    def test_card_test_scripts_are_bash_clean(self):
        for f in sorted(CARD_TESTS.glob("*.sh")):
            subprocess.run(["bash", "-n", str(f)], check=True)


class LayerPauseBash32(unittest.TestCase):
    """layer_pause.sh runs on a Mac under /bin/bash 3.2.57 (PLAN-g3-baseline-tag-build): this host's bash is 5.x,
    so its `bash -n` cannot see 3.2's parser or its missing builtins (mapfile and the rest).  The `bash -n` here
    is the parse gate the plan names; the lint (BASH4_ONLY) is the static check that stands in for a 3.2 parser."""

    def test_layer_pause_sh_is_bash_n_clean(self):
        subprocess.run(["bash", "-n", str(LAYER_PAUSE_SH)], check=True)

    def test_layer_pause_sh_has_no_bash4_only_syntax(self):
        text = strip_shell_comments(LAYER_PAUSE_SH.read_text(encoding="utf-8"))
        for pat, why in BASH4_ONLY:
            m = re.search(pat, text)
            if m:
                line = text[:m.start()].count("\n") + 1
                self.fail(f"{LAYER_PAUSE_SH.name}:{line}: {why} (matched {m.group(0)!r}) - the Mac's bash 3.2 "
                          "cannot run it")


def first_bash4_violation(text: str):
    """The first (reason, matched text, line number) BASH4_ONLY flags in `text`, or None - the lint's own probe
    the self-check below runs known-bad and known-good snippets through, so a broken pattern cannot pass
    everything silently."""
    for pat, why in BASH4_ONLY:
        m = re.search(pat, text)
        if m:
            return why, m.group(0), text[:m.start()].count("\n") + 1
    return None


class Bash32LintSelfCheck(unittest.TestCase):
    """The lint must catch bash-4 syntax (a broken pattern would pass everything) and must not flag the
    3.2-safe shapes layer_pause.sh now uses."""

    def test_each_bash4_pattern_is_caught(self):
        bad = {"mapfile -t X < <(cmd)": "mapfile", "readarray -t X": "readarray",
               "declare -A M": "associative", "typeset -A M": "associative", "local -A M": "associative",
               "coproc CAT { cat; }": "coproc", "echo ${V,,}": "case-modification",
               "echo ${V^^}": "case-modification", "echo ${V@Q}": "@-transformation",
               "echo ${ARR[-1]}": "negative", "wait -n $pid": "wait -n",
               "echo $EPOCHREALTIME": "EPOCHREALTIME", "echo $SRANDOM": "SRANDOM"}
        for snippet, want in bad.items():
            v = first_bash4_violation(snippet)
            self.assertIsNotNone(v, f"the lint missed {snippet!r}")
            self.assertIn(want, v[0], f"{snippet!r} flagged as {v[0]!r}, expected {want!r}")

    def test_bash32_safe_shapes_pass(self):
        good = ['PYTHON=${PYTHON:-python3}', 'echo "${STOPS[*]:-none}"', 'echo "${#TARGETS[@]}"',
                'echo "${!STOPS[@]}"', 'echo "${TARGETS[$((i - 1))]}"',
                'echo "${STOPS[$((${#STOPS[@]}-1))]}"', 'echo "${ADM:-none}"', 'wait "$LOW_PID"',
                'declare -a ARR', 'echo "${V//x/y}"', 'echo "${V:1:2}"',
                'for p in "${ARR[@]}"; do :; done', 'IFS= read -r line || [ -n "$line" ]',
                'OUT=${2:?wants a folder}', 'echo "${BASH_SOURCE[0]}"']
        for snippet in good:
            self.assertIsNone(first_bash4_violation(snippet), f"the lint false-flagged {snippet!r}")

    def test_strip_shell_comments_keeps_code_drops_comments(self):
        text = ('echo hi   # a comment\n'
                '# a whole-line comment\n'
                'echo "a # b"\n'
                "echo 'x # y'\n")
        self.assertEqual([l.rstrip() for l in strip_shell_comments(text).splitlines()],
                         ['echo hi', '', 'echo "a # b"', "echo 'x # y'"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
