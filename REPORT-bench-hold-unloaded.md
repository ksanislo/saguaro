# REPORT-bench-hold-unloaded.md — a fronting llama-swap is kept from reloading the model mid-bench

Branch `saguaro/q1-bench-hold-unloaded` on `saguaro/q1-g3-compare-parallel` (`f73fa72c1`). Plan:
PLAN-bench-hold-unloaded.md (12-20: a client request reloaded production Qwen4 on mangonel two minutes into a
Q6_K A/B; every run then failed on "1.75 GiB free"). CPU only throughout: no GPU, no engine, no card, no
`nvidia-smi` load; the hold is exercised against a fake HTTP server on 127.0.0.1 and the gate/p3_exit paths over
fakes. The one build check run is the HIP syntax check (compile-only, `-fsyntax-only`, no GPU) — see below. No
engine / GPU source is touched (zero C++/HIP/CUDA diff), so there is nothing for nvcc or the HIP targets to
compile that this job changed.

Commits, one per plan step (named paths, plain messages, no attribution lines):

| commit | step |
|---|---|
| `58cf230af` | 1 — the mechanism (`tools/gate/hold_unloaded.py`) + its fake-HTTP-server tests |
| `8ef5a1199` | 2 — the gate entry's `--hold-unloaded` (`tools/gate/run.py`) + wiring tests |
| `1de2ede47` | 3 — the P3 exit's `--hold-unloaded` (`tools/p3_exit.py`) + its tests |
| `5f0e9c1be` | 4 — `tools/gate/README.md` (the plan's one paragraph) |
| (this one) | the report |

## What changed, per step

**Step 1 — the mechanism (`tools/gate/hold_unloaded.py`, new).** `parse_spec("URL,MODEL,KEYFILE")` -> the three
parts (a wrong part count, an empty part or a non-http URL is a ValueError carrying the fix); `read_key` reads
the API key from KEYFILE (a missing file refuses with the fix; an empty file is allowed - a server that takes no
key, no header sent). `UnloadHold.start()` does the plan's three things: the **pre-unload** - POST
`URL/api/models/unload/MODEL` before the measurement; the **watcher thread** - every `interval` seconds (default
5) it GETs `URL/api/models/running` and repeats the unload whenever the list names MODEL (the model id as a
whole token - a longer id never matches a shorter one), logging each re-unload with its time; and **nothing is
reloaded at the end** - `stop()` only joins the watcher (the caller does that, the plan's rule). The key is read
from KEYFILE and sent as the `x-api-key` header FROM THE FILE - never on a command line, never in a URL, never
in a log line or the result JSON (the release_gate key handling's rule; the keyfile's PATH is recorded, its
content never). `summary()` is the result JSON's `hold_unloaded` record: `{url, model, keyfile, disturbed,
events}` - `disturbed` is true when any watch-phase re-unload happened (the model came back mid-measurement),
and each event carries its time (`t`), action (`unload[pre]` / `unload[watch]`) and ok. The transport
(`request`), the clock and the log line are injectable - the tests never touch a network outside 127.0.0.1. An
unreachable front is logged, never fatal; an unreadable running list is unknown, never a false "not running".

**Step 2 — the gate entry (`tools/gate/run.py`).** `--hold-unloaded URL,MODEL,KEYFILE` on every gate; a
malformed spec or an unreadable KEYFILE refuses (`REFUSE [hold-unloaded]: ...`) BEFORE any measurement - the
refusal is the spec's own words, fix included. `run_gate` builds the `UnloadHold` and brackets the measuring
gates' `mod.run` with `start()` / `stop()` (finally-guarded: a measurement that raises still stops the
watcher); the result JSON gains `hold_unloaded` (the summary above), and a disturbed run says so on the verdict
lines ("the run is marked \"disturbed\" ... the verdict may drop or flag it"). GS lists the hold as not running
(it has no measurement to hold; the plan names G3 and the p3_exit g3 path). `--dry-run` touches no network -
the spec parses (and refuses on a bad one) but no request is sent. `hold_interval` is the tests' seam for the
watcher's poll seconds. The module docstring and `--help` carry the rule.

**Step 3 — the P3 exit (`tools/p3_exit.py`).** `--hold-unloaded URL,MODEL,KEYFILE` rides on the **g3 timing
check only**: the generated gate script gains the gate's `--hold-unloaded` (the KEYFILE's path on the command
line - its content never does; the gate reads it on the host and sends it as a header from the file). A
malformed spec refuses at the CLI (rc 2) before any script is built. `mark_disturbed()` reads the gate result
JSON's `hold_unloaded.disturbed` onto the host's results row (PASS and FAIL alike), so the recorded
`p3-exit-<host>.json` carries the mark and the verdict can drop or flag the run. The docstring's g3 row says
so.

**Step 4 — the README (`tools/gate/README.md`, new).** The plan's one paragraph: what the option is, the
incident that named it, the pre-unload / watcher / disturbed / nothing-reloaded contract, the key's
header-from-the-file rule, and where the mechanism and its tests live.

## Files

- `tools/gate/hold_unloaded.py` (new) - the mechanism
- `tools/gate/run.py` - `--hold-unloaded`, the wrap around the measuring gates' run, the result JSON's record
- `tools/p3_exit.py` - `--hold-unloaded` on the g3 check, `mark_disturbed`, the CLI refusal
- `tools/gate/README.md` (new) - the plan's paragraph
- `tools/gate/test_hold_unloaded.py` (new), `tools/gate/test_gate_run.py`, `tools/test_p3_exit.py` - the tests

No file outside these is touched. No engine, GPU, CUDA/HIP/Metal or spec source; `serve/qfn_engine.py` is
untouched.

## Tests run (one module at a time, stdlib unittest, no card / no real llama-swap)

| module | result |
|---|---|
| `tools/gate/test_hold_unloaded.py` | **14 passed** (new): the spec's and key file's refusals carry "fix:"; the pre-unload POSTs the right URL with the key as the x-api-key header; the key is never in a URL, a log line, an event or the summary; an empty keyfile sends no header; the watcher re-unloads when the model comes back and `disturbed()` then says so (each re-unload with its time); a quiet run is not disturbed; a dead server is logged, never fatal; `stop()` reloads nothing and sends nothing further; the summary carries the spec (path, not content), the flag and the events; a longer id never matches a shorter model name |
| `tools/gate/test_gate_run.py` | **75 passed** (71 old + 4 new HoldWiring, the fake HTTP server as the front): a G3 run with the model reloaded mid-measurement is marked `"disturbed"` in the result JSON (`hold_unloaded.events` carries the re-unload's time) and the model is left unloaded; a quiet run carries no mark; a malformed spec / missing keyfile refuses with the runner never called and no result written; a dry run sends nothing |
| `tools/gate/test_gate_fold.py` | **43 passed** (unchanged - the entry's refactor keeps the fold green) |
| `tools/test_p3_exit.py` | **41 passed** (37 old + 4 new): the hold rides on g3 and no other check; the CLI refuses a bad spec (rc 2); every script (with the hold) is still valid bash; the pure `mark_disturbed`; `run_host` over a fake ssh marks the held run and leaves a quiet one unmarked |

The fake HTTP server (`tools/gate/test_hold_unloaded.py`'s `FakeSwap`) is a real `http.server` on 127.0.0.1
(port 0): it answers `POST /api/models/unload/<MODEL>` (401 on a wrong key) and `GET /api/models/running`, and
the test can reload the model at will - the 12-20 incident, on demand, with no card and no real llama-swap.

## The HIP syntax check (the task's build check, run as named)

`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **src/ 101 of 101, engines/qfn 82 of 82 HIP
compiles clean for gfx1201**. This job changes no HIP/CUDA source (zero C++ diff), so nothing here needed the
check - it passes anyway. No GPU was used (compile-only, `-fsyntax-only`); nothing else that uses a GPU was run
(no CUDA/HIP test binary, no engine, no `nvidia-smi` load).

## GPU tests left to the manager (this run never touches a card)

1. The real hold on mangonel: `tools/gate/run.py --gate G3 --host mangonel --config <cfg> --g3-baseline <ref>
   --hold-unloaded http://127.0.0.1:8080,Qwen4-35B-A3B-UD-Q4_K_XL,<keyfile on the host>` - the pre-unload and
   the watcher against the live llama-swap, the result JSON's `hold_unloaded`.
2. The full P3 exit with the hold: `tools/p3_exit.py mangonel --g3-baseline <ref> --hold-unloaded <spec>` -
   the g3 row marked `disturbed` when the front reloads mid-measurement.
3. Whether mangonel's front answers `GET /api/models/running` at all (open question 1 below) - the plan names
   that URL; if the live swap answers differently, the watcher's read is the one thing to re-point.

## Open questions

1. **The running endpoint's shape.** The plan says "whenever URL/running lists MODEL", so the watcher reads
   `URL/api/models/running` and matches the model id as a whole token of the answer's text (liberal across
   llama-swap's JSON spellings). The tests pin that against the fake; the live swap's exact answer shape on
   mangonel is unverified - if it differs (e.g. a different path or a `loaded` flag elsewhere), the read is the
   one line to adjust (`UnloadHold.running`).
2. **Drop or flag.** The plan says a disturbed run's verdict "can drop or flag it"; the tools only mark
   (`hold_unloaded.disturbed`, the results row's `disturbed`) - the verdict's response to the mark is the
   manager's call, not encoded here.
3. **The watcher's poll interval** defaults to 5 s (`hold_unloaded.INTERVAL_DEFAULT`; `run_gate`'s
   `hold_interval` is the tests' seam). A reload that comes and goes between two polls is seen whenever the
   model is still listed at the next poll - llama-swap keeps reloaded models listed while loaded, so the mark
   catches it; a sub-5-second reload-and-unload window would not. Fine for the 12-20 case (the model stayed
   reloaded until the runs failed on free VRAM).