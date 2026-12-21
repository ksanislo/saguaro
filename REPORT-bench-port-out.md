# REPORT-bench-port-out.md — the bench's port probe identifies a Saguaro server; --bench-out redirects the result files

Branch `saguaro/q1-bench-port-out` on `f73fa72c1` (the g3-compare-parallel report). Plan: PLAN-bench-port-out.md
(two --bench defects found 12-20 while benching on boxes that front Saguaro with llama-swap). CPU only
throughout: no GPU, no engine, no card, no `nvidia-smi` load; the bench orchestrators are exercised over fakes
(the harness's standing rule: every real subprocess / os.system call barred). The one build check run is the HIP
syntax check (compile-only, `-fsyntax-only`, no GPU) — see below. No engine, GPU, CUDA/HIP/Metal or spec source
is touched (zero C++/HIP/CUDA diff), so there is nothing for nvcc or the HIP targets to compile that this job
changed.

The two defects:

1. **The port refusal fired for any server** (ref/prod-port-refusal.out): `bench()` probed
   `http://127.0.0.1:{cfg port}/health` and refused "Saguaro is running (port P)" for ANY server answering it —
   on mangonel and Paul that is llama-swap, not Saguaro, so `--bench` stopped even with no Saguaro holding the
   GPU, and `--bench-anyway` did not pass it (the probe ran before `anyway` was resolved and had no anyway path).
2. **Result files could not be redirected**: `--bench` (and `--compare`) always wrote
   `saguaro-bench.txt` / `.log` / `-results.txt` (and `.json`) into ROOT, so a bench of a production install from
   outside overwrote the install's own files (Mac, 12-20).

Commits, one per plan step (named paths, plain messages, no attribution lines; local branch — the manager pushes):

| commit | step |
|---|---|
| `19b71bb30` | 1 — the port probe identifies a Saguaro server instead of refusing for any /health answer |
| `20f128710` | 2 — `--bench-out DIR` / `SAGUARO_BENCH_DIR` redirects the bench's files |
| `918fe9252` | docs — `docs/SETUP.md`'s `--bench` row: `--bench-out` and the port probe's new behaviour (doc only) |
| (this one) | the report |

## What changed, per step

**Step 1 — the probe identifies Saguaro (`saguaro.py`).**

- `bench_port_health(port)` (saguaro.py:8468) — the probe: `(body, HTTP status)` of
  `http://127.0.0.1:<port>/health`, `(None, None)` when nothing listens or the answer cannot be read. An
  `HTTPError` (Saguaro's 503 while it loads or failed) carries its body too, and that is read — the old code
  never read any body.
- `health_is_saguaro(body)` + `SAGUARO_HEALTH_KEYS` (saguaro.py:8451) — whose /health it is: every Saguaro
  /health carries `"status"` plus fields no other server sends — `engine_stamp` and `supervisor` on both the
  ready page's shape (serve/server.py's /health handler) and the loading / failed page's (`LoadState.health()`),
  `max_context` / `model_label` / `mcp_tools` on the ready one, `elapsed_s` on the loading one. A JSON dict with
  `"status"` and any of those is Saguaro's; anything else's answer — llama-swap's bare `{"status": "ok"}`, a
  stale proxy's, HTML, a non-object, nothing — is not.
- `bench()`'s check (saguaro.py:8532): anything answering that is not Saguaro →
  `port P is in use by another program (not Saguaro): the benchmark's engine binds no port - the run goes on
  beside it`, and the run goes on — the plan's "the bench starts its engine on a free port instead of refusing":
  the bench's engine is a stdio-driven process (MB.Session's GEN / rid / BGEN lines) that binds no port, so
  another program on the port can never conflict with it. A real Saguaro still refuses with the old messages
  byte for byte (2xx → "Saguaro is running (port P): the benchmark needs the GPU memory it holds", non-2xx →
  "Saguaro is loading on port P: ..."). `anyway = MB.anyway_asked(anyway)` is resolved before the probe now
  (same value — a pure function of the flag and the env): with `--bench-anyway`, a real Saguaro is gone past too,
  said on the console and written to saguaro-bench.txt as a note ("... - run anyway (--bench-anyway)"), exactly
  as the quiet check's findings are (`quiet_report` now leads with the port's note). The `--bench-anyway` help
  says both halves (a real Saguaro is gone past, said in the report; another program's /health was never a
  refusal).

**Step 2 — `--bench-out DIR` / `SAGUARO_BENCH_DIR` (`saguaro.py`, `tools/maya_bench.py`).**

- `MB.bench_out_dir(flag)` (maya_bench.py:622) — the flag wins over the env; `~` expands; `None` (neither) =
  the Saguaro folder, as before.
- `bench(..., out_dir=None)` (saguaro.py:8490) — resolved at the top of the run; a given DIR is made if missing
  (`mkdir(parents=True, exist_ok=True)`). Every file the run writes goes under it instead of ROOT:
  `saguaro-bench.txt`, the engine log(s) (the `start` lambda's `saguaro-bench{tag}.log` — both the plain run's
  and `--compare`'s `saguaro-bench-other.log`), `saguaro-bench.json`, the appended `saguaro-bench-results.txt`
  line, and the session's throwaway conversations folder (`MB.bench_session_conversations` and the cleanup
  `rmtree` follow it); the smoke run's "its log:" refusal names the redirected log too.
- CLI: `--bench-out DIR` (saguaro.py:16327, also `SAGUARO_BENCH_DIR`), passed into `bench()` through the same
  `more{}` mapping as the other `--bench` flags.
- Left under ROOT on purpose: `--compare`'s `.bench-builds` work folder (the other build's checkout —
  `MB.other_root`'s cache — `other-config.json`, the learned snapshot and its per-side conversation folders):
  it is the build / cache folder, not a result file, and moving it would lose the checkout cache. Also left:
  `--bench-tokens FILE` (an explicit path), the learned / choice files (the install's state, read not written
  as bench output), and `--report`'s reader (ROOT's `saguaro-bench.txt` / `.log` / `-other.log` / `.json` —
  unchanged; see "Decisions").

## Files

| file | change |
|---|---|
| `saguaro.py` | `SAGUARO_HEALTH_KEYS`, `health_is_saguaro`, `bench_port_health`; bench()'s port probe rework (identify, go past, anyway note into the report); `bench(..., out_dir=)` redirecting every file it writes + the throwaway conversations; `--bench-out` CLI + `--bench-anyway` help |
| `tools/maya_bench.py` | `bench_out_dir(flag)` — --bench-out > SAGUARO_BENCH_DIR > None |
| `tools/test_bench.py` | 9 new tests (PortProbeIdentifiesSaguaro 5, BenchOutRedirectsTheFiles 4); the `_run_real_plain_bench` harness grows `health=` / `anyway=` / `out_dir=` / `starts=` / `compare=` keywords and patches `S.cpu_info` (hermetic — see "Decisions") |
| `docs/SETUP.md` | the `--bench` row: `--bench-out DIR` / `SAGUARO_BENCH_DIR` and the port probe's new behaviour (doc only, `918fe9252`) |

No file outside these four is touched. No engine, GPU, CUDA/HIP/Metal or spec source; `serve/qfn_engine.py` is
not touched (and needs no extract).

## Tests run, with results (CPU only, one at a time)

The venv has no pytest; `python -m unittest`. The plan names `tools/test_bench.py` ("tools/test_bench.py style,
no card") — that module, on its own:

- `tools.test_bench` — **Ran 95, OK** (the module's 86 old ones + 5 step-1 + 4 step-2). The new tests:
  `health_is_saguaro` over both Saguaro shapes and llama-swap's / non-JSON / non-object / empty / None;
  `bench_port_health` over 200 / 503 / refused; the REAL `bench()` over a fake port — llama-swap's answer goes
  past and the run writes its report, a real Saguaro still refuses (both shapes, the old messages byte for byte,
  no file written), `--bench-anyway` passes both with the note on the console and in saguaro-bench.txt;
  `bench_out_dir` over flag > env > none and `~`; the REAL `bench()` with `--bench-out` — txt / json / result
  line under DIR, nothing of the run's under the install, the engine log's path and the throwaway conversations
  folder under DIR (fresh and empty while the run stands, gone with it, the command carrying it);
  `SAGUARO_BENCH_DIR` through the env does the same; a `--compare`'s both sides' engine logs (bench()'s start
  lambda, tags `""` and `"-other"`) land under DIR.
- The three harness-driven classes together, standalone (`tools.test_bench.BenchOutRedirectsTheFiles
  tools.test_bench.PortProbeIdentifiesSaguaro tools.test_bench.PlainBenchKeptConversations`) — **Ran 13, OK**:
  with the `S.cpu_info` patch the harness no longer depends on test order (see "Decisions").
- `tools.test_maya_bench_compare.py` — **not run**: the run rule is "only the test modules the plan names", and
  the plan names `tools/test_bench.py`. It is compatible by its harness, traced line by line: its `bench()`
  harness patches `urllib.request.urlopen` to raise OSError (the new probe reads nothing, goes on exactly as the
  old code did) and `MB.anyway_asked` to False; `bench()`'s new `out_dir` parameter is last and defaults to
  None; `bench_compare` itself is untouched; the six helpers it imports from `test_bench` keep their
  signatures. The manager's sweep should run it as part of the CPU suite (it is a CPU module; nothing about it
  needs a card).

`tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`: **src/ 101 of 101, engines/qfn 82 of 82 HIP
compiles clean for gfx1201** (rc=0; the full output in scratch/hip_syntax_check.out) — the task's build check,
run as named. This job changes no HIP/CUDA source, so the check confirms the tree's baseline rather than this
diff; it is compile-only (`-fsyntax-only`, host and device passes, no GPU, no link), so no card is touched.
Nothing else that uses a GPU was run (no CUDA/HIP test binary, no engine, no `nvidia-smi` load).

## Decisions and readings (for the manager)

- **"The bench starts its engine on a free port" needs no port work.** The bench's engine is a stdio-driven
  batch process (MB.Session: GEN / rid / BGEN lines over pipes) — it binds no port in any family, so another
  program on the config's port can never conflict with it; "goes on beside it" is the whole fix, and the
  console message says so. (The server's port matters to the bench only as the way to spot a Saguaro holding
  the GPU.)
- **The redirected set is a superset of the plan's three files.** The plan names
  `saguaro-bench.{txt,log,results.txt}`; the run also writes `saguaro-bench.json` and `--compare`'s
  `saguaro-bench-other.log` into ROOT — the same defect (result files of `--bench` / `--compare` overwriting an
  install's own), so both redirect with the DIR. The default (no DIR) is unchanged byte for byte, including the
  `written: ...` console line.
- **`--compare`'s `.bench-builds` stays under ROOT.** It holds the other build's checkout (`MB.other_root`'s
  cache, `.bench-builds/<commit>`), `other-config.json`, the learned snapshot and the per-side conversation
  folders — a build / cache folder, not a result file; moving it per DIR would lose the checkout cache (a re-clone
  + re-build per DIR) and split the work folder. The plan's "throwaway conversations folder" is the plain run's
  (`MB.BENCH_CONV_DIR`), which does follow the DIR. If the manager wants the whole `.bench-builds` moved too,
  that is a small extension — say so and it lands.
- **`--report` still reads ROOT's bench files.** Unchanged: a `--bench` run without `--bench-out` writes where
  `--report` looks; a run with `--bench-out` writes its report to ROOT as usual (only `--report` would not see
  the redirected bench files). Teaching `--report` a DIR was not asked for.
- **The health key list and older Saguaro versions.** `max_context` has been in the ready /health since
  a813352e4 (2026-10-07), `elapsed_s` / `supervisor` in the loading /health since 3cfb30cb9 (2026-11-25),
  `engine_stamp` since 805ee9eed (2026-12-15) — every release from October 2026 on is identified on both shapes;
  the production boxes (115ebcfaa, 12-20) certainly are. A hypothetical pre-October-2026 Saguaro whose loading
  /health carried none of the keys would read as "another program" and the run would go on — the quiet check is
  the safety net there (a loading Saguaro holds the GPU → not quiet → refused, unless `--bench-anyway`). If a
  production box runs something older, the key list can grow (e.g. `line` / `pct` / `step`).
- **The harness's `S.cpu_info` patch (a latent order dependency, fixed).** `bench_text`'s CPU line reaches
  `platform.processor()`, which shells out to `uname -p` on a cold cache — inside the harness that is a barred
  subprocess ("a probe in disguise"), and the old harness-driven tests only passed on test order
  (`BenchStandard`'s unpatched `bench_text` call at test_bench.py:653 warmed the cache first; standalone,
  `PlainBenchKeptConversations` failed). The harness now patches `S.cpu_info` (as the `bench_text` tests already
  did), and the four `maya.S` patches became one `patch.multiple` — a `with` list tops out at 21 context
  managers (CPython), which the added patches would have exceeded. The other harness in this module,
  `_run_real_bench_compare` (used by `CompareFreshSessions` and `OneCommandPerSide`), is untouched and keeps the
  pre-existing standalone cold-cache sensitivity; a full-module run is unaffected (`BenchStandard` warms the
  cache first). `tools/test_maya_bench_compare.py`'s own harness already patches `S.cpu_info` (its
  CompareRunsTheSeveralAtOnceRounds, pre-existing), so that module is hermetic either way. Flagging it so the
  manager's sweep knows: run `tools.test_bench` as a module, not class by class.

## What the card checks must prove later (the manager's)

1. **On mangonel / Paul (llama-swap in front of Saguaro)**: `saguaro.py --bench` — with llama-swap answering on
   the config's port and no Saguaro holding the GPU, the bench now says "port P is in use by another program
   (not Saguaro)" and runs its engine to a real speed number; with a real Saguaro up on that port, the old
   refusal ("Saguaro is running (port P) ...", byte for byte) still stands; with `--bench-anyway` and a real
   Saguaro up, the run goes on and saguaro-bench.txt carries the "... - run anyway (--bench-anyway)" note.
2. **`--bench-out` against a production install** (the Mac case): `saguaro.py --bench --bench-out <dir>` (and
   `SAGUARO_BENCH_DIR=<dir>`) — the install folder's `saguaro-bench.txt` / `.log` / `-results.txt` / `.json`
   keep their old bytes and times; `<dir>` holds the run's files; `--bench --compare <ref> --bench-out <dir>`
   puts `saguaro-bench-other.log` in `<dir>` too.
3. **The quiet check still stands behind the port fix**: with a real Saguaro actively serving on the GPU behind
   llama-swap (so the port probe sees only llama-swap), `--bench` without `--bench-anyway` must still be
   refused by the quiet check, not run onto a busy card.

## Open questions

- None blocking. Three judgment calls are recorded under "Decisions" for the manager to overrule if wanted:
  the redirected set is a superset of the plan's three files (json + other.log too); `--compare`'s
  `.bench-builds` work folder stays under ROOT; `--report` keeps reading ROOT's bench files.