VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md - bench-port-out local agent review (read-only)

Reviewed `git diff f73fa72c1f7ed7ba03dedf04cc030e69c6568643..HEAD` (4 commits: 19b71bb30 step 1, 20f128710 step 2,
918fe9252 docs, 2c2652aa8 the report) against PLAN-bench-port-out.md and REPORT-bench-port-out.md. Every load-bearing
claim re-verified at the source or by re-running the check CPU-only; nothing taken on the report's word. No blocking
finding, no FIX-FIRST trigger: both plan items landed, the default path is byte-identical, the tests exercise the real
code, and the one build check the report claims was re-run by me and passes. Two nits and five observations for the
manager follow.

## What I ran (CPU only, one at a time, nothing that uses a GPU)

- `tools.test_bench` as a module (the plan's named test module, "tools/test_bench.py style, no card"):
  **Ran 95, OK** - the 86 old + 9 new (5 PortProbeIdentifiesSaguaro, 4 BenchOutRedirectsTheFiles), matching the
  report. The old tests' assertions are unchanged (the diff's removed lines are harness-internal only); no test went
  answered->refused and no assertion was weakened.
- The HIP syntax check exactly as this task names it -
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`:
  **rc 0, "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201"** (scratch/review_hip_syntax_check.out),
  the report's claim re-verified first-hand (the coder's scratch/hip_syntax_check.out agrees). Compile-only
  (`-fsyntax-only`), no GPU touched. The plan names no CUDA build and the diff carries zero CUDA/HIP/C++ source
  (the five files are saguaro.py, tools/maya_bench.py, tools/test_bench.py, docs/SETUP.md, REPORT-bench-port-out.md),
  so there is nothing new for nvcc - the CUDA build is not owed for this diff.
- Static verification (no run owed to me): serve/server.py's ready /health (serve/server.py:10044-10068) and
  LoadState.health()'s loading/failed page (serve/server.py:11350-11385) do carry every key SAGUARO_HEALTH_KEYS
  claims (engine_stamp + supervisor on both shapes, max_context / model_label / mcp_tools on the ready one,
  elapsed_s on the loading one), so health_is_saguaro (saguaro.py:8455) identifies both real Saguaro shapes;
  llama-swap's bare `{"status": "ok"}` (ref/prod-port-refusal.out, the plan's own evidence, exists and matches) is
  not. The bench's engine binds no port - MB.Session drives it over stdio pipes (tools/maya_bench.py:757-758),
  engine_args carry no port (serve/server.py:3921-3928, serve/qfn_engine.py:4245) and QFN's --serve reads GEN lines
  off stdin (serve/qfn_engine.py:1055) - so the plan's "starts its engine on a free port" is faithfully "the run goes
  on beside it" (saguaro.py:8538-8539). The real-Saguaro refusal messages are byte-identical to the base
  (saguaro.py:8546-8551, pinned by tools/test_bench.py:1628-1639). tools/test_maya_bench_compare.py and
  tools/test_maya_hip.py are compatible with the new bench() signature and probe (traced; see O5).

## Findings by severity

Blocking: none. Correctness bugs: none found. The port probe's go-past path reads nothing when no server answers
(saguaro.py:8468-8486 -> (None, None), the old OSError->pass), the anyway resolution moved before the probe is a pure
flag/env read (tools/maya_bench.py:615-619) with nothing between the old and new positions consuming it, no new lock
is taken (take_locks/release_locks untouched, no nested acquire), no thread is added, and the new console lines are
single-line flushed prints through say/warn (setup.py:43-68) - no stdout interleaving change. serve/qfn_engine.py is
untouched (no generator run owed). No path outside the repo and no secret in any code hunk (the only absolute paths
in the diff are the report's HIP command toolchain trees, which this task sanctions).

- **N1 (nit, test hermeticity)** - the new `SAGUARO_BENCH_DIR` env read (saguaro.py:8517 -> tools/maya_bench.py:622-630)
  is not isolated in the harness-driven tests that pass no out_dir: tools/test_bench.py:1617/1628/1641
  (PortProbeIdentifiesSaguaro) and the pre-existing PlainBenchKeptConversations run the real bench() without clearing
  the env, so a globally-set SAGUARO_BENCH_DIR would redirect the run's files out of the temp root and fail the
  root assertions (and the refusal test would create the env dir as a side effect before the probe fires). Latent:
  a clean CI env is unaffected (the module passes here as it stands). One line would close it: `patch.dict(os.environ,
  {}, clear=True)` (or a bench_out_dir patch) in `_run_real_plain_bench` (tools/test_bench.py:162), as
  tools/test_maya_hip.py:490's harness already does for the same class of risk.
- **N2 (nit, UX)** - `--bench-out <path to an existing file>` dies as a raw FileExistsError traceback from
  `out_dir.mkdir(parents=True, exist_ok=True)` (saguaro.py:8519) instead of the house named fail() line; exist_ok
  only forgives an existing directory. Edge of user error, no data risk.

Observations for the manager (all disclosed by the coder's report; none blocks the merge):

- **O1** - `--compare`'s `.bench-builds` work folder stays under ROOT with --bench-out given (saguaro.py:8772-8779:
  `work = ROOT / ".bench-builds"`, the other build's checkout cache, other-config.json, the learned snapshot and the
  per-side throwaway conversation folders). The plan's "the throwaway conversations folder" is implemented as the
  plain run's BENCH_CONV_DIR, which does follow DIR (saguaro.py:8632, 8684); the compare side's folders ride the
  work folder that also caches the other build's checkout, and moving only the conversations would split it. The
  report's "Decisions" flags this as a small extension the coder lands on the manager's word - my reading is the plan
  item is met as written, but the scope call is the manager's.
- **O2** - `--report` keeps reading ROOT's bench files (saguaro.py:8278-8298), so a --bench run with --bench-out
  writes a report --report will not pick up. Disclosed; the plan does not ask for it.
- **O3** - an unreadable Saguaro 503 body (answer cut mid-body) reads as (None, None) and the run goes on
  (saguaro.py:8477-8486): the old code refused on ANY HTTPError. The quiet check (saguaro.py:8571-8580) remains the
  GPU safety net for a Saguaro that is really loading - disclosed in the code comment and the report's readings.
- **O4** - the health key list identifies every Saguaro release from October 2026 on (the report's commit cites);
  a hypothetical older box whose loading /health carried none of the keys would read as "another program" - again
  with the quiet check as the net. The key list can grow if a production box needs it.
- **O5** - tools/test_maya_bench_compare.py and tools/test_maya_hip.py were not run (the plan names
  tools/test_bench.py only) but are compatible, traced statically: the compare module's bench() harness patches
  urlopen->OSError and anyway_asked->False (tools/test_maya_bench_compare.py:459/469), its six helpers imported from
  test_bench are unchanged in signature (:35-36), and its bench_compare harness already patches S.cpu_info (:392);
  test_maya_hip's run_bench clears the env and patches urlopen->OSError (tools/test_maya_hip.py:482-490). The
  manager's CPU sweep should run both as part of the suite.

GPU / production-box checks owed to the manager (listed, never run here - the cards serve other work): the report's
three card checks stand as written - (1) mangonel/Paul: --bench with llama-swap answering on the config's port says
"in use by another program (not Saguaro)" and produces a real speed number, a real Saguaro still refuses with the old
messages byte for byte, --bench-anyway passes a real Saguaro with the note in saguaro-bench.txt; (2) a production
install: --bench --bench-out <dir> (and SAGUARO_BENCH_DIR=<dir>) leaves the install's own saguaro-bench.txt / .log /
-results.txt / .json alone and puts the run's files in <dir>, --compare's -other.log too; (3) with a real Saguaro
serving on the GPU behind llama-swap, --bench without --bench-anyway is still refused by the quiet check.

## Plan conformance

The plan (PLAN-bench-port-out.md) names two numbered items and no PLAN-UPDATE / RCA as binding (its one reference,
ref/prod-port-refusal.out, exists in the tree and matches the defect). Every numbered item, each done (commit):

| plan item | status |
|---|---|
| 1. The port check identifies a Saguaro server (its /health JSON shape / a field only Saguaro sends); anything else is "port in use by another program" and the bench goes on instead of refusing (the engine binds no port - verified); --bench-anyway passes a real Saguaro too, said in the report | done (19b71bb30): health_is_saguaro + SAGUARO_HEALTH_KEYS (saguaro.py:8451-8465), bench_port_health (:8468-8486), bench()'s probe rework (:8534-8551), the anyway note into the report (:8585); the --bench-anyway help says both halves (:16313-16316); 5 tests (tools/test_bench.py:1585-1656), the real bench() over a fake port, old refusal messages byte for byte |
| 2. --bench-out DIR (and SAGUARO_BENCH_DIR) redirects the result files out of the folder being benchmarked, for all three files + the throwaway conversations folder; default unchanged | done (20f128710): MB.bench_out_dir (tools/maya_bench.py:622-630, flag > env > None, ~ expands), bench(..., out_dir=) redirecting saguaro-bench.txt / the engine log(s) / -other.log / saguaro-bench.json / the results line / the plain run's throwaway conversations folder (saguaro.py:8517-8521, 8614, 8632, 8659, 8684-8701), the CLI flag + env (saguaro.py:16327-16331, 16431); the default (None -> ROOT) is byte-identical incl. the `written:` line; 4 tests (tools/test_bench.py:1659-1716) incl. the real bench() with out_dir and through the env, and both compare log tags under DIR |
| Plan header: fix both with tests, tools/test_bench.py style, no card | done: 9 new tests in tools/test_bench.py over fakes (every real subprocess / card probe barred in the harness), module Ran 95 OK re-run by me |
| Plan header: commits on the local branch (the manager pushes) | done: 4 named-path commits on saguaro/q1-bench-port-out (19b71bb30, 20f128710, 918fe9252 docs, 2c2652aa8 report), no attribution lines, nothing pushed (the harness denies push by design) |

No required item was skipped or left for later by the coder; the two judgment calls under the report's "Decisions"
(the redirected set is a superset of the plan's three files - json and -other.log too; --compare's work folder stays
under ROOT) are disclosed readings, not unlanded items - O1 above carries the first for the manager's eye.

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are both absent from this
worktree (ref/ is git-excluded here and the file is not in HEAD; verified), and the diff is CPU-only Python bench
tooling (saguaro.py's --bench orchestrator, tools/maya_bench.py, tools/test_bench.py, docs/SETUP.md): no spec.lock
pin, no @rule tag, no engine / server / spec source changed.

## Process compliance

REVIEW-RESULT.md is the only file written (named-path add -f past the exclude, the house pattern); no code edited;
tools/review_lint.py OK against this file; relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no
sub-agents; no questions asked; the plan-named test module run once as a module and the HIP syntax check run as the
task names it (compile-only); no GPU / engine / nvidia-smi load; no Co-Authored-By / Claude-Session / Assisted-by
lines; no git add -A; nothing pushed.