VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - host-logprobs-142 (logprobs from the model host)

Reviewed `git diff 9cb6cab422e5c77d7732bc7107d986ccca7850fe..HEAD` (7 commits: e49136aeaf wire, 59c9c5b186
sampler-side reference, 1c4a7daacb host loop / engine server / host_main, f3c52ec8ec serve, a6c1fe235d C++
tests, a8720448fc Python tests, 1e3e2369f1 report) against PLAN-host-logprobs-142.md and
REPORT-host-logprobs-142.md. Read-only review: no code edited, nothing else committed.

The change is sound. The wire message (blp, kind 76) carries the LP line's fields verbatim and its generated
code is consistent with the schema (`tools/wire/gen.py --check` clean, run here: 54 messages,
sha256:5bf24851...). `runtime/sample/include/saguaro/sample/logprobs.hpp:43` is a faithful port of the DS4
host reference (`src/ds4/ds4_logprobs.hpp:85` logprob_row_host, over the sampler's own `candidate_score`),
and `lp_fields` (:76) is ds4's `lp_line` fields as they are (src/ds4/ds4_logprobs.hpp:121-135) - the fields
`serve/server.py`'s `parse_lp` reads. The loop computes every asked token's row before any of its tokens goes
out (drafted included), a copy failure ends the request with an error (host_loop.cpp:764-769, 1289-1297,
fail -> bre + bdone "error", host_loop.cpp:1402-1421), and the driver refuses a row that is absent or of
another token with a clear sentence (serve/model_host.py:576-583). The unasked path is bit-identical
(lp_top -1: no copy, no row, no blp, `ev_.token` as before - host_loop.cpp:751,770,1227,1303;
serve/model_host.py:571-575 yields plain ints), and the tests cover it. blp frames route to the slot's own
queue by their slot field (serve/model_host.py:386-389, the route every slot event takes), so parallel slots
cannot interleave within one queue, and the blp->batch_token pairing is verified by token id
(serve/model_host.py:576-583). The moved server.py block is byte-identical in serve/logprobs.py (compared
name by name here) and the re-export keeps
`from serve.server import ...` working (serve/test_logprobs.py:24). No new stdout lines, no new locks
(token_lp's two frame writes are sequential on the sched thread, each under FrameIO::wmu_ - see NIT-2 on the
report's wording), no paths outside the repo, no secrets in the diff.

## Findings

### NIT-1 - the report skips the HIP/CUDA verification ref/RULES.md requires of the changed files; both checks were run here and pass
REPORT-host-logprobs-142.md:91-95 says "there is no changed-file `-fsyntax-only` pass to run" because "No
HIP or CUDA translation unit changed". ref/RULES.md (binding via PLAN-host-logprobs-142.md:2) says "HIP:
compile only the files you changed with the command from compile_commands.json" - a file-based rule, and
four changed files have such commands in the HIP build: runtime/wire/wire_gen.cpp,
runtime/sched/src/host_loop.cpp, runtime/serve/src/engine_server.cpp, app/model_host/host_main.cpp (the new
logprobs.hpp and the changed headers ride with the host_loop.cpp entry; the Python, docs, fixture and
schema files, and the test files - the tool's configure runs MAYA_BUILD_TESTS=OFF, so they are not in the
database - have no HIP part). The coder skipped the pass on a claim compile_commands.json does not bear.
Run here, in this review: **HIP - 4 of 4 changed-file `-fsyntax-only` compiles clean** (scratch/hip_changed.py
- the tool's own prepare/run_configure, --rocm /data/llm/toolchains/rocm-7.1-syntax, --ggml
/data/llm/toolchains/llama.cpp-3cf03257, --arch gfx1201; the full sweep left to the integration).
**CUDA - the changed targets build clean** (scratch/cuda-check: -DCMAKE_CUDA_COMPILER=
/usr/local/cuda-13.1/bin/nvcc -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON;
saguaro_wire, saguaro_host, sample_logprobs_test, host_loop_test, saguaro-model-toy, -j6, nice -n 10;
arch named explicitly because `native` queries the cards, which this review must not touch). 0 errors; the
single warning is the pre-existing one at runtime/serve/src/engine_server.cpp:52 (`str()` unused - present
and unused in the base commit, confirmed). No code impact - nothing to fix - but the report's sentence must
not be read as excusing the changed-file pass: RULES.md requires it of the changed files, and a future
coder who reads "no HIP TU changed" as the test will skip it again.

### NIT-2 - "under one lock" is not what the code does (report wording only)
REPORT-host-logprobs-142.md:33-34 says `EngineServer::token_lp` writes the blp and the batch_token "in order
under one lock" (runtime/serve/src/engine_server.cpp:325-328). Each frame write takes FrameIO::wmu_
separately - "a frame is one write" (runtime/serve/include/saguaro/serve/engine_server.hpp:10-11,39-50) -
and the pair's order comes from the sched thread's sequential execution. A reader-thread frame (badm for a
busy slot, engine_server.cpp:234) could in principle land between the two; it is harmless: the driver ignores
badm, blp routes to the slot's own queue by its slot field (serve/model_host.py:386-389), and the pairing is
checked by token id (serve/model_host.py:576-583). Behaviour correct; the wording overstates the lock.

### NIT-3 - no trailing newline at EOF
runtime/sample/include/saguaro/sample/logprobs.hpp:87, runtime/sample/tests/sample_logprobs_test.cpp:260,
serve/logprobs.py:74 ("\\ No newline at end of file"). Cosmetic.

### Observations (no action required)
- OBS-1: `Events::token_lp`'s default (runtime/sched/include/saguaro/sched/host_loop.hpp:118-121) drops the
  row silently for an Events that does not override it. The only production Events (EngineServer,
  engine_server.hpp:74) overrides it, and the test Rec too (host_loop_test.cpp:88-91), so no production path
  can answer an asked request without its rows; a future Events implementer must know (the comment says so).
- OBS-2: ref/RULES.md asks "Every change behind its own switch, OFF until measured, and one log line at load
  that says it is on." This change has no load-time switch - the request's own `logprobs` kv is the switch -
  and the report decides so with its reason (REPORT-host-logprobs-142.md:49-53), which is what
  PLAN-host-logprobs-142.md:2 prescribes ("Nobody reads questions: decide, write the reason, finish"). A
  load-time switch defaulting OFF would leave the FOLLOWUPS-141 item (logprobs accepted, nothing returned)
  unfixed in the shipped build, so the per-request switch is the only reading consistent with the item; the
  unasked path is bit-identical (tested), and INFO logprobs=20 (app/model_host/host_main.cpp:1043) is the
  capability line the server checks against (serve/server.py:4942-4950). Noted for the manager.
- OBS-3: the report's version-skew note (REPORT-host-logprobs-142.md:62-63) is half right. Its second clause
  holds: old server + new host - the handshake's schema_hash refuses (ERR-12; serve/wire/handshake.py:68-70,
  runtime/wire/handshake.cpp:39-41; the fixture's hello frames carry the hash, serve/test_wire_replay.py:65).
  Its first clause ("new server + an old host: INFO has no logprobs, check_request drops the keys") describes
  a path the handshake makes unreachable: the check is symmetric (the server checks the host's hello,
  model_host.py:302 raises and the load fails; the host checks the ack), so an old host is refused with
  ERR-12 too and never reaches INFO. The "answered without them" mechanism is real, but it is the
  never-reporting engine's path (QFN - serve/server.py:4942-4950), not the skew one. No code impact - both
  mechanisms work as designed; the report's skew description conflates the two.

## Verification run in this review (CPU only; no GPU touched, no card run)

- `tools/wire/gen.py --check`: clean - 54 messages, sha256:5bf24851cf3d58d82cea7b370beebfd33b1b0becb9a9e75dadbc5a6a2d292a2b.
- `build/sample_logprobs_test`: **ok**.
- `build/host_loop_test`: **OK** - both seats, lp_cases included (known logits against the test's own oracle,
  k of 0/1/3/20/25, drafted, penalties plain and drafted, stop token, not asked).
- `python3 -m unittest tools.test_wire_cpp_codec`: **1 OK**; `serve.test_wire_codec serve.test_wire_replay`: **17 OK**.
- `serve.test_logprobs` (venv python): **19 OK**.
- `serve.test_model_host` (MODEL_HOST_TEST_TOY=build/saguaro-model-toy, SAGUARO_HOLD_DIR=scratch/hold-empty,
  venv python): **60 OK, 24 skipped** - the skips are the card-only tests; the counts match the report.
- `build/scheduler_replay_test`: **OK (50 checks)**; `build/host_pictures_test`: **OK**.
- HIP: 4/4 changed-file `-fsyntax-only` clean for gfx1201 (NIT-1). CUDA: the changed targets build clean
  with nvcc 13.1 (NIT-1).
- The report's file:line references were spot-checked and are accurate (logprobs.hpp:23,27,43,76;
  host_loop.hpp:89; host_loop_test.cpp:1475,1550; engine_server.cpp:325; test_model_host.py:163,498,852).

## GPU tests left to the manager (none run here)

1. A real Glimmer and NemoChonk run on a card with `"logprobs": true`: the entries' values sane over real
   logits, and the device-backed row copy (lp_row_for's one cell per written token, host_loop.cpp:790-801)
   correct and cheap - the speed asked vs not asked (REPORT-host-logprobs-142.md:99-101).
2. The unasked path bit-identical on a card's device seat: the same tokens, no blp, no rows
   (REPORT-host-logprobs-142.md:102-103).
3. The picker's last-bit note observed, not fixed: with logprobs asked the rows are host-picked
   (picker.hpp:38 card_can() false; the note at picker.hpp:9-11) - close candidates may swap
   (REPORT-host-logprobs-142.md:104-105).
4. The standard card-run gate over the touched shared code (runtime/sched host_loop, runtime/serve)
   (REPORT-host-logprobs-142.md:106-107).

(The device-seat tests above ran over gpu::fake - host memory underneath, CPU only; their real-card
counterparts are the four above.)

## Plan conformance

Every numbered item of PLAN-host-logprobs-142.md (and the report it names), each done (commit) or not:

| # | Item | Status |
|---|------|--------|
| 1 | Read how the QFN engine and serve/server.py do it (the design to follow): the protocol line, the entries, top_logprobs, streaming and not | Done - QFN has no request-level logprobs to follow (serve/server.py:4937-4950 names QFN as an engine without them; QFN's only logprob path is the SAGUARO_LOGPOS debug env var, engines/qfn/src/program/generate.cpp:26583-26596, a file dump, not a protocol). The design taken: server.py's LP-line fields (parse_lp - serve/logprobs.py:44-56, byte-identical to the block moved out of server.py) + the DS4 host reference src/ds4/ds4_logprobs.hpp:85, ported at runtime/sample/include/saguaro/sample/logprobs.hpp:43 over the sampler's own candidate_score; lp_fields (:76) is ds4's lp_line's fields (src/ds4/ds4_logprobs.hpp:121-135). Commits e49136aeaf, 59c9c5b186, f3c52ec8ec |
| 2 | Do the same in the model host for Glimmer and NemoChonk: the chosen token's logprob and the top N from the logits before sampling changes them; no cost when not asked for | Done - wire blp kind 76 (wire/schema.toml:1277-1299; generated code regenerated, gen.py --check clean run here); the loop writes every asked token's row before its token (host_loop.cpp:748-771 first token, 1278-1305 step), the distribution the post-penalty logits at temperature 1 before top_k / top_p / min_p (logprobs.hpp:43-74); Glimmer and NemoChonk share the host loop, so both get it. Not asked: lp_top -1 - no copy, no row, no blp, ev_.token as before (host_loop.cpp:751,770,1227,1303; serve/model_host.py:571-575) - bit-identical, tested (host_loop_test.cpp:1625-1631; test_model_host.py:187-190). Commits e49136aeaf, 59c9c5b186, 1c4a7daacb, f3c52ec8ec |
| 3 | If one path cannot give them (say, drafted tokens), give the right values for every token or refuse the request with a clear sentence; never a wrong or absent entry | Done - drafted tokens get their rows: finish_group computes the step's rows 0..a before any token is emitted, each over that cell's own penalty window (host_loop.cpp:1278-1299); the C++ test checks the drafted run's tokens and rows equal the plain run's (host_loop_test.cpp:1567-1580). A copy failure ends the request with an error, never a partial answer (host_loop.cpp:764-769, 1289-1297; fail -> bre + bdone "error"). The driver refuses a row that is absent or of another token: ValueError("the model host did not write the logprobs of a token it wrote") (serve/model_host.py:576-583; FakeHostTest's two refusal tests, test_model_host.py:528-541). Commits 1c4a7daacb, f3c52ec8ec, a8720448fc |
| 4 | Tests on the CPU: a small fake model with known logits, streaming and not, drafted tokens, N of 0, 1, 20 and too many | Done - the toy's known logits exposed (toy_family.cpp:27-31, toy_family.hpp:39); host_loop_test lp_cases on both seats: k of 0/1/3/20/25, drafted, penalties (last_n=4, rep 1.3, freq 0.2, pres 0.1) plain and drafted, a stop token, not asked (host_loop_test.cpp:1550-1632); sample_logprobs_test: k of 0/1/20/25/negative, ties to the lower id, -inf/NaN rows, the logit bias, the blp fields read back as parse_lp reads them (sample_logprobs_test.cpp:1-260); serve/test_model_host.py: the driver's pairing over a wire-3 stand-in host (FakeHostTest, :498) and end to end over the real host - streamed and whole alike, top_logprobs 0 and 3, greedy consistency, not asked none (:163-190, :852-901). All run here, pass (counts above). Commits a6c1fe235d, a8720448fc |
| - | Finish with REPORT-host-logprobs-142.md: what changed (file:line), tests with counts, what still needs a card | Done - 1e3e2369f1; the file:line references spot-checked here are accurate; the test counts match my runs exactly (60 OK / 24 skipped, 19 OK, 18 wire, 50 replay checks); the card-run list is above |

No test was changed from answered to refused and no assertion weakened: the test diffs only add (lp_cases and
the oracle in host_loop_test.cpp, FakeHostTest and the two end-to-end tests in test_model_host.py,
sample_logprobs_test.cpp new, the Blp ROUNDRIP block in wire_gen_test.cpp:288-293); toy::write_logits was
moved, not altered (toy_family.cpp:27-31 vs the base's :151-155 - same body).

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is not in this worktree; D-069
(REVIEW-BRIEF.md:19) checked against the diff: no decision by a card's product name anywhere in it.