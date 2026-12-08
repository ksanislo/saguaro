# REVIEW-RESULT-port-maya-941-metal

**Verdict: MERGE-WITH-NITS** — conditional on the manager's Mac batch (run.sh build + slots + ab) confirming the
PAUSE-prefix half's bit-identity on our tree; that is the plan's own grading step (scripted, listed in REPORT §5),
not an omission. If the batch shows token divergence, a switch lands before the merge (the fallback below), so the
code as it stands is mergeable once the batch grades.

Reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (5 commits, 17 files, +1397/-17) against
PLAN-port-maya-941-metal.md and REPORT-port-maya-941-metal.md. The PR's four commits are in the object store
(refs/pr/941 = 1db94ab44; 784ccb37b, 8aa2a54c5, dcd947c02, c61c89ecd), so the port was verified against upstream
directly, not just against the report's claims.

## Findings by severity

### M1 (MEDIUM) — the PAUSE-prefix/target half ships ON with the real-model bit-identity proof deferred

The plan's switch rule: "Behind a switch default OFF if numerics change, else ON only if bit-identical (prove with
the repo's exact tests)." The port ships the prefix/target half ON by default (as upstream ships it) and the slots
half OFF by default; no new switch beyond upstream's SAGUARO_CANCEL_STOP override. What is proven here vs deferred:

- The read path is byte-identical for every prompt NOT ending in the [154828, 154841] pair: target = n-1, so the
  loop bound (`serve.cpp:341` `at < target` vs the old `at + 1 < n`), the slice size (`:346`), the final forward
  (`:360`, one token), `cached` (`:358`), and the reuse gate (`:315`, `snap <= target` vs `snap <= n - 1`) all
  reduce to the base's expressions. Verified by reading, not just claimed.
- For an assistant+think-ending prompt the last forward changes shape T=1 ([think]) → T=2 ([assistant, think])
  (`src/metal/serve.cpp:310`, `:341-365`; `glm_prefix_snapshot.hpp:9-14`). Upstream measured KL=0 at 1,415/12,015
  tokens; on OUR tree nothing in this worktree proves the tokens are identical — tools/test_metal_serve.py needs
  the Mac, and its PROMPT ([1..8], `tools/test_metal_serve.py:14`) does not even end in the pair, so it would not
  exercise the changed shape anyway. The report discloses exactly this (REPORT §2, §5 item 4, open question 4) and
  the proof is the manager's Mac batch: `run.sh ab` (the "part + rest == ref prefix: yes" gate) plus a run whose
  prompt ends in the pair.
- The slots half is OFF by default and nothing in the tree enables it (grep: no SAGUARO_METAL_SLOT* outside
  src/metal/serve.cpp, tests/metal/, docs/SETTINGS.md, scratch/); with the count unset, `init_slots()` returns
  before building a SlotIndex and every use is gated on `slots` (`src/metal/serve.cpp:320-331`), so the OFF path
  is the base's `model.reset()` verbatim.

Action: no code change owed in this worktree; the merge grade (and the CHANGELOG line, REPORT open question 6)
should wait on the Mac batch, and if the pair-ending prompt diverges there, the fallback is an override switch
(SAGUARO_CANCEL_STOP-shaped) defaulting to the old n-1 target. The server half carries the same shape question for
other engines only insofar as the wire already exists — GLM parses PAUSE keep / PAUSE <rid> keep pre-port
(`src/program/generate.cpp:1313-1330`, pause_snapshot with keep at `:2553-2582`), so the cancel path rides a wire
the engines already honour (REPORT §2's claim, verified).

### N1 (NIT) — stale docstring on the changed behaviour

`serve/server.py:2517-2518` (generate's docstring): "A consumer that stops early (or `cancel`) makes the engine
STOP, so it does not run to max_new." On a pause-capable engine the wire is now `PAUSE keep`
(`serve/server.py:2646-2649`, `:2900-2901`) unless SAGUARO_CANCEL_STOP=1. Upstream did not update it either, but
the sentence is now wrong for the default path; one word ("STOP" → "stopped — PAUSE keep where it can pause")
would do. Behaviour is unaffected.

### N2 (NIT) — the port's tests are wired into no runner (disclosed)

- `tests/test_glm_server_pause.py` is at upstream's path, which neither the serve suite nor the tools suite
  discovers (they discover serve/ and tools/; grep finds no reference to it anywhere) — REPORT open question 5.
- The four `tests/metal/*.cpp` are registered in no CMake (verified: no tests/CMakeLists.txt, no add_test for them
  in CMakeLists.txt or cmake/metal_backend.cmake; upstream registers them nowhere either) — the card script
  compiles them directly (REPORT §1). The prefix_test plain (no-define) arm cannot link — upstream's own shape,
  the slot fakes live under TEST_METAL_SLOTS (REPORT open question 3); the slots-OFF behaviour is covered by the
  define's first phase with SAGUARO_METAL_SLOTS=0 (`tests/metal/prefix_test.cpp:74-76`), which is the same code
  path the OFF arm takes.
- The tests themselves DO exercise the change where they run: test_glm_server_pause drives the real
  generate()/_generate_multi finally blocks through object.__new__(StrataEngine) (6 subtests pin the wire per
  multi × pause-capable × override case, `tests/test_glm_server_pause.py:35-56`), and prefix_test.cpp compiles the
  patched serve.cpp itself against a stateful fake (`tests/metal/prefix_test.cpp:2`) pinning the target edges, the
  cancel/reuse, the PAUSE-keep skip (`:97-104`), the longer-snapshot-cannot-serve and mismatch cases, and the disk
  save/restore arm (`:111-125`). Consider wiring both into CI at the merge (manager's call).

### N3 (NIT) — run.sh comment vs command in build mode

`scratch/port-maya-941-metal/run.sh:30` says build configures and builds "maya-metal (+ its tests)", but the
command builds only the `maya-metal` target (`run.sh:439`, `:443`); the metal ctest suite (metal_model_test,
metal_sampler_test, metal_serve_test — `cmake/metal_backend.cmake:120-143`) is not built there. The manager runs
that suite separately (REPORT §5 item 5), so nothing is owed, but the header overstates the mode.

### N4 (NIT) — run.sh slots-scenario comment overstates eviction

`run.sh:21` and `:339-340` describe "prompt B evicts and saves A", but with SAGUARO_METAL_SLOTS=2 nothing is
evicted (A and B both fit the limit of 2); the mechanism graded is the same (A saved to disk when B arrives,
A restored from disk on the third run). Cosmetic.

### N5 (NIT) — /tmp paths kept in the committed tests (disclosed)

`tests/metal/prefix_test.cpp:114`, `slot_state_test.cpp:7`, `slot_index_test.cpp:6`, `slot_metal_test.cpp:21`
carry upstream's /tmp paths (the run copies under scratch/ redirect them; the committed files keep upstream's —
REPORT §1). Only matters when a test runs (the manager's Mac, where /tmp is normal). Not a violation: the port
itself wrote nothing outside the worktree.

## Verified clean (the brief's checks, with file:line)

**Fidelity to upstream (the plan's "port EXACTLY what the PR does"):** the four new headers are byte-identical to
8aa2a54c5 (diffed: glm_prefix_snapshot.hpp, slot_state.hpp, slot_metal.hpp, slot_index.hpp); src/metal/serve.cpp
and glm_metal.hpp differ from upstream only by the house renames (the four SAGUARO_METAL_SLOT* names, the
tree's pre-existing SAGUARO_GLM_LOOP_*/MTP_*/PP_CHUNK/SPLITS/PROFILE renames, "saguaro metal:" log prefixes,
include/maya paths); the tests differ from dcd947c02 only by the prefix_test env rename; serve/server.py and
serve/fake_multi_engine.py match 784ccb37b + c61c89ecd modulo STRATA_CANCEL_STOP → SAGUARO_CANCEL_STOP and the
one disclosed test line (`tests/test_glm_server_pause.py:43`); docs/SETTINGS.md's slots section is upstream's text
with the env rename. No MAYA_METAL_SLOT*/STRATA_CANCEL_STOP names remain anywhere in the tree (grep clean), so
the rename layer's --check claim is consistent. glm_metal.cpp's diff against upstream also shows the tree's
pre-existing memory-pressure code (pressure_tick etc.) — base content, not the port (the port's own diff of
glm_metal.cpp is the 24 slot_snapshot lines only).

**Feature OFF unchanged:** SAGUARO_CANCEL_STOP=1 → the identical STOP writes (`serve/server.py:2650-2655` solo,
`:2902-2907` multi — the else branches are the base's verbatim); engines without `pause` in READY keep
can_pause=False → the STOP path; the slots unset → the base's reset path (`src/metal/serve.cpp:319-331`); plain
PAUSE is untouched by the pause_keep gate (`src/metal/serve.cpp:531` — tools/test_metal_serve.py sends only plain
PAUSE, `tools/test_metal_serve.py:44`, and its `reuse == len(follow) - 1` assertion rides the unchanged
re-save); the can_pause class default (`serve/server.py:1755`) keeps every object.__new__ fake on the STOP path.
Existing serve tests stay compatible: fake_multi_engine's reader takes PAUSE <rid> like STOP (the port's own fix,
`serve/fake_multi_engine.py:45` — needed because the fake declares `pause` at `:95`), the in-process fakes in
test_priority/test_fair/test_lost_read override generate() and never reach the changed finally blocks,
test_engine_stopped's engine says only `stop` (no pause), and fake_solo_parity_engine (declares `pause`, does not
handle PAUSE) is only used where the generator is consumed to the end (serve/test_parity_output.py:68-80,
serve/test_priority.py:1771-1774), so done=True and no wire is written.

**Correctness of the new engine code (read, not just run):** slot_snapshot_load resets first and again on any
failure (`src/metal/glm_metal.cpp:968-978`), sets snap_pos/hx_snap per the invariant slot_metal_blocks enforces
(`src/metal/slot_metal.hpp:10-11`), and ends in the existing snapshot_restore; the two-pass transfer validates
every byte before the second pass touches the backend (`src/metal/slot_state.hpp:84-85`, pinned by
slot_state_test's corruption case asserting dst stays zeroed); SlotIndex::put reserves the exact size before the
pending write and publishes only a verified regular file (`src/metal/slot_index.hpp:51-73`), restore is
longest-first and drops a failed entry (`:77-93`), the private mkdtemp subdirectory keeps restarts from restoring
another model's snapshots (`:34-42`), and the destructor removes it (`:45`); restore's `tokens.size() <= target`
gate (`slot_index.hpp:84`) is what keeps a restored position from exceeding the new read loop's stop
(`src/metal/serve.cpp:341`); the slots put/restore image-hash round-trip is consistent (`serve.cpp:324` stores
cached_img = img_prefix_hash(cached.size()), `:328-330` compares the same function at the entry's length). The
empty-prompt edge (target 0, empty final forward) is invalid input the server never sends, and the base was UB
there anyway (prompt.back() on empty) — not a regression.

**Locks / threads / stdout:** no new locks and no nested acquire — pause() writes proc.stdin unlocked exactly as
the STOP write it replaces (`serve/server.py:2943-2956` vs the base's writes), and it runs before the
_routes_lock block (`:2925`); _tls.rid is set before the try whose finally sends the wire (`:2778` vs `:2789`).
C++ side: pause_keep is a plain atomic on the Input thread's flags (`src/metal/serve.cpp:57`, `:68-71`, cleared
with the others at GEN, `:82-87`; trailing CR/spaces stripped at `:63` so the "PAUSE keep" match is exact);
SlotIndex is single-threaded (the server drives one GEN at a time and drains it to DONE — Input's own comment,
`serve.cpp:80-81`); no new stdout lines from the slot code or the cancel path (the DONE line is unchanged,
`serve.cpp:538-540`), so no line-interleaving exposure.

**Generated-file rule:** serve/qfn_engine.py untouched (empty diff); the brief's extractor rule is moot —
engines/qfn/serve/server.py and tools/saguaro/extract_qfn_engine.py do not exist (3b064de7d, an ancestor of the
base, deleted them); serve/qfn_engine.py's own StrataEngine class (`serve/qfn_engine.py:875`) has its own
generate() and is not reached by the server.py change.

**No paths outside the repo, no secrets:** run.sh reads the config read-only, drops --serve/--ids/
--session-dir/--expert-profile-save(-every) (`run.sh:193-204`) — and with --expert-profile-save dropped the
engine's save_profile is a no-op (`src/metal/glm_metal.cpp:1036`), so no production session state is written;
writes go only under OUT, engine runs are one-shot child processes ended by QUIT/terminate (`run.sh:328-335`,
`:397-404`); the default PYTHON is the house interpreter. Diff scanned for key/secret/password/token patterns:
none. The one network operation (the PR fetch) is the coder's disclosed slip-free exception.

**Commits:** five named-path commits (e93f27e7a, 72b4b1b66, ae7d4fd0c, 523a0f47a, 14f7a54d4), file list matches
the report exactly (17 files); no Co-Authored-By/Claude-Session/Assisted-by trailers (checked); run.sh mode 644
as claimed; REPORT committed -f past the shared exclude with the precedence disclosed (the run brief's "write and
commit it" over the plan's "never commit REPORT/PLAN"), PLAN left uncommitted — the house shape.

**Applicability:** the cited report's item 10 grades #941 "carry" (PORT), not evaluate/conditional
(scratch/port-maya-941-metal/REPORT-up-maya-1207.md:80, :115-118) — the report's §0 stop-gate answer is correct,
and its reading of note 10 ("keep the slots off, take the prefix half" = deployment order, both halves ported)
is consistent with the plan's "port EXACTLY what the PR does" plus the report's own deployment rule.

## Tests

The plan names no test module (REPORT §3 says so too; the sibling precedent ran none either), so none were run
here — this review is static, and its claims were cross-checked against the code rather than taken from the
report (the wire expectations in tests/test_glm_server_pause.py match serve/server.py's code paths line by line;
the header tests pin the header logic; the settings-doc gate's scan — serve/ non-test *.py plus saguaro.py,
tools/test_settings_doc.py:134-150 — is satisfied by the SAGUARO_CANCEL_STOP row at docs/SETTINGS.md:250, and
the four SAGUARO_METAL_SLOT* names are engine-side reads documented by choice). The coder's run claims
(test_glm_server_pause OK, test_settings_doc 5 OK, rename --check CHECK OK, the three host tests rc 0,
prefix_test -DTEST_METAL_SLOTS rc 0, serve.cpp -fsyntax-only rc 0, run.sh bash -n + dry runs) are consistent
with everything checked here; the one build-shape note (the -Wmissing-field-initializers line on
`Server s{model, {}, {}}`, `src/metal/serve.cpp:575`) is real but inert — the maya-metal target links no
maya_warnings (cmake/metal_backend.cmake:116-117 vs CMakeLists.txt:348-356), as the report says.

## GPU tests left to the manager (nothing GPU was run here)

- **Mac Metal (the class the item exists for):** `run.sh build` (the first real compile of the ported Metal code —
  glm_metal.cpp's new methods need the pinned ggml headers); `run.sh slots BIN data/glm5-synth.gguf` (the four
  tests/metal tests on-target with clang++, tools/test_metal_serve.py, and the disk save/restore scenario's
  on/off arms); `run.sh ab maya-metal <GLM config>` (the cancel wire's exactness + speed on the real model —
  M1's gate; use a prompt ending in the assistant+think pair so the changed forward shape is exercised);
  upstream's KL checks at 1,415/12,015 tokens and a cancel-mid-read reuse test; the existing metal ctest suite
  (metal_model_test, metal_sampler_test, metal_serve_test — first Mac build to compile the new headers into
  maya-metal).
- **T4 sm_75 / RX 9070 XT gfx1201 / P40 sm_61:** `run.sh ab` with each class's pause-capable engine
  (GLM/DS4/MM3/Hy4/IK2; an engine whose READY lacks `pause` grades N/A). No build owed on any of them (no
  CUDA/HIP source changed; the engines already speak the PAUSE keep wire). Print per class: exactness (the
  prefix-identity line) and speed on vs off (the follow-up's reuse + wall time), per the 12-07 rule.
- **Merge CI:** the serve suite's cancel/stop-path tests (test_fair, test_priority, test_lost_read, test_stop,
  test_multi, test_engine_stopped) over the server.py change, and the tools suite.

## Reviewer run boundaries

Read-only review: wrote only this file (committed named-path with -f past the shared exclude, the house way per
the 290c025fb precedent); nothing else edited or committed; no attribution lines. No GPU, no engine, no
nvidia-smi, no test module run (the plan names none). Worktree-only with relative paths; the PR's commits were
read from the repo's own object store (refs/pr/941); git plumbing printed the shared gitdir path but no
outside-path file was read, listed or written. No cd, no git stash, no pkill -f/pgrep -f, no sub-agents.
Scratch: this review's diff-verification copies went under scratch/port-maya-941-metal/ (uncommitted,
gitignored; a few same-named working copies of the coder's may have been replaced — the repo is unaffected,
scratch/ holds no tracked content except run.sh).