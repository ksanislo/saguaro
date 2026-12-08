# REVIEW-RESULT.md - int-135b review (local agent, read-only)

VERDICT: **MERGE-WITH-NITS** over `ec20e9978..HEAD` (28 first-parent commits: 20 branch merges - two of them empty
and saying why - 7 named-path nit/classification/CHANGELOG/suite-fix commits, and the single-file report; 120
commits counting the branches' own; 67 files, +5713/-228). The merged code is correct and on-plan: all four new
engine switches (`SAGUARO_SOLO_IN_PLACE`, `SAGUARO_KV_RESIDENT_ELASTIC` + `_MAX`/`_STEP`, `SAGUARO_BURST_EDIT`,
`SAGUARO_KV_ELASTIC_VRAM`) are gated off by default and the feature-OFF paths verify behaviourally identical (one
necessary new device memset noted at O1 - it is part of the OFF path's correctness, not a deviation from it); no
nested acquire of a non-reentrant lock on any new lock; the generated-file rule is not engaged (`serve/qfn_engine.py`
is the source in this tree - the generator and `engines/qfn/serve/` were deleted by `3b064de7d`, an ancestor of the
base); the changes are tested where they can be off-card (five pure-C++ tests rebuilt from committed source and run
here, the new Python test modules green in the suites); and both plan-named suites re-run at HEAD are green except
the one failure the report discloses (the repo-tidy guard over the tracked report) and one pre-existing flake proven
unrelated to the diff. The findings are two report-wording LOWs, one pathological harness edge, and six verified
observations; none blocks the code and none needs a code change. GPU tests: the report §6's manager list stands
unchanged - nothing GPU was run here.

## Findings, by severity

### F1 (LOW, report wording) - REPORT-int-135b.md:153's serve-test arithmetic does not reproduce

REPORT:153-154 says "The 3 tests over the base's 1751 are the merges' additions to the existing serve modules".
Verified against the tree: the base `ec20e9978`'s serve suite collects **1749** tests (loader enumeration of a
`git archive` of the base into scratch/basewt), the diff adds **5** serve test methods and removes 0
(serve/test_dashboard.py `test_speculation_keeps_the_running_totals_across_a_zero_second`,
serve/test_models.py `test_glm_on_a_mac_reads_its_gguf`, serve/test_new_engines_ui.py
`test_the_card_names_the_engine_backend`, serve/test_qfn_batch_stats.py
`test_the_running_totals_sum_the_per_window_deltas` + `test_the_stat_running_totals_sum_every_window`), and HEAD
runs **1754** (matching the report's record and my re-run). 1749 + 5 = 1754 is the consistent arithmetic; the
"1751" is inherited from the previous integration's recorded number (its review e91184597 says "serve 1751 OK"),
which does not match this base tree's collection. The substance - the merges added serve tests, all five pin the
merged changes, `skipped=24` matches the previous run - holds; only the two numbers are off.

### F2 (LOW, report wording) - REPORT-int-135b.md:132's warning clause is inverted, and the "+488" is loose

REPORT:129-134 says the g++ warnings are "exactly the nine known pre-existing sites ... and none is in a file the
merges did not touch". From `build-engine.log` (present, 242 KB): exactly **9** g++ warnings, at the nine named
sites (conversation_file.cpp:1395/:1540, layer.cpp:611/:3743/:3814/:4106/:4256, verify.cpp:3778,
generate.cpp:17779), all pre-existing kinds (misleading-indentation, unused-variable,
missing-field-initializers). But conversation_file.cpp and verify.cpp are files the merges did **not** touch (they
are not among the 67), so for three of the nine the clause says the opposite of the truth - those warnings are
pre-existing precisely because those files are untouched (the intended reading is presumably "none is NEW in a file
the merges did touch", which the enumeration supports). And "+488 by kv-vram-elastic's additions" does not apply
uniformly: layer.cpp:611 is base's 609 - a +2 shift from the two added includes at the file's top (verified against
the base blob); the shift grows with each hunk further down. The substance (exactly nine, the named sites, none
new, the binary 108,684,936 B and archs [75] in `scratch/build-int135b-cuda/QFN-BUILD.json`) all verify.

### F3 (LOW, harness edge) - tools/card_tests/harness/win4.sh:56 truncates the pid file before the lock

`: > "$PIDF"` runs at window start, before `acquire()`. Two windows started with the SAME NAME concurrently: B
truncates A's pid record while A is still running, and A's cleanup (`kill_servers`, win4.sh:121-135) then kills
none of the servers A recorded before the truncation - they leak. The trigger is pathological (NAME is the window's
identity and the flock serialises distinct names; a same-name double start is operator error, and the old
kill-by-port the branch replaced had its own cross-window failure), and the manager's install decision for win4.sh
(REPORT §6 item 6) covers it; moving the truncation after `acquire`, or giving the default PIDF a `$$` suffix,
would close it. Not blocking; noted because the brief asks for the locks/threads read and this is the one edge the
protocol leaves open.

### Observations (verified, no action asked)

- **O1 (the one new device op on the OFF path - necessary and correct).** engines/qfn/src/core/layer.cpp:3514-3517:
  `qsa_state_init`'s mode-1 path now zeroes the whole ctl array unconditionally before `kv_stream_reset`, because
  `reset_kernel` now PRESERVES ctl[10] for every caller (engines/qfn/src/kernels/cuda/kv_stream.cu:187:
  `if (i0 < kKvCtlInts && i0 != kKvCtlLiveSlots) m.ctl[i0] = 0;`). With the switch off a state must read
  ctl[10] = 0 - the resolve kernel's fallback (kv_stream.cu:166, via kv_resident_elastic.hpp's `kvw_ctl_live_slots`)
  treats ANY positive value as the live slot count - and the carved arena is not guaranteed zeroed, so the memset
  is required FOR the off path, not a deviation from it. End state is identical to base (reset zeroes the other 15
  ints and the slot metadata exactly as before; same stream, ordered). One extra 64-byte memset per mode-1 state
  init at load; no observable behaviour change. The CHANGELOG's "off, the window is carved as today, byte for byte"
  is about the carve, which is true (layer.cpp:3084-3086/:3141-3142: `win` false -> `win_slots == p.slots`, no
  window range, the pool/map carves reduce to the old expressions).
- **O2 (release_gate's pgrep self-exclusion - fragile but correct today).** tools/release_gate.py:228's p40_stop
  `pgrep -f "serve/server.py.*$P40_CFG"`: the remote script's own `bash -c` process carries the whole script in its
  cmdline. Today the script text never places the expanded config name AFTER a "serve/server.py" occurrence (the
  `P40_CFG=` assignment precedes the pgrep line, and the step scripts name the beta's config, not Paul's), so the
  script cannot match its own pattern - and the beta-name filter at :229 is a second defence even if a future edit
  reorders the text. The branch's 17 ProdClear/RunHost tests (tools/test_release_gate.py) pin the generated script
  text. Noted for the manager's host day, where the real processes answer.
- **O3 (the beat thread can briefly block on g_win_mu - latency, not a deadlock).** generate.cpp:14559-14560's
  `vl_split` calls `qsa_window_mapped_bytes` (layer.cpp:2495-2500) from VramLive's beat thread, taking `g_win_mu`;
  the serve thread holds it across a window grow's map/memset phase (layer.cpp:2298-2350). No lock-order
  inversion: the slot-budget lock is never taken under `g_win_mu` (the room phase is before it, layer.cpp:2272-2286,
  and the refused hand-back is after it, :2353-2360), and the only nesting is `g_win_mu` -> a VmmRange internal
  mutex, in the same order on both threads. The beat computes display lines; blocking it for the duration of one
  grow's map is benign. The kv-elastic borrow block's `kv_el_mu` (generate.cpp:16108-16118) is held only for the
  clock comparison, its fprintf outside.
- **O4 (the three new headers lack EOF newlines).** engines/qfn/include/strata/core/kv_elastic_vram.hpp:166,
  .../kv_resident_elastic.hpp:213, .../strata/program/solo_in_place.hpp:49 - the b743539fb nit commit added EOF
  newlines to the two new test modules "as every other file here does", but the elastic family's headers do not
  carry one; the pre-existing vram_giveway.hpp does not either (the convention is mixed), so this is consistent
  within the family. Cosmetic.
- **O5 (the branch ref carries one unmerged artefact commit).** `saguaro/q1-ui-drafts-kept2`'s ref is at
  `7c6ef9294` ("the fix report", FIX-REPORT.md only, +140, committed 26 min after the 12:17 merge), a direct child
  of the merged tip `95d89f6f4` - a task artefact the plan's drop rule correctly excludes, adding no code, so every
  fix it maps to is already on the branch and merged (the other 19 branch refs are ancestors of HEAD, verified with
  `git merge-base --is-ancestor`). Readable in the branch's history; nothing owed to the tree.
- **O6 (the "1.3.6" labels vs the 1.3.5 CHANGELOG).** CMakeLists.txt:1608/:1642/:1677 and tools/ling_fit.py:382
  label win2-ling "since 1.3.6" while CHANGELOG.md:22 carries its line under "### Saguaro 1.3.5 (unreleased)". This
  is the win2-ling branch's own convention (45c9b27bd says "(1.3.6, PART2 item C)"; the ik2 precedent at
  saguaro.py:12261 carries the same label), wording only - and the win2-ling review's F4 already leaves the family
  of stale strings to the manager's Windows-build-status decision. No action in this merge.

## The brief's checks, and what verified each

1. **Correctness bugs** - none found. The batch-window rebuild (generate.cpp:16530-16560) is slot-set-identical
   with the flag off: the old for-condition bound moved inside as the same `break` check (:16538), `w = 1` for the
   batch-MTP case (:16549-16550), the `S + 1 + w` skip is subsumed by the break check when off. `keep_prefix` at
   T = 2 is the old two-row expression term for term (solo_in_place.hpp:37-50, checked by the 24-check test);
   `chain_drafts`' caps include the negative-`left` and zero-`max_drafts` edges (the `w > 0` guard,
   solo_in_place.hpp:22-29). The chain's row copies fit their buffers: `nr <= solo_s_mtp <= o.spec` and the slot
   residual buffer holds `o.spec` rows (`max(o.spec, kVerifyMaxT)` under SAGUARO_FAST_LANE, generate.cpp:11331),
   `sl.draft` is `array<int32_t, kVerifyMaxT>` (generate.cpp:14816) and `nr <= kVerifyMaxT`; `draft()`'s extra
   `min_p`/`n_draft` params are pre-existing defaults (engines/qfn/include/strata/core/mtp.hpp:111-112 - the file
   is untouched by the diff), so the off-path call is the old six-argument call. `sha256_ok`'s bool -> matched-sha
   change is compatible with every caller (saguaro.py:4296 handles None; :4855/:5164 are truthiness;
   tools/test_maya_models.py:92-94 are assertTrue/assertFalse). `do_update`'s aside rollbacks never replace over a
   running file and reduce to the pre-diff code on Linux (`aside_if_in_use` returns `(p, None, None)` there,
   saguaro.py:3879-3885; every `aside is not None` guard skips; the merged rollback read end to end,
   saguaro.py:4071-4126). `graft_model_file` catches GraftRefused/OSError/URLError/ValueError internally
   (tools/qwen4_graft.py:392-397), so "a failure is said, not fatal" holds for the known modes; the GRAFTS table's
   old shas match the base models.json's and `tools/test_qwen4_graft.py` checks the table against the catalog (ran
   green). The reset/release kernel changes read sound: the resolve sweep's bound falls back to `m.n_slots` when
   ctl[10] is 0 (kv_stream.cu:166), reset clears the grown range via the preserved live count (:185-188), and the
   release kernel re-points `page_table` before the unmap (the shrink's order, layer.cpp:2443-2460: sync, evict,
   sync, unmap, hand back outside the lock, ctl[10] down).
2. **Feature-OFF unchanged** - per switch, all read in the merged tree: `SAGUARO_SOLO_IN_PLACE`
   (generate.cpp:6332-6334 env, :6334 implies only at `o.batch >= 2`, :6363-6366 gate off + said line; off ->
   `solo_chain` false :16541, `win_need` = today's :16523, keep expression = the old ternary :16672-16676,
   `draft_off +=` = the old +1-when-batch-mtp :16699-16701, the INFO word absent :14235-14237, the admission
   min_p = the old 0.0f :26547-26549). `SAGUARO_KV_RESIDENT_ELASTIC` (gate + fallback line generate.cpp:6167-6194;
   `qsa_set_kv_resident_elastic` layer.cpp:2631-2639; off -> `win` false at every carve point layer.cpp:3084-3086,
   :3141-3142, the fill memsets under `if (win)` :3333-3339, `kv_window_step` returns at its first line
   generate.cpp:16004, `qsa_window_mapped_bytes` 0 with no windows on the card layer.cpp:2495-2500, the VramLive
   term guarded by `vl_kv_win` generate.cpp:14547/:14559, the session fits no-ops session.cpp:219-221 with
   `win_elastic < 0`, the slots-grow retry gated by `qsa_kv_resident_elastic()` session.cpp:307-311; the one
   unconditional addition is the necessary ctl memset, O1). `SAGUARO_BURST_EDIT` (generate.cpp:14644/:27834; off
   -> `set_burst_edit` never called, `propose()`'s `best_score` tracks `best_len` exactly when `relock` is false -
   suffix_drafter.cpp:74-92, `score = len` and both start at 0 - and `cursor_` is written only under `burst_edit_`
   :92; the policy's streak is guarded draft_policy.cpp:166/:263 and `burst_active()` is false, so the per-round
   `set_burst_active(false)` at the three propose sites is a no-op). `SAGUARO_KV_ELASTIC_VRAM`
   (kv_elastic_vram.hpp:44-50, env nonzero; off -> generate.cpp:16101's block never runs, the statics untouched).
   The Windows-only changes are Windows-only by construction: `file_in_use` returns False off WIN (saguaro.py:3866),
   `HY4_EXE`'s `.exe` behind `WIN` (saguaro.py:821/:1414), hy4's `<process.h>` behind `_WIN32`
   (src/hy4/hy4_main.cpp:112-114), the CMake ling gate a no-op where WIN32 is false (CMakeLists.txt:1642-1646),
   `exe()`/`default_lib()`/`Plan.run`'s bytes identical off `win32` (the same ASCII bytes reach curl).
   models-page-metal falls through for every non-Mac GLM config (serve/models.py:231-237's if/elif); ui-drafts-kept2's
   server.js chain prefers the running totals only when present and falls back to the old delta/share path
   (serve/web/server.js:322-330); the docs carry no code.
3. **Locks / threads / stdout** - `g_win_mu` (non-recursive): every acquire site takes it once and releases before
   touching the slot-budget lock or the driver (layer.cpp:2236/:2248/:2306/:2386/:2401/:2432/:2456/:2491/:2496/:2507/:2524
   read one by one; the grow's map phase is the only long hold, O3); no site nests it. `kv_el_mu`: one short hold
   (generate.cpp:16108-16118). win4.sh: one flock on fd 9 held for the whole window, the wait loop releases
   (`flock -u 9`, win4.sh:107) before sleeping, the EXIT/INT/TERM trap releases the claim under the still-held lock
   (:66-78), `kill -9` releases it with the process. release_gate: no locks - ssh + the trap-EXIT restore
   (tools/release_gate.py:139-157). stdout: every new engine line is a single `fprintf`/`printf` from the serve
   thread - grow/shrink one line per event (layer.cpp:2344-2350/:2470-2476), the borrow line rate-limited under
   `kv_el_mu` and printed outside it, the window's load/fallback lines one-shot (a function-static, layer.cpp:3183),
   `bdone_say` (generate.cpp:14931-14939) writes one stderr line after the BDONE printf and before the same
   thread's `fflush(stdout)` - no partial-line interleaving introduced; the VramLive beat's per-card lines keep the
   pre-existing single-printf shape.
4. **The generated-file rule** - not engaged, verified: `3b064de7d` ("QFN: serve/qfn_engine.py is the source;
   delete Strata's dead server") is an ancestor of the base (`git merge-base --is-ancestor`), and neither
   `tools/saguaro/extract_qfn_engine.py` nor `engines/qfn/serve/` exists in this tree. The in-range touch
   (serve/qfn_engine.py:1509-1537, ui-drafts-kept2's running totals on `_parse_stat`) is an edit of the source
   file itself, disclosed in the merge message 5f33a0682; the previous integration's review (e91184597) reached the
   same conclusion for the same tree.
5. **Tests that really exercise the change** - the five pure-C++ tests were rebuilt from committed source and run
   here (g++ -std=c++17, scratch/cppcheck/): solo_in_place_test 24 checks OK, kv_elastic_vram_test 34 OK,
   kv_resident_elastic_test 55 OK, vmm_grow_test 59 OK (including the merge's new window-as-third-customer block,
   vmm_grow_test.cpp:277-310), suffix_drafter_test OK and draft_policy_test PASS (the burst streak checks and the
   on/off greedy-identity simulation - the copy corpus arms the re-lock 13 of 24 rounds, matching the merge
   message's claim, so the identity test is not vacuous). The Python side: test_win4 7/7 run here; the graft's
   test_qwen4_graft (table vs models.json), the update's +12 UpdateWithAnEngineInUse (with the file's HAVE_GIT
   guard, the N1 nit answered), the gate's +17 ProdClear/RunHost, the five new serve tests, and the win2-tools /
   drafter-audit / ling / hy4 / crosscheck modules all ran green inside the two suites. What is NOT unit-tested and
   is the manager's card: the batch window's on-GPU behaviour (slot-alone-speed's A/B), the window's on-card
   grow/shrink and the release kernel under load, burst-a's on-card speed, the Windows paths - all on the report
   §6 list, unchanged.
6. **No paths outside the repo, no secrets** - the added lines of the full diff scanned: the only out-of-repo
   paths are (a) the host protocol files the release gate and win4.sh exist to operate on (/tmp/gpu-status,
   /tmp/gpu-status.lock, /tmp/mangonel.hold, /tmp/paul.hold - win4.sh's are env-overridable for the worktree tests,
   the gate's are the house claim convention, documented at tools/release_gate.py:96-103), (b) dmtp_ref.py:31's
   legacy dev folder, now behind `isdir` with a documented fallback (the branch's own approved fix), (c) the
   report's own disclosures (the venv path, the exclude paths). No credentials: the diff's only secret-looking
   string is the pre-existing fake test fixture `hf_secret_value` (tools/test_setup_qwen4.py - the assertion change
   there is str -> bytes for Plan.run's new stdin); the GRAFTS sha256 values are published model hashes, not
   secrets.

## What I ran (all CPU-only - no engine run, no nvidia-smi, no CUDA/HIP test binary; `CUDA_VISIBLE_DEVICES=`
## empty; the venv is /opt/llm/saguaro/.venv/bin/python; temp files under scratch/)

- git reads only (rev-list, merge-base, branch --contains, check-ignore --no-index, show, archive), source reads,
  the diff. Nothing outside the worktree read, listed or written (the shared exclude queried through `git
  check-ignore`, not read as a file).
- The five pure-C++ tests, rebuilt and run (above). No engine build: the report's CUDA build's artefacts were
  verified instead (the binary's size, QFN-BUILD.json's archs/src, build-engine.log's nine warnings - F2), and the
  merged `.cu` (kv_stream.cu) compiled clean under that build per the log.
- **tools suite**: `Ran 2462 tests in 505.3s - FAILED (failures=1, skipped=22)`, 0 errors
  (scratch/review-tools-suite.log). The one failure is `test_repo_tidy.test_no_task_files_tracked` over the tracked
  `REPORT-int-135b.md` - exactly the artefact REPORT:173-175 discloses ("the suites of record ran before the report
  existed; the next dev merge drops the report"); the report's record run (2462 OK) predates the report's tracking.
- **serve suite**: `Ran 1754 tests in 1087.2s - FAILED (failures=1, skipped=24)`, 0 errors
  (scratch/review-serve-suite.log). The one failure is `serve.test_mcp.Client.test_crash_mid_call_then_restart`
  (serve/test_mcp.py:150) - a pre-existing flake, proven unrelated: serve/test_mcp.py and serve/mcp_fake_server.py
  are byte-identical to base (empty diff), the fake server writes "dying on purpose" to stderr and then
  `os._exit(3)` (serve/mcp_fake_server.py:79-81), racing the hub's stderr read; it passes 3/3 alone. The report's
  record run is 1754 OK (skipped=24) - the same count and skips as mine.
- test_win4 alone: 7/7 OK. py_compile clean on the 14 changed Python files; `bash -n` clean on win4.sh.
- The base serve suite's enumeration (scratch/basewt): 1749 (F1).

## GPU / Windows tests left to the manager (none run here)

The report §6's list stands as written: the first real HIP build of the merged tree and the Ling Windows HIP build
plus the AMD/NVIDIA Windows end-to-end runs and the never-exercised `windows.yml` job (Actions off, Ken's call);
slot-alone-speed's A/B, kv-vram-elastic's GPU batch (the grow/shrink on-card, the giveway interaction, the
release-kernel eviction under load - the merged kv_stream.cu is the only `.cu` file the merges changed and it
compiled clean under CUDA), kv-elastic-vram's A/B behind its mechanism blocker, burst-a's card check; the
prompt-reserve decision (`beca19411` on `saguaro/q1-qfn-prompt-reserve`, not on the plan's list, not merged);
win2-update's and the tools' real-PC lists; win4.sh's install into the live harness folder (F3 rides that decision);
gate-prod-stop's open questions (O2 rides them); win2-ling F4's stale strings (O6); kv-vram-elastic LOW-6's wiring.
This review adds nothing to the GPU list.

## Hygiene

28 first-parent commits, each with its ledger in the message; the two empty merges (3d39ccb27, 9309430db) carry two
parents and say why (verified: zero files changed against each first parent); no attribution lines in any of the
120 commits (grep across all messages); the report commit (ecfa9f72d) touches exactly one file, force-added past
the shared exclude that names it (line 695, verified with `git check-ignore --no-index` - the house way);
`PLAN-int-135b.md` untracked (exclude:694), `scratch/` gitignored (.gitignore:22); the tree was clean before this
review and carries only this file and my scratch logs after it; the 20 merges match the plan's branch list (19
refs verified ancestors of HEAD; ui-drafts-kept2's ref carries O5's one extra artefact commit). No code edited;
REVIEW-RESULT.md is the only file written, and it is force-added past the shared exclude that names it (line 42),
the house way; nothing else committed; no attribution lines.