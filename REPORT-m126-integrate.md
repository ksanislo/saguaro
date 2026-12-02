# M126 - 1.2.6 release integration: report

Base: dev `saguaro/qfn-first` at **3cc532d49** (1.2.6-dev). All eleven branches merged in the plan's order, each a real
`git merge --no-ff` whose commit also drops the task files it brings (REPORT-*, REVIEW-*, FIX-REPORT*, and every new
scratch/ ref/ file), then nine fix commits for what the merges broke. Tip: **4abf9aa6b**. 155 commits, 95 files,
+12,921/-704. Nothing outside this worktree was read or written; no GPU was touched (nvcc compiled, no engine, no test
binary with CUDA/HIP was run, no nvidia-smi).

## 1. The merges, each with its conflicts and their resolution

The full per-hunk adjudication is in each merge commit's message; this is the digest. General rule as planned: dev's
version of anything already reworked there won, the branch's new behaviour was put on top, and every hunk is said
which side won and why.

1. **q1-u84b-ling** - `dae297569` (53 commits, Ling-3.2-air engine intake v1.1.84, offered-but-not-installable).
   6 content conflicts: CMakeLists.txt x2 (dev won: `maya-hy4` naming for rename_upstream, and dev's
   hy4_tp_summer_test block the branch never had); README.md (dev won - the README was reworked around the
   Speeds matrix, the branch's big model table is gone; the not-installable-Ling row lives in docs/MODELS.md and
   docs/AMD_SAGUARO.md); docs/AMD_SAGUARO.md state table (dev's reworked rows won, the branch's new Ling row on
   top); saguaro.py check_pc (union - dev's review-finding-2 hy4/ik2 wording stands, the branch's `ling` step-1
   refusal added under it); serve/test_server.py (union - dev's new test classes kept, the branch's U84b-nit-6
   move adopted: the `__main__` guard now sits only at the file's end); tools/maya_quants.py x2 (union of dev's
   ik2 work and the branch's ling work). **Accident, repaired below: this commit shipped CMakeLists.txt with two
   conflict-marker pairs still in it.** Dropped: REPORT-u84b-ling.md, FIX-REPORT-u84b.md (new), FIX-REPORT.md,
   REVIEW-RESULT.md (dev-dropped, branch-modified).
2. **q1-pr1369-ling** - `893ec7987` (upstream #1369/#1370 on Ling: --layer-split, opt-in --tp, MTP under --tp,
   hpw=1 asymmetric-tp fallback). 1 content conflict: src/kernels/cuda/glmd_dec.cu `mla_dec_ok` - union: dev's
   `any_device` signature/gate won, the branch's `eff_hpw` head-groups test won (the already-merged
   mla_dec_splits/mla_dec bodies call it). Dropped: REPORT-pr1369-ling.md, REVIEW-RESULT.md.
3. **q1-l0-ling-build** - `c0ed68e8b` (the src/ds4 port lands: ling_ds4_compat.cu, EXCLUDE_FROM_ALL lifted -
   saguaro-ling a real target of the default CUDA build, NVIDIA offered, AMD refused in step 1 on the un-run HIP
   compile). 4 content conflicts: CMakeLists.txt saguaro-ling source line (branch won the lift + its compat file,
   dev's hy4_tp.cpp kept); README.md (dev won again, same call as merge 1); docs/AMD_SAGUARO.md (dev's rows won,
   the branch's new builds-for-NVIDIA Ling row replaces merge 1's row); saguaro.py (union, the branch's new AMD
   refusal wording on top of dev's ik2/hy4 message). **This commit also removed merge 1's stray CMakeLists
   markers, resolved as merge 1 intended (dev's side of both hunks), and says so.** Dropped:
   REPORT-l0-ling-build.md, FIX-REPORT.md, REVIEW-RESULT.md.
4. **q1-l3-ling-cpu-pascal-hip** - `7166b37a6` (AVX1 CPU lane refusals gone, second-class Pascal 6.1 via the
   TILE 16 glmd form, #1342's any_device + #1346's gfx11 WMMA decode as SAGUARO_GLMD_MLA_DEC_RDNA). 4 conflict
   areas: glmd_dec.hpp (branch won - its paragraph is dev's plus the 16-cell-tile sentence); glmd_dec.cu x3
   (dev's `c.hpw == 0` first-fit guard won over the branch's `break`, with the branch's cd.hpw/cd.tile inside it;
   dev's eff_hpw helper and gate won (the branch never touched them); the launch grid/smem pair unioned - dev's
   eff_hpw, the branch's c.tile as smem_bytes' second arg); README.md x2 (dev won - both tables the branch edited
   moved to docs/SETUP.md, where the branch's Ling-Pascal sentence was re-homed by hand); saguaro.py and docs
   took the branch clean. CHANGELOG untouched. Dropped: REPORT-l3-ling-cpu-pascal-hip.md, REVIEW-RESULT.md.
5. **q1-l2-ling-server-parity** - `7507ecb72` (engine-side pause made real, fatal trace, conversations kept by
   default + byte-budgeted restore cache). Dev's L4 had already landed the same pause and fatal print the newer
   way, so 12 ling_main.cu hunks resolved dev-wins-there (wire classifier `hit.kind`, `beat("restore")` +
   try/catch on the cut-read keep, shared `install_fatal_trace()` with the branch's local `saguaro_fatal_trace`
   dropped as dead code, ServeLines at dev's early start, dev's READY comment) and the branch's NEW behaviour rode
   on top everywhere it did not collide (snap_budget/snap_ram vars, disk-snaps RAM accounting, push_snap byte
   eviction, default_restore_dir + restore_snapshot_ram_bytes in ling_restore.hpp); ling_restore.hpp's tie comment
   kept dev's wording; ling_unit_test.cpp took the union of both test suites' header list. serve/ untouched by the
   branch - dev's i3 keepread rule and r7 fixes stand. Dropped: REPORT-l2-ling-server-parity.md, FIX-REPORT.md,
   REVIEW-RESULT.md.
6. **q1-l1-ling-elastic** - `518b6b095` (elastic K/V past 262144: ling_vmm.hpp VMM regions behind
   SAGUARO_LING_ELASTIC_KV, elastic YaRN + tests/ling_yarn_test.cpp). 2 conflicts, both union: ling_model.cu's
   layer-load block (dev's tp_layers-vs-layers_ form kept, the branch's elastic start-span backing added under
   it, both closing braces counted); ling_main.cu's reuse-restore call (the branch's try/catch for refused
   snapshots won - ERR + DONE cancel, the loop stands - with dev's `snaps[best_snap].tokens.size()` kept inside
   it, since the branch's `best_len` named its pre-L2 loop). Dropped: REPORT-l1-ling-elastic.md, FIX-REPORT.md,
   REVIEW-RESULT.md.
7. **q1-e1-ernie55** - `81f4ff10b` (ERNIE-5.5-Flash on saguaro-ds4, upstream #1360: ernie5 arch, Baidu renderer,
   pack_ernie55, DS4_ERNIE_RX side card, LICENSE.ernie55, docs/ERNIE55.md). 7 conflict areas: CHANGELOG.md (the
   branch's block sat in 1.2.5 where its base lived - moved into the 1.2.6 draft section as one bullet, wording
   untouched); maya_quants.resolve (union comment + ernie ids); serve/models.py contexts (union - the branch's
   ERNIE_CONTEXTS arm around dev's dict with its ling row); frontend.py OutputParser (union - dev's inkling_note/
   quoted_think_end/reject_tool_protocol kwargs + the branch's ernie arm); serve/server.py (token_only_end: dev
   won the `((...))` shape - ungrouped, the branch's line would let the deepseek template bypass the
   think_end_id test by and/or precedence - with the branch's ERNIE-exception sentence folded into dev's comment;
   parser call: union - the branch's ernie= + dev's IK2_TEXT_PREFILL new_parser(note=...)); ds4_model.cu lane
   blocks (union - the branch's g.edim() for dev's g.dim, dev's adaptive lane_rows/mx_gu kept over the branch's
   fixed RB = 64); docs/MODELS.md (dev's reworked rows/intro/disk-line won, the branch's ERNIE sentence, row and
   size span re-homed into them); saguaro.py's seven hunks (every one a union of dev's Ling work and the branch's
   ERNIE work). The merge left four upstream logprefix strings unrenamed - the rename tool applied in the same
   commit, --check rc=0. Dropped: REPORT-e1-ernie55.md, FIX-REPORT.md, REVIEW-RESULT.md.
8. **q1-e2-ernie-1m-elastic** - `dccc51a8f` (ERNIE contexts to 1M on DS4_ELASTIC_CONV/DS4_ELASTIC_TAKE). 2
   conflicts: CHANGELOG.md (branch's block dropped from 1.2.5 as before; its new Contexts-to-1M paragraph moved
   into the 1.2.6 bullet); docs/MODELS.md table (dev's six reworked rows won, only the branch's updated ERNIE row
   taken). Dropped: REPORT-e2-ernie-1m-elastic.md, REVIEW-RESULT.md.
9. **q1-w3-ui-priority-change** - `d3cbdd9b2` (waiting turns move in the queue via FairLock tags +
   regrade_queued; the key's ceiling on the control as min(asked, ceiling) with capped:true and one log line per
   key; the chat header's H/N/L control). 1 conflict: serve/server.py's /api/conversations/<id>/priority route -
   the branch won the body: dev's R7 inline cap was the same rule one step before this branch's, and the
   (ceiling, key_label) = _key_prio_cap() mechanism enforces it with the queue move; the 400-before-404 rule R7
   pinned survives inside set_conv_priority (priority_level throws before the row lookup). serve/test_priority
   auto-merged over the G5+G9 pins and passes with both sides' tests (101 OK). Dropped:
   REPORT-w3-ui-priority-change.md, REVIEW-RESULT.md.
10. **q1-pr1243-ds4-amd-w4a8** - `2291ed190` (#1243's RDNA4 FP8-matrix prefill for MXFP4 experts,
    SAGUARO_DS4_MXFP4_WMMA_FP8 flipped to default OFF here, card KL script, two test modules). **No conflicts.**
    Dropped: REPORT-pr1243-ds4-amd-w4a8.md, REVIEW-RESULT.md.
11. **q1-pf1-qfn-even-chunks** - `593d0d6bd` (QFN prefill plans on even chunk candidates). **No conflicts.**
    engines/qfn/serve/server.py was NOT touched by the merge, so serve/qfn_engine.py needed no change; it was
    re-extracted per the house rule and came back byte-identical (153 defs). Dropped:
    REPORT-pf1-qfn-even-chunks.md, REVIEW-RESULT.md.

## 2. What the merges broke, and its fix (each its own commit)

- **fix 1 - `257ce558d`**: rename_upstream --check went red after the pr1243 merge - test_ds4_w4a8_switch.py quotes
  the MAYA_DS4_* spellings it asserts are gone and pins the build macros that stay MAYA_*; those string literals
  read as env uses to rename_env's decision pass, so the pass rewrote the MAYA_HAS_WMMA/MAYA_DS4_IQ_ONLY
  build-macro comments in ds4_iq.cu, ds4_pdl.cuh, hy4/ds4/ds4_iq.cu and glm_batch.cu. The test file enters EXC_TEXT
  (the mechanism test_setup_qfn.py uses for deliberate old-name quotes). --check rc=0.
- **fix 2 - `41625325d`**: the moved CHANGELOG bullet linked (MODELS.md) where the root file needs (docs/MODELS.md).
- **fix 3 - `a2a23ba13`**: docs/MODELS.md + tools/test_models_doc.py gained the two new families - the test's own
  message asked for it; MODEL_NAMES/HEADINGS/CONTEXTS/OFFERED/DOC_NAMES entries for ling and ernie, and the
  context-menu sentence each section must state once (Ling 8192-262144, ERNIE 32768-1048576 with the
  elastic-caches pointer).
- **fix 4 - `a98bc61c5`**: my merge-7 resolution duplicated the Inkling row in the setup's model question (nine
  rows, eight families).
- **fix 5 - `cb76aa302`**: the G11 "nothing is engine-less on AMD" picker test now carries L3's one exception -
  Ling's row is marked off on AMD, pinned as such.
- **fix 6 - `979ff287e`**: e1's ERNIE entry read the old config's env under `SAGUARO_DS4_RESERVE_MIB`, a key
  nothing writes (the marker is VRAM_RESERVE_SETUP = SAGUARO_VRAM_RESERVE_SETUP_MB, and mark_reserve's own comment
  says our settings have one name). The read now names the real marker through the constant - the branch's
  keep-the-AMD-reserve branch can actually fire, and no phantom setting needs a docs row.
- **fix 7 - `03798c68e`**: serve/test_loop_guard's exact sampling pins carry W3's `_conv_id` stamp (server.py:6982
  stamps it into every call of the conversation it opens).
- **fix 8 - `438019c5b`**: dev's R7 security pin re-pinned for W3's mechanism - the capped answer carries
  `"capped": true`; the row still lands at the key's ceiling, which is what the test guards.
- **fix 9 - `4abf9aa6b`**: NO_LIVE_TURBO's pin learned the ling row the intake added to serve/server.py.

**Disclosed: merge 1's accident.** `dae297569` committed CMakeLists.txt with two conflict-marker pairs (the hy4
hunks I staged without editing), and merge 2 propagated them. No build ran while they stood - merge 3's commit
removed them, resolved exactly as merge 1 intended (dev's side of both hunks), and says so; the sm_75 configure
and build below ran only against the repaired file.

## 3. Runs (all CPU-only, one module at a time; no GPU)

Toolchain: g++ 14.2.0, cmake + ninja, nvcc **13.1** at /usr/local/cuda (system), venv
/opt/llm/saguaro/.venv/bin/python 3.13. third_party/llama.cpp fetched at the pin (3cf03257f) through
setup.get_llama_cpp() - the QFN engine's ggml source.

**Build (plan's step):** `cmake -G Ninja -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
-DMAYA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSAGUARO_QFN=ON` into
scratch/build-m126 - configure rc=0, **212/212 steps, 0 FAILED**. Linked engines (never run): saguaro-glm
(maya) 97.8 MB, saguaro-ds4 55.7 MB, saguaro-mm3 32.6 MB, saguaro-hy4 24.8 MB, saguaro-ik2 15.9 MB,
**saguaro-ling 27.0 MB** (the L0 target, in the default build now) and qfn/saguaro-qfn 83.3 MB (the ExternalProject
qfn_engine). CUDA 13.1 dropped Pascal, so the sm_61 row stays a card-box item (L3 said so itself).

**Python (plan's suites):**
- `python -m unittest discover -s tools -p "test_*.py"` - **1644 tests, OK (skipped=73)**.
- serve suite (`discover -s serve -t .`, one process, twice): **1388 tests, 1384 pass (skipped=16) + the same 4
  process-control errors both times** - test_load_crash.RealCrash's direct-start, test_starting.RealStart's
  failed-load, test_stop's two SIGHUP tests, all `p.wait(...)` timeouts. **Pre-existing, not merge damage: a full
  one-process run of dev HEAD 3cc532d49 in a scratch worktree fails exactly those four** (1375 tests, same
  errors; the worktree was removed after). Each module passes standalone here: test_load_crash OK, test_starting
  OK, test_stop OK (skipped=1), and the three together in one process OK - it is suite-order/context on this PC.
  (The same modules pass standalone on the branches too - test_stop 20 OK is in W3's review's run list; this PC's
  one-process behaviour is the difference, and CI's runner is the arbiter.) Listed as an open question.
- Standalone runs of the modules the fixes touched: test_loop_guard 12 OK, test_security 33 OK,
  test_new_engines_ui 41 OK, test_priority 101 OK, test_setup_qfn 159 OK (skipped=1), test_settings_doc 5 OK,
  test_models_doc 6 OK, test_setup_amd 35 OK, test_docs_new_engines 7 OK, test_ernie55 8 OK,
  test_ds4_w4a8_switch 20 OK, card_tests.test_ds4_w4a8_kl 26 OK, test_maya_quants 26 OK (skipped=1),
  test_setup_ling 32 OK (skipped=1), test_ling_fit 12 OK.
- tests.yml's own script steps: tools/test_settings_doc.py, tools/test_models_doc.py, tools/test_api_doc.py - all
  OK run as scripts.

**C++ (every test tests.yml runs, on its verbatim g++ lines):** glm_memory_test - passed;
ds4_cpu_prepare_rows_test - OK; ds4_cpu_prepare_stub_test - OK; **ling_unit_test - ALL PASSED** (both suites:
dev's control-line/deepest-prefix tests and the branch's default_restore_dir/RAM-bytes tests);
hy4_tp_summer_test - PASS. Beyond tests.yml: ling_yarn_test (the L1 mirror test) 24000 checks 0 failures, and the
QFN prefill_plan_test compiles and prints ok.

**Check scripts:** tools/saguaro/rename_upstream.py --check **rc=0**; tools/check_hip_compat.py **rc=0**;
tools/check_pre75.py **rc=0** (86 CUDA sources of the Pascal-tier engines clean). node --check clean on
chat-view.js, chats.js, monitor.js; bash -n clean on tools/card_tests/ds4_w4a8_kl.sh; serve/qfn_engine.py
byte-identical from its generator (engines/qfn/serve/server.py not in any merge).

## 4. Files

95 files changed overall: the Ling stack (src/ling/* incl. ling_vmm.hpp, include/maya/{core/glm_env.hpp,
kernels/glmd_*}, src/kernels/cuda/glmd_*, tools/{ling_fit,test_setup_ling,test_ling_fit,hip_syntax_check}.py,
tests/ling_*); the ERNIE stack (src/ds4/{ds4_model.cu,ds4_kernels.cu*,ds4_ernie_rx.*}, serve/{ernie55_encoding.py,
test_ernie55.py}, tools/ds4/{pack_ernie55.py,download_ernie55.json,ref_ernie55.py}, LICENSE.ernie55,
docs/ERNIE55.md); W4A8 (src/ds4/ds4_gguf.cu, tests/ds4_gguf_test.cu, tools/{test_ds4_w4a8_switch.py,
card_tests/ds4_w4a8_kl.*}); QFN (engines/qfn/{src/program/generate.cpp,
include/strata/program/prefill_plan.hpp, tests/program/prefill_plan_test.cpp}); UI (serve/web/{chat-view.js,
chats.js, monitor.js}, serve/{server.py,test_priority.py,test_loop_guard.py,test_security.py,
test_new_engines_ui.py}); saguaro.py, setup integration, docs/{MODELS,SETTINGS,LING,AMD_SAGUARO,SETUP}.md,
CHANGELOG.md (1.2.6 section only), tools/saguaro/rename_rules.py, tools/test_models_doc.py, tools/test_setup_amd.py,
CMakeLists.txt. Task files (REPORT-*, REVIEW-*, FIX-REPORT*) were dropped in every merge commit and exist nowhere
in the tree.

## 5. Card smokes the manager owes (nothing here ran on a card)

Named in the plan first:
- **Ling on AMD** - tools/hip_syntax_check.py's src/ling arm (the L2 gate, gfx1100 + gfx1201); an RX 7900/9000 or
  Halo end-to-end set-up + read/answer; the SAGUARO_GLMD_MLA_DEC_RDNA=1 decode row (upstream's 3x RX 7900 XTX
  16.08 -> 12.88 ms/step, ~91.5 tok/s at 32K with drafting) and the =0 off row; Ling's picker row lifts on AMD
  when the syntax check lands (test_setup_amd fix 5 names it).
- **ERNIE on AMD** - ds4's ERNIE path on a pure-AMD PC (the HIP build compiles, no AMD run measured anywhere);
  the DS4_ERNIE_RX opt-in side card beside an NVIDIA one (RX 6700: 2977 experts held, 44% of picks, decode
  20.4-21.5 tok/s per e1's CHANGELOG line); ERNIE 1M elastic (DS4_ELASTIC_CONV / DS4_ELASTIC_TAKE: a
  --max-context 1048576 costs a short chat nothing at the load; a conversation takes expert slots as it outgrows
  the pool and gives them back) on the 9070 XT.
- **DS4 W4A8 on AMD** - SAGUARO_DS4_MXFP4_WMMA_FP8=1/2 on gfx1201 (and gfx1100 syntax), the KL run
  tools/card_tests/ds4_w4a8_kl.sh that decides the AMD default, ds4_gguf_test digests on the card.
- **QFN even chunks** - a prefill plan on a real box: the even-chunk candidates, the plan line and the ring
  choice, and one read/answer row at the chosen chunk.
- **UI priority control** - browser by eye: the chat-header H/N/L control (menu opening leftward, keyboard, the
  capped toast, a phone width); a waiting turn raised moves in line under RAM pressure; a batch slot pressed to
  Low and back on --batch and the same on the --parallel engines; the ceiling over a real api_key object and its
  one log line; tools/test_golden.py.

Carried from the merged branches' own owed lists:
- **Ling (all engines rows)** - the end-to-end PAUSE/keepread rows with reuse>0 continuations, the READY words
  with no restore points, kill -SEGV/-ABRT showing the shared FATAL trace (L4); the default restore folder kept
  across restarts + the byte-budget eviction line (L2); ling_mv_heads_parity_test, ling_kernels_test,
  ling_mixed_gu_test (L0); elastic K/V: reads past 262144 on the VMM pool, SAGUARO_LING_ELASTIC_KV=0 keeping the
  static caches, and the elastic-YaRN kernels-vs-ref numbers (L1); **the CUDA 12.x sm_61 build + a P40 run with
  the TILE 16 `37,056 B` log line and the TILE 16-vs-32 numeric comparison** (L3 - CUDA 13.1 here cannot make
  sm_61 at all); --tp multi-GPU rows incl. the asymmetric-tp H%8 shape (pr1369).
- **QFN** - the Pascal sm_61 twins row (pre75 stays clean on the gate here, the build is a P40-box item).

## 6. Open questions

1. The 4 serve-discovery errors: reproduced identical on the dev-HEAD baseline in one process on this PC and gone
   module-alone - environment, not merge. Worth a CI confirmation on the first push (CI's own run of this suite
   is green on dev).
2. Fix 6 rewires e1's dead `SAGUARO_DS4_RESERVE_MIB` read onto the real VRAM_RESERVE_SETUP marker - if e1's author
   instead meant a new ERNIE-only setting, the branch should say so and SETTINGS.md gains a row.
3. Docs/comments kept from the branches quote the dropped task files by name (`FIX-REPORT-u84b.md` in
   docs/MODELS.md/AMD_SAGUARO.md/saguaro.py, `REPORT-l0-ling-build.md` in AMD_SAGUARO.md,
   `REPORT-u85-merge.md` in maya_quants' comment). Dangling by the plan's drop policy; a product pass may reword
   them (no test reads those references).
4. ERNIE is offered on AMD by the picker (family_unavailable("ernie", "hip") is None) while its row and docs say
   no AMD run is measured - matching e1's intent; the AMD-listing judgement (L0's OQ2) stays the manager's.
5. u84b review nits ride in unaddressed by design (model_file_of reads --gguf/-m where the engine also reads
   --model; saguaro.py:814-era count wording), as do W3's review Lows L1-L7 (the persisted chat.conv id skew,
   the fifo_prio set outside _cv window, the cap line before the 404 lookup, the entry-field comment, the shared
   menu-open flag, the up-only ceiling) - none block the merge, all are theirs to fix forward.
6. L3's OQ rides too: the upstream MAYA_GLMD_* name clash at the next sync (the RDNA switch is this tree's
   SAGUARO_ rename of upstream's MAYA_ one; the collisions line in rename --check - MAYA_LINK_PICK,
   STRATA_LOGPOS, MAYA_BUILD_ID, MAYA_DS4_* - is that watch).
7. The Ling AMD offer flip (dropping LING_HIP_PENDING) is gated on the src/ling hip_syntax_check row - the card,
   not this box.
