# M126 review (local agent) - read-only; writes REVIEW-RESULT.md only

MERGE-WITH-NITS

Reviewed `git diff 3cc532d4995db8d1c01c0b28329f6ba33e85cb54..HEAD` (157 commits, 96 files, +13,158/-704; tip bf562a58b -
the report's 4abf9aa6b plus its own two commits a75877c9a/bf562a58b) against PLAN-m126-integrate.md and
REPORT-m126-integrate.md. Everything the plan ordered is in and the tree is green on this PC (runs in §3); the findings
are one docs-placement slip against an explicit plan rule and the carried, disclosed nits. No GPU was run here: nvcc
compiled, no engine, no CUDA/HIP test binary, no nvidia-smi load; nothing outside this worktree read or written; all
temp files and logs under scratch/.

## 1. Findings by severity

**MEDIUM - the W3 CHANGELOG item sits in the released 1.2.5 section, not the 1.2.6 draft.** CHANGELOG.md:319-325
("A conversation's priority takes effect where it stands...") sits under `### Saguaro 1.2.5 (2026-12-01)` (:62, next
header :520), while the 1.2.6 draft section is :22-61. The plan is explicit: "the CHANGELOG has a 1.2.6 section - put
each branch's lines into THAT section, never a 1.2.5 one". The branch itself wrote the item into what was its
1.2.5-draft seat and its own review flagged it (c39f1385c, Low L6: "the CHANGELOG item sits in 1.2.5-draft as the
report says"); merge 9 (d3cbdd9b2) took CHANGELOG with no conflict (`git show d3cbdd9b2 -- CHANGELOG.md` is empty) and
the coder did not re-home it - unlike merges 7/8, where they moved e1/e2's blocks into 1.2.6 exactly as the plan asks
(the ERNIE bullet at :46-60 is correctly placed). A released section now advertises an unreleased feature; docs-only,
one move fixes it. The report's §1.9 does not mention the placement, so this is the one merge whose CHANGELOG handling
does not match the plan.

**LOW - W3's seven review Lows ride in unaddressed, as the report's OQ5 says they would.** Verified still in HEAD:
the FairLock entry comment lists five fields while entries carry six (serve/server.py:449 vs :553-555);
`set_conv_priority` sets `st.fifo_prio` outside `fifo._cv` after `regrade_queued` returns (serve/server.py:5569-5571 -
transient skew only, the entry itself moves under the lock at :617-621); the cap line is logged before the row lookup,
so a capped ask for a 404 id spends the key's one line (serve/server.py:5543-5545 before :5546-5549); the chat's
persisted `chat.conv` (serve/web/chats.js:494-495) against `_conv_ids` counting from 1 per process
(serve/server.py:3670) - after a restart the header control can bind the wrong row until the chat's next answer;
one module-level menu-open boolean for every chat-header control (serve/web/chat-view.js:48); the ceiling caps upward
only (serve/server.py:5542, `p > ceiling`), so a capped-low key can still push a person's row down. None blocks the
merge; all are W3's to fix forward.

**LOW - dangling references to the dropped task files** (report OQ3, confirmed): docs/MODELS.md, docs/AMD_SAGUARO.md
and saguaro.py quote `FIX-REPORT-u84b.md` / `REPORT-l0-ling-build.md`, tools/maya_quants.py quotes
`REPORT-u85-merge.md`, CMakeLists.txt:1211 quotes `REPORT-l0-ling-build.md`. Dangling by the plan's drop policy; no
test reads them; a product pass may reword.

**LOW - comment naming inconsistency in CMakeLists.txt**: :284 reads "saguaro-hy4's restore points" (the branch-side
edit, auto-merged - dev never touched that line, so it was not one of merge 1's conflict hunks) while :288 keeps dev's
"maya-hy4's tensor-parallel Summer". Both spellings already coexisted on dev; rename_upstream --check is rc=0 with
them as they are. Comments only, no behaviour.

**LOW - `SAGUARO_QFN_EVEN_CHUNKS=` (empty string) reads as ON** (engines/qfn/src/program/generate.cpp:8818,
`e[0] != '0'` on `""` gives `'\0' != '0'`): other env readers in this tree treat empty as unset/default (e.g.
`_env_seconds`, serve/server.py:398-411, and the old `e[0] == '1'` form this replaced). Cosmetic; "0" turns it off as
documented.

**INFO - the report's four serve-discovery errors do not reproduce here.** One-process `discover -s serve -p
"test_*.py" -t .` at bf562a58b: **1388 tests, OK (skipped=16), rc=0** (scratch/serve-discover.log, 540 s) -
test_load_crash, test_starting and test_stop all passed. The suite is fully green on this PC at the tip; the report's
open question 1 is softer than it reads, in the merge's favour.

**INFO - the one Co-Authored-By in range is upstream's own**: ed83c7f91 (hugou74130, "ds4: ERNIE-5.5-Flash-Preview
... (#1232)") carries it in its message; it is an upstream-authored commit riding in with the preserved history the
plan asked for. All 22 first-parent commits this integration created (11 merges, 9 fixes, 2 report) carry no
Co-Authored-By / Claude-Session / Assisted-by lines.

## 2. The brief's checklist, verified

- **Conflict markers**: none anywhere in the HEAD tree (`git grep -E '^(<<<<<<<|>>>>>>>)'` empty). The disclosed
  merge-1 accident checks out exactly as reported: markers present in the dae297569 and 893ec7987 trees, removed in
  c0ed68e8b, clean in every tree after; the build below ran only against the repaired file.
- **Task files dropped in the merge commits**: no branch REPORT-*/REVIEW-*/PLAN-*/FIX-REPORT*/new-scratch/new-ref
  file exists in any merge tree or at HEAD; the only scratch/ file in the trees is scratch/card-test-lost-read.sh,
  already tracked in the dev base 3cc532d49.
- **Generated file**: serve/qfn_engine.py is not in the diff at all (neither is engines/qfn/serve/server.py);
  re-running tools/saguaro/extract_qfn_engine.py reproduces it byte-identical (153 definitions; cmp clean,
  scratch/qfn_engine.py.orig).
- **Feature OFF = unchanged**: SAGUARO_LING_ELASTIC_KV=0 keeps the plain `dev_alloc` K/V path (src/ling/ling_model.cu:836-839)
  and the elastic gate prints nothing when both switches are off (:1206-1215); SAGUARO_GLMD_MLA_DEC_RDNA unset = off
  before any device work (src/kernels/cuda/glmd_dec.cu:577-605); SAGUARO_DS4_MXFP4_WMMA_FP8 unset returns 0 before
  even querying the device (src/ds4/ds4_gguf.cu:1360-1363) - upstream's default-on flipped off here, as the merge
  message says; SAGUARO_QFN_EVEN_CHUNKS=0 routes `equal_chunk` back to the untouched `request_chunk`
  (engines/qfn/src/program/generate.cpp:8817-8825) and the new `even_chunk` (engines/qfn/include/strata/program/
  prefill_plan.hpp:139-147) is arithmetically the old SAGUARO_PREFILL_EQUAL rule plus the cap; MAYA_LING_SWIGLU is a
  target-only define (CMakeLists.txt:1244), so every other engine compiles the sources it had.
- **Locks / threads / stdout**: no nested acquire of a non-reentrant lock on the W3 path - `set_conv_priority` takes
  `status_lock` (:5546-5563), releases it, then `regrade_queued` takes `fifo._cv` once (:617-625); the 400-before-404
  rule holds (`priority_level` at :5541 before the row lookup at :5547); the ceiling is `min(asked, ceiling)` with
  `"capped": true` (:5542-5545, :5573-5574) and one line per key (:3865-3874). Every log line is a single
  print/fprintf with flush; the engine's ERR+DONE cancel pair is one printf + fflush (src/ling/ling_main.cu:1144-1152).
  `_conv_id` (serve/server.py:6982) never reaches the engine's bytes (the wire string is built from the
  `sampling_keys` whitelist, :2165+), and `strata_conv` is added only for `_api == "web"` (:7749-7755), so API
  clients' streams are byte-identical.
- **Merge unions read correctly**: glmd_dec.cu's first-fit loop keeps dev's no-break form, which is what registers the
  55 KB attribute on the hpw-1 kernel variants even when hpw-2 wins - so `eff_hpw`'s demotion (pr1369's asymmetric
  --tp) launches legally on an hpw-2 device (src/kernels/cuda/glmd_dec.cu:527-558, :610-612); the combine kernel gets
  the same tile the decode kernel launched with (:685). ling_main.cu's reuse-restore keeps dev's
  `snaps[best_snap].tokens.size()` inside the branch's try/catch (src/ling/ling_main.cu:1134-1158). server.py's
  token_only_end keeps dev's `((deepseek or kinds) and think_end_id is not None)` grouping with the ERNIE exception
  folded into the comment (serve/server.py:6879-6897) - the branch's ungrouped line would indeed have let the
  deepseek arm bypass the token-exists test.
- **Tests really exercise the change**: ling_unit_test runs both suites' new items (test_default_restore_dir,
  test_prefix_snap_rule_and_ram_bytes PASS in my run); prefill_plan_test pins even_chunk's geometry incl. the 60,006
  probe case; test_ds4_w4a8_switch pins the default-off flip; test_priority's queue-move and ceiling tests ran inside
  the serve suite; the fix commits' re-pinned tests (test_loop_guard `_conv_id`, test_security `capped:true`,
  test_new_engines_ui NO_LIVE_TURBO ling row, test_setup_amd's Ling exception, test_setup_qfn's row count) all ran in
  the two discovers below.
- **No paths outside the repo, no secrets**: added lines carry only ~/... doc examples, /usr/local/cuda and
  /opt/rocm toolchain paths, and the install's .venv path in two card-test docstrings; no credential-shaped strings
  anywhere in the diff.

## 3. Runs (CPU only, one module at a time; logs under scratch/)

- tools/saguaro/rename_upstream.py --check: **rc=0** (the kept hits are the EXC_TEXT'd test_ds4_w4a8_switch.py quotes
  and the tool's own collision watch line).
- tools/check_hip_compat.py **rc=0**; tools/check_pre75.py **rc=0** (86 Pascal-tier CUDA sources clean).
- tests.yml's script steps as scripts: tools/test_settings_doc.py, tools/test_models_doc.py, tools/test_api_doc.py -
  all OK.
- tests.yml's five C++ lines verbatim: glm_memory_test passed; ds4_cpu_prepare_rows_test OK; ds4_cpu_prepare_stub_test
  OK; **ling_unit_test ALL PASSED** (17 PASS lines, both suites); hy4_tp_summer_test PASS. Beyond tests.yml:
  ling_yarn_test 24000 checks 0 failures; ling_mv_heads_test ALL PASSED; prefill_plan_test prints ok.
- `python -m unittest discover -s tools -p "test_*.py"`: **1644 tests, OK (skipped=73)** - exactly the report's figures.
- serve suite `discover -s serve -p "test_*.py" -t .`: **1388 tests, OK (skipped=16)** - the report's four
  process-control errors did not reproduce (see INFO above).
- Build: incremental `ninja -C scratch/build-m126` at bf562a58b: **156/156 steps, 0 FAILED** (the cascade is the
  build-id header regenerating because HEAD moved after the coder's 212/212 build; the engines were already linked
  there and were relinked clean). No GPU binary was executed at any point.

## 4. GPU work left to the manager (nothing here ran on a card)

The report's §5 list stands as written: Ling on AMD (hip_syntax_check src/ling gate + picker row, the
SAGUARO_GLMD_MLA_DEC_RDNA=1/=0 decode pair), ERNIE on AMD (pure-AMD DS4, DS4_ERNIE_RX side card, 1M elastic
DS4_ELASTIC_CONV/TAKE), DS4 W4A8 (SAGUARO_DS4_MXFP4_WMMA_FP8=1/2 on gfx1201, the ds4_w4a8_kl.sh KL run, ds4_gguf_test
digests), QFN even chunks (a real prefill plan line + one read/answer row), the UI priority control by eye (menu,
toast, phone width, batch-slot rows, tools/test_golden.py), and the branches' owed rows (PAUSE/keepread end-to-end,
the FATAL trace, L0's three card tests, elastic reads past 262144, the CUDA-12.x sm_61 P40 TILE 16 pair, --tp rows).
