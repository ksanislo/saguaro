# REVIEW-RESULT - int-136d (the four late passed branches merged onto the int-136c base)

**VERDICT: MERGE-WITH-NITS**

The merge integration is clean and correct. All four branches landed with their code intact, the two
CHANGELOG conflicts kept both sides, the rc1 lineage label was correctly NOT taken, `saguaro/q1-solo-mode-flag`
was left out per the plan, no branch REPORT/REVIEW/FIX-REPORT/PLAN file rode along, int-136c's tracked
FIX-REPORT.md was dropped first, and `serve/qfn_engine.py` is untouched. I found **no correctness bug** in any
of the four branches' code or in the merge resolution. The nits are one process deviation (the report is
committed although the plan said not to - operator-directed and disclosed, and it leaves
`tools.test_repo_tidy` red on that file alone) plus the design/coverage points the branches' own reviews left
open, which the manager should track before the rc. Nothing blocks the merge.

Range reviewed: `git diff cf8d51987f190034ede4c62fe3f22f32d0e526b2..HEAD` (19 files, +1664/-248) against
PLAN-int-136d.md and REPORT-int-136d.md. Commits: 02a45c8d44 (FIX-REPORT drop), c180e4cde7 / 096e581545 /
fbb8ec6782 / 8976aff145 (the four merges), b46c62ec34 (env_switches regeneration), d5c1d90b37 (the report).

## Findings by severity

### LOW / design points (carried from the branches' reviews, disclosed in REPORT-int-136d.md section 4; none blocking)

- **LOW-2 (qfn-ram-tier-overcommit) - the stock-shape fallback's budget is not subject to the P124x cap.**
  `engines/qfn/src/program/generate.cpp:7560` assigns `o.resident_budget = room` (room = `tier_room`,
  generate.cpp:7553) after the P124x resident-tier cap (generate.cpp:7475ff) has run. The fallback follows the
  plan's rule (MemAvailable less the committed K/V and the 4 GiB headroom), and on a box where it fires the
  budget sits below the cap anyway (Paul's: room 15.97 < cap 21.52 GiB); but on a host with most RAM free where
  the arena still does not fit, the fallback budget could exceed the cap's margin. A design decision for the
  manager, not a defect - the fallback's whole purpose is to keep the tier within MemAvailable (the OOM fix).
  The manager's nod is listed in the report.

- **LOW-1 (qfn-ram-tier-overcommit) - coverage: `pin_cache_complement`'s new `kv_bytes` path has no CPU test
  runnable in this worktree.** The what-fits clamp (`engines/qfn/src/core/expert_source.cpp:4078`) and the
  no-budget #403 whole-complement check (expert_source.cpp:4177) now count the committed K/V; the sizing rule is
  pinned by `ple_auto_test` (CPU, run green) and the clamp/tier_room pins by
  `engines/qfn/tests/core/file_expert_source_test.cpp:647-688` (which needs the CUDA toolkit, so it is on the
  manager's list; its pins were verified verbatim through a scratch TU in the branch review). The `kv>0` path of
  `pin_cache_complement` itself is exercised only by that CUDA test and the engine build. A coverage note,
  disclosed; not a defect.

### INFO (disclosures; nothing to change)

- **glm-hip-elastic-700**: the bounded-span fill loop (`src/core/glm_multi.cu:327-349`) is device code with no
  direct CPU test - `glm_memory_test` pins the grant arithmetic (`check_vmm_grant_plan`) and the switch
  (`check_elastic_words`), and the fill itself is verified only on-card (the manager's list). A large grow now
  does ~47 memset+sync (32-granule spans) instead of 1+1 - the intended bounded-fill trade; a single-granule
  grow (the expert pool's, `seq_grow`'s) is unchanged in shape. The `gran==0` case (`glm_vmm_grant_plan` returns
  empty, `src/core/glm_memory.hpp:463`, so the fill would zero nothing where the old single memset would not) is
  unreachable - both `vmm_granule` callers bail first.

- **rc1-soak-mac**: the report's "group-steps" label (`tools/soak_report.py:366`) now also covers the serial
  single-GPU path's windows; the rename is pinned by `tools/test_soak_report.py:170`'s assertion, so it is a
  two-file change the branch reviewer reserved for the manager, not a safe one-liner. (The coder correctly did
  not apply it.)

- **session-hash-cost**: the branch carries no REVIEW-RESULT (its tip is the REPORT commit), so this is its
  first review here; the correctness note below finds the change sound.

### Process note (the one item specific to this task)

- **REPORT-int-136d.md is committed although PLAN-int-136d.md:8 says "not committed".** The coder followed the
  operator's run instruction (which overrode the plan) and force-added it past the shared `info/exclude`,
  disclosing the consequence: `tools.test_repo_tidy` is red on that file alone until the next merge drops it
  (REPORT-int-136d.md:6-9, 133-135). This is the same situation int-136c left this merge to drop. Not a code
  defect and operator-directed, but it is a plan deviation with a real (if transient) tree-state consequence, so
  I record it. The manager may want the next merge to drop it (as planned) to return `test_repo_tidy` to green.

## Merge integrity - verified clean (the task's core)

- **Parents and tips**: each merge's second parent is the claimed branch tip - c180e4cde7<-158862324e
  (session-hash-cost), 096e581545<-c0713ab4ba (qfn-ram-tier), fbb8ec6782<-703f36b18f (glm-hip),
  8976aff145<-4a317bd958 (rc1-soak). None was already merged (`git merge-base --is-ancestor`);
  `saguaro/q1-solo-mode-flag` is NOT an ancestor of HEAD (skipped per the plan).
- **Overlapping files kept both sides**: I recomputed the three-way merge for every file both sides touched and
  it matches what is in HEAD exactly (no conflict markers, rc 0): `engines/qfn/CMakeLists.txt` (session merge),
  `engines/qfn/src/program/generate.cpp` and `saguaro.py` (ram-tier merge), `src/core/glm_multi.cu` (glm merge).
  The only manual resolutions were the two CHANGELOG conflicts, and both kept both sides.
- **Branch-only files carried verbatim**: `git diff <branch-tip> HEAD` is empty for every code file the branches
  alone changed (`session_log.hpp`, `session_log.cpp`, `session_dir.cpp`, `session_log_hash_test.cpp`;
  `expert_source.hpp`, `expert_source.cpp`, `ple_auto_test.cpp`, `file_expert_source_test.cpp`,
  `test_setup_qwen4.py`; `soak_report.py`, `test_soak_report.py`).
- **CHANGELOG**: insert-only (no existing line dropped or reordered); all five branch lines present (three
  ram-tier, one GLM, one session-hash); the rc1 heading was not taken (still "### Saguaro 1.3.6 (unreleased)").
- **rc1 lineage label not taken**: VERSION is `1.3.6-dev` (not `1.3.6-rc1`) and VERSION is absent from the net
  diff - the ram-tier branch's auto-merged 1.3.6-rc1 was restored to ours before the commit, as the report says.
- **House rule on reports**: no branch REPORT-*.md / REVIEW-RESULT.md / FIX-REPORT / PLAN file is tracked at HEAD
  (only this task's REPORT-int-136d.md and the pre-existing INT-136-LIST.md); int-136c's tracked FIX-REPORT.md is
  dropped (02a45c8d44), as the plan's first step requires.

## Generated files

- **`serve/qfn_engine.py` is untouched** by the whole range (`git diff cf8d51987f..HEAD -- serve/qfn_engine.py`
  empty). The `extract_qfn_engine.py` / `engines/qfn/serve/server.py` generator pair does not exist in this tree,
  so qfn_engine.py stays hand-maintained here and the generated-file rule is vacuously satisfied.
- **`serve/env_switches.py`** (generated by `tools/gen_env_switch_table.py`) changed by exactly one line - the
  `SAGUARO_GLM_ELASTIC_ZERO` the glm merge added (`serve/env_switches.py:625`) - and
  `tools/gen_env_switch_table.py --check` returns rc 0 here, so the table is what the scan gives. This was the
  one merge-caused red test (`serve.test_legacy_env_warn`), fixed in b46c62ec34.

## Correctness (per branch; each carries its own review, the merge kept it, logic spot-checked)

- **session-hash-cost** (`engines/qfn/src/core/session_log.cpp:611-648`): the compare-then-decide is exact by
  construction. `chunk_hash` (session_log.cpp:339-346) is a pure function of (key, index, the chunk's bytes, the
  chunk length) - seeded by `key*golden+index` - and the comparison path (session_log.cpp:617-638) requires the
  same key (`old_by_key`), the same chunk length (session_log.cpp:619) and byte-identical content (memcmp over
  the full span, session_log.cpp:627-632), so the file's stored hash it adopts equals the hash a fresh
  `chunk_hash` would give. A failed `pread_all`, a length mismatch, or any byte difference falls through to
  hashing as before (the economy is never a necessity). The `thread_local` compare buffer (session_log.cpp:620)
  is per-worker-thread and grown-only; the hashed/compared counters are atomics summed after `parallel()` joins;
  each task writes a distinct (array, chunk) slot, so no data race. `Ref::visit` (session_log.cpp:126-131) hands
  one full segment for a flat ref and segment-sized steps for paged K/V, and the `at`-offset comparison handles
  both; task chunks always satisfy `i*chunk >= from`, so visit cannot bail early. The fixture
  (`session_log_hash_test.cpp`) pins the accounting (`compared_bytes`, `hashed_bytes==0` for an unchanged turn)
  and reads state+K/V back byte-identical after every save, and is registered in
  `engines/qfn/CMakeLists.txt:217-221` so ctest runs it. `hashed_bytes`' meaning narrows to "bytes actually
  hashed" (`session_log.hpp:48-55`); the only dependent, `turn_save_test.cpp:209`'s `hashed_bytes <
  reused_bytes`, still holds (hashed can only shrink).
- **qfn-ram-tier-overcommit**: the fallback is gated on `!METAL && !mmap_experts && !resident_cpu_experts &&
  resident_budget==0 && shared_expert_arena.empty() && want>room` (generate.cpp:7540-7554), so the feature-OFF
  and arena-fits paths are untouched. The signature sweep is complete: `clamp_resident_budget`
  (`expert_source.hpp:126`) and `expert_tier_want` (expert_source.hpp:151) gained a non-default `kv` (any missed
  caller would not compile; the builds passed) and every caller passes it; `pin_cache_complement`'s `kv_bytes`
  defaults to 0, so the test callers that omit it keep the old behaviour. With `kv=0`, `tier_room`
  (expert_source.hpp:111-114) reduces exactly to the old headroom-only room, and `expert_tier_want`'s stock
  (expert_source.hpp:157) and named-budget (expert_source.hpp:154) arms ignore `kv`, so those paths are
  byte-identical.
- **glm-hip-elastic-700**: the whole edit is inside `#if MAYA_USE_HIP && SAGUARO_GLM_HIP_VMM`
  (`src/core/glm_multi.cu:156-372`); the CUDA `vmm_back` (glm_multi.cu:119-142) is unchanged and zeroes nothing,
  and the CUDA build does not compile the changed block at all - byte-identical. The chunked fill's coverage is
  unchanged: `glm_vmm_grant_plan` (`glm_memory.hpp:460-468`) covers `[off, off+bytes)` exactly and in order, so
  the per-span memsets (glm_multi.cu:328-347) union to the old single memset's range. `SAGUARO_GLM_ELASTIC_ZERO`
  defaults ON when unset (`glm_env_default_on`, `glm_memory.hpp:417-419`; the switch read once via a magic
  static, glm_multi.cu:208-211).
- **rc1-soak-mac**: a read-only log-analysis tool; the serial-batch regexes are else-ifs off the pipelined pair,
  so the pipelined path is unchanged.

## Feature-OFF / byte-identity, locks / threads / stdout

- **Feature-OFF byte-identity**: covered per branch above (session has no switch but its written output is
  identical and its fallback byte-identical; ram-tier `kv=0` and named-budget byte-identical; glm CUDA not
  compiled; soak pipelined unchanged).
- **Locks/threads**: the session comparison runs inside `parallel()` (session_log.cpp:614) on worker threads
  that only compute (no logging, no lock acquisition); the pread/compare takes no mutex, so there is no nested
  acquire of the non-reentrant `turn_write` lock. The glm fill adds no locks/threads. The ram-tier fallback runs
  at start-up, single-threaded, and prints one line to stderr.
- **stdout interleaving**: the turn-save line is built once (snprintf into a 400-byte buffer,
  `engines/qfn/src/core/session_dir.cpp:696-703`, up from 360 for the added "compared with its file" field) and
  handed to the log callback as a single string in one `say()` call (session_dir.cpp:179-181, 704); the worker
  threads print nothing, so no new interleaving. The buffer is snprintf-bounded (no overflow) and 400 covers the
  added field for realistic figures.

## Tests - they exercise the change (and the ones I re-ran)

- `session_log_hash_test` (new, CPU, registered) - pins the comparison accounting and byte-identical readback.
- `ple_auto_test` (CPU) - pins the K/V-aware auto-tier sizing (Paul box 14.75 GiB; a new check pins
  `expert_tier_want(...,1*G,...)==14.75` and that a named budget ignores kv).
- `tools.test_setup_qwen4` (CPU) - **I re-ran it: 110 OK (rc 0)**, including
  `test_the_ram_answer_is_written_on_pauls_box` (`qwen4_expert_gib`) and
  `test_the_rerun_keeps_the_install_gpu_set` (`keep_config_gpus`, single/multi/empty card cases).
- `tools.test_soak_report` (CPU) - **I re-ran it: 27 OK (rc 0)**, including the 5 SerialBatchTest cases.
- `file_expert_source_test` (CUDA toolkit required - manager's list) - pins tier_room/clamp K/V including the
  overflow-guard case.
- `glm_memory_test` (CPU) - pins the grant arithmetic and the switch.
- The coverage gaps are disclosed and on the manager's GPU list (`pin_cache_complement` kv>0; the glm fill loop
  body).

## No outside paths, no secrets

The net diff's added lines carry no absolute/outside path (`/data`, `/tmp`, `/opt`, `/home`, `~`) and no
credential-shaped string; the soak tool takes its log path as a runtime argument only.

## GPU tests left to the manager (none run here - no GPU, no engine run, no nvidia-smi)

Per REPORT-int-136d.md section 5, confirmed:

- **session-hash-cost**: the on-card turn-save run decomposing the 561 MiB hashed / 282 MiB written figure and
  the cold-cache check; the standard conversation tests.
- **qfn-ram-tier-overcommit**: the `file_expert_source_test` ctest (CUDA toolkit); the Paul-like box gate re-run
  (`./saguaro.sh --setup --yes --no-start --ram-budget-gib 12` on 31 GB + P40, then start and confirm the shrunk
  tier, `"gpu": [1]`, no OOM); the LOW-2 P124x-cap nod.
- **glm-hip-elastic-700**: the gfx1201 HIP build and the on-card arms (arm 0 defaults, arm 1
  `SAGUARO_GLM_ELASTIC_ZERO=0` bisect) and the 10-clean-starts proof; the CUDA side owes nothing beyond a normal
  gate run (`vmm_back` byte-identical).
- **rc1-soak-mac**: the live soak run over mac's production log and its section-5 reading.
- The sm_75 engine binary (`scratch/build-int136d-sm75/qfn/saguaro-qfn`) was compiled and never run - a first
  start on a card is the manager's.

## What I ran (CPU-only, one at a time, inside the worktree)

- `tools/gen_env_switch_table.py --check` - rc 0.
- `tools.test_soak_report` - 27 OK (rc 0), TMPDIR under scratch/.
- `tools.test_setup_qwen4` - 110 OK (rc 0), TMPDIR under scratch/.
- `tools/check_hip_compat.py` - rc 0 (the disclosed pre-existing SyntaxWarning; rc unaffected).
- Read-only git analysis (three-way merge recompute, signature sweep, diff inspection). No GPU, no engine, no
  nvidia-smi; nothing outside the worktree read, listed or written; REVIEW-RESULT.md is the only file written.