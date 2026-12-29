# REVIEW-RESULT-int-review7-144 - the 12-29 hand-made changes on 1.4.4, re-reviewed before the release candidate

Verdict: FIX-FIRST

Range reviewed: `git diff fb32929e75 4eeece2f87` (the plan's range; CHANGELOG.md skipped per the plan) plus the
report commit 220fcc7c81 (REPORT-int-review7-144.md, the only file in `4eeece2f87..HEAD`). Every finding below was
re-derived by reading the code in this worktree, not taken from the coder's report; line numbers are this
worktree's HEAD. The coder's report (REPORT-int-review7-144.md) is accurate: F1, F2, N1-N4 and the soundness
checks all reproduce as written.

## Findings, by severity

### F1 (HIGH - the coder rated it MEDIUM; upgraded, see why) - the read_room refusal is dead code on CUDA, and the plan's "a request that must still be refused" fails there

src/ik2/ik2_main.cu:2882: `if ((!ok || fr2 < floor_b) && fr2 < (work_need > work_have ? work_need - work_have : 0))`.

The second conjunct is `fr2 < 0` whenever `work_need <= work_have`, and a size_t is never `< 0`, so the refusal
branch cannot fire. That state is the normal one on CUDA: read_work_need returns 0 there
(src/ik2/ik2_main.cu:2861) and kv_lazy_work_have returns 0 (src/ik2/ik2_main.cu:3628), so the whole refusal -
the protection ik2-first-read-oom-144 added for requests inside the committed start step (which never grow; the
comment at :17238-17243 says so) - is dead on every CUDA build: 4 x T4, 2 x T4 and the P40, the primary targets.
Same on every non-rdna HIP model (read_work_need's rdna test false, :2853-2859) and on rdna once the rows are
grown to the read's chunk (work_need == work_have).

Concrete failing case (CUDA, re-derived): a 16 GB card, elastic VMM start, a request inside the committed start
step, the card's free under the first-use buffers after kv_relief (10 MiB - a co-tenant; floor_b = 192 MiB with
work_need = work_have = 0, kv_grow_floor at src/ik2/ik2_plan.hpp:86-88). Before: read_room refused - the ERR
line at src/ik2/ik2_main.cu:17248-17255, the request fails, the engine and every other chat stand. Now: the read
runs, the first cuBLAS/attention cudaMalloc fails, cu_fail (src/ik2/ik2_main.cu:8979-8990) with g_wd_busy set
(the read_room call at :17246 is after `busy = true` at :17236) prints its own ERR and `_Exit(4)` - the whole
engine process dies, every live chat cut with it. Same shape on RDNA's first read: free 260 MiB against rows
248 MiB (the crash row's chunk, tests/ik2_plan_test.cpp:291) passes the new test, then the ~85 MiB attention
first-use buffers (src/ik2/ik2_plan.hpp:84-85) fail - `_Exit(4)` where the old floor (440 MiB) refused cleanly.

Why FIX-FIRST and not a nit: the plan names this exact check - "a request that must still be refused" - and on
CUDA the answer is "nothing is refused any more"; the failure mode is engine-wide, not per-request; and the
comment at src/ik2/ik2_main.cu:2843-2844 still promises "What cannot be covered fails the request with a message,
never a crash". The coder rated MEDIUM on the narrowness of the window (free must be under the rows' shortfall
plus the real first use); I upgrade it because the plan's binding check fails outright on the primary platform
and the regression removes a live protection rather than adding one. The fix is small and in the coder's hands:
refuse on `fr2 < floor_b` as before, or on `fr2 < shortfall + the real first-use figure`; if the manager keeps the
relaxation deliberately, the :2843-2844 comment must stop promising never-crash and the plan's check needs an
explicit manager waiver - that part is a decision, but the code as it stands fails the plan's check and the
comment, so the review cannot pass it.

### F2 (LOW-MED, confirmed as the coder rated it) - the pages condition drops the drive cache's bytes the model subtracts

src/ling/ling_model.cu:2619-2622: `pages = env-on && rest > store && have > store && rest - store <= have - store`.
The last two conjuncts cancel `store` and reduce to `rest <= have`. The model the plan names
(models/qfn/qfn_shared_experts.cpp:119-126, quoted `rest <= left` with `left = available - take`,
`take = budget + cache_bytes`) also subtracts the cache's bytes - the window of free RAM where the page cache
cannot hold the drive remainder. Ling's cache is 16 slots of the largest expert's page-rounded bytes
(src/ling/ling_expert_tier.hpp:71-77); concrete case (re-derived): 8 GiB free, store 6 GiB, cache ~24 MiB ->
Ling pages ON (2 <= 2), QFN OFF (left = 1.976 < 2). With pages ON the tier then holds store + cache + a 2 GiB
remainder over the free RAM by the cache's width; the cache cannot hold the remainder, its pages get reclaimed and
the affected experts re-read from the drive on every pick - thrashing. Not a crash (the pages are reclaimable by
design) but the model's promise does not hold in that window. Fix: subtract the cache's bytes as QFN's take does.
This is the one defect in an otherwise sound port; it does not block change 2 on its own.

### Nits (confirmed, all log/perf only, no verdict impact)

- N1 (stats): the prefill bulk path counts every cold expert as an SSD fetch
  (src/ling/ling_model.cu:5310 `ssd_fetch_picks_.fetch_add(ids.size())`), but "cold" there means "not pinned"
  (:5283-5286) - a RAM-store copy that is not pinned is served from RAM (runtime/experts/src/source.cpp:180-183
  copies it and counts ram_hits_) and is counted as SSD here. The old path counted exactly
  (batch.blobs[].from, the kept branch at :3810-3816). Log figures only.
- N2: a token whose OWN cold experts exceed the slots forms a part that still exceeds them (the flush needs
  `!cur.empty()`, src/ling/ling_expert_tier.hpp:116), so begin() refuses it (runtime/experts/src/source.cpp:126-131)
  and run_cpu_entries throws - "never refused" does not hold in that corner. Unreachable in production (8 experts
  a token against the fixed 16 slots) and the same as before the change; no test covers it.
- N3: QFN raises the readers for page-cache reads (qfn_shared_experts.cpp:127 `fo.threads = 8`); Ling keeps
  `max(2, lane_threads)` (src/ling/ling_expert_tier.hpp:185). Perf only.
- N4: QFN's available is min(available, commit) (qfn_shared_experts.cpp:101-102); Ling's `have` is MemAvailable
  under cgroup limits only (hy4::ram_available). A commit-limited machine could overestimate. Narrow.
- docs/SETTINGS.md:342 says "the model host, Qwen" for SAGUARO_HOST_EXPERT_PAGES; Ling now reads the same switch
  (allowlisted at config/env_reads_allow.txt:2221) - the line could name both.

### Observations (no action demanded)

- Change 3's new stderr line (runtime/sched/src/host_loop.cpp:808-811) is not exercised by any test:
  app/model_host/tests/host_loop_test.cpp never reaches the fork-failure path (no fork/from_ckpt coverage in it).
  The change is a log line on a path whose behaviour is otherwise unchanged, so this is noted, not required.
- Change 1's new refusal condition and the load's room floor have no CPU test: tests/ik2_plan_test.cpp covers the
  floor arithmetic they ride on (kv_grow_floor/rdna_moe_bytes, :263-297) but not the conditions themselves, which
  live in engine code. The plan's checks for change 1 are reading checks plus card runs - the card runs are listed
  for the manager below.
- Change 2's pages decision itself (the load-time condition) is likewise untested CPU-side; the parts machinery
  it gates is tested (below).
- The report commit 220fcc7c81 tracks REPORT-int-review7-144.md although ref/RULES.md:14 and
  tools/test_repo_tidy.py bar a tracked task file - the coder flagged this (report's open question 5) and the
  standing pattern (7723ddd751) is to drop it at the merge. Same for this file.
- `note && gave` (src/ik2/ik2_main.cu:2891): the "0 experts moved" NOTE no longer prints - an improvement, kept.
- The load's bump trigger is `all_b > fr - room`, not `all_b > budget` (:14775 vs :14797-14798) - a cache short
  by less than lookup_room gets no bump; a window lookup_room wide, as the coder noted.
- The bump reads `fr` before the hosted keep subtraction (:14795's block follows the bump at :14768-14777), so
  its trigger sees a rosier figure than the budget does. Hosted corner only.

## Per-change verdicts

| # | change | verdict |
|---|--------|---------|
| 1 | src/ik2/ik2_main.cu (964b29db38): read_work_need / read_room / the load's room floor | FIX-FIRST - F1; the load's floor itself is sound (checked below) |
| 2 | src/ling/ling_model.cu + ling_expert_tier.hpp (a8d37f7f62, 2d8c413f00, 4a84bdb841, 8f293c67ea, 975b39e4d2): cold experts in parts, read_many, the page cache | MERGE-WITH-NITS - F2 + N1-N4; fix F2 before the release candidate |
| 3 | runtime/sched/src/host_loop.cpp (8abf7f5c2c): the fork's log line, err cleared | OK - no findings |

## What I re-checked myself (beyond the coder's report)

Change 1, the parts the coder passed - all reproduce:

- The load's floor (src/ik2/ik2_main.cu:14768-14777): fires only on g_fast_want with rows_b > 0 (HIP rdna;
  rows_b = 0 on CUDA via :2861, so every CUDA load - T4 pair, P40 - is untouched at load) and `fr > room` (no
  underflow of `fr - room` at :14775); W.Tm is set at :14345 before the call and read_work_need clamps the chunk
  to >= 1 (:2857); the raised room (kv_grow_floor(0, rows_b, 0) + 192 MiB) shrinks the budget (:14797-14798) to
  keep the read's floor free. All experts fit -> all_b <= budget <= fr - room - lookup_room < fr - room -> no
  bump, nothing changes. A streaming/empty start degrades to a clean refusal on rdna (shortfall > 0 still
  refuses) - the degenerate corner is a refusal, not a crash.
- --kv-window (g_kv_window_req) touches only the kv_b planning figures - no shared input with the bump.
  --ram-cap-gib (SAGUARO_IK2_RAM_GB / ram_cap) acts only on the offload path (g_off_dynamic), mutually exclusive
  with g_fast_want - no interaction. --tp's per-member all_b would use the member's share consistently were it HIP.
- The refusal's second conjunct and the dead branch: re-derived above (F1). cu_fail's `_Exit(4)` and the
  busy-set ordering at the call site: re-read at :17236-17246 and :8979-8990.

Change 2, the parts the coder passed - all reproduce:

- rest/store arithmetic: h_slot is filled before the pages block (the VRAM fill loop at :2505-2515 precedes
  :2613-2622), so `rest` counts exactly the experts outside VRAM; the dense-lead layers are skipped and
  blob_bytes offset by n_dense_lead (:2616-2618), the same lead expert_layout was built with; store =
  min(rest, ram_budget_bytes) with the budget from avail_ram - spare under the cap (:2301-2307). F2 is the only
  defect in it.
- A memory cgroup below free RAM: hy4::ram_available is cgroup-aware - the 1.3.5 sizing class is covered (N4 is
  the residual). lane_ null: the bulk path takes `direct() || !lane_` (:5299) and copy_many needs no lane.
- SAGUARO_HOST_EXPERT_PAGES=0 -> pages false -> keep_pages false -> the O_DIRECT fds open
  (runtime/experts/src/file_tier.cpp:108) and every read FADVs DONTNEED (:86) - the pre-change behaviour, bit for
  bit. The env expression is QFN's verbatim (compare ling_model.cu:2620 with qfn_shared_experts.cpp:125-126).
- Exceptions inside parallel_for: the new lambda is bool-based (read_many returns false + err; the ok flag throws
  OUTSIDE parallel_for, ling_model.cu:5303-5312), so every expected failure is safe; ReaderFence::hold_async is
  mutex-guarded per call (reader_fence.hpp:172-178), no nested acquire of a non-reentrant lock on the new paths.
- The split's bit-identity: split_cold_parts keeps every token's entries in ONE part in order
  (ling_expert_tier.hpp:80-127), cpu_experts zeroes and adds in entries' order, so a part's rows are
  bit-identical to the one call's; the test drives exactly this at the plan's cold counts (1/16/17/60/512) and
  compares bit for bit - passing (below). read_many -> copy_many claims no cache slot (source.cpp:172-186), so
  duplicate ids and the concurrent one-by-one page-cache reads are race-free.
- The refusal the change keeps: a single acquire of more cold experts than the cache holds is still refused by
  name (source.cpp:126-131; the test checks it).
- Two cards: the tier opens once per Model; rest sums h_slot over every card's layers; the prefill bulk read is
  card-independent.

Change 3 - re-read in full (runtime/sched/src/host_loop.cpp:758-835): the new line's format and arguments agree
(slot %d int, err %s, reuse and fed.size() cast to long long); `rec` is still the original record there (every
earlier exit either resets both rec and mt or returns), so "from token %lld of %lld" names the record the chat
goes on in; mt.from_ckpt stays true and the chat restores the checkpoint at :821 - the message matches the
behaviour. err is cleared at :812 on both fork branches; the ways out after it either set their own err on failure
(store.cpp's create/restore_checkpoint/unslide) or discard it with the frame. The new line goes to stderr like
every other host line - no stdout interleaving concern. No findings.

Cross-cutting: no generated file changed (serve/qfn_engine.py and serve/env_switches.py untouched in the range;
env_switches.py verified byte-identical after regeneration, below). No paths outside the repo and no secrets in
the diff (grepped). No card product name drives a decision anywhere in the diff (D-069: the one name in the range
is a test comment quoting a past incident, models/ling/tests/ling_expert_tier_test.cpp:115). The feature-OFF
behaviour is unchanged: SAGUARO_HOST_EXPERT_PAGES=0 restores the direct reads bit for bit (above), and the parts
path only engages where cold_count > slots, the kept branch being the old code verbatim (ling_model.cu:3779-3800).

## Plan conformance

Every numbered item the PLAN (PLAN-int-review7-144.md) requires, against the commits on the branch
(a8d37f7f62..4eeece2f87 for the changes, 220fcc7c81 for the report):

| PLAN item | status |
|-----------|--------|
| Range `git diff fb32929e75 4eeece2f87`, CHANGELOG.md skipped | done (220fcc7c81's report reviews exactly that range) |
| Rules: ref/RULES.md; reading and CPU tests only; no GPU, no code changes | done (the range changes no code beyond the three reviewed changes; every test below is CPU-only) |
| 1. read_work_need / read_room / the load's room floor | done (964b29db38 reviewed; F1 raised) |
| 1a. a start whose cache streams and is empty | done (report's change-1 section; re-checked: degrades to a clean refusal on rdna) |
| 1b. all experts fit (nothing may change) | done (re-checked: no bump, nothing changes; the lookup_room-wide trigger window noted) |
| 1c. two T4 (--tp) | done (re-checked: rows_b = 0 on CUDA, block skipped; --tp's per-member share consistent) |
| 1d. a P40 | done (same: rows_b = 0 on CUDA) |
| 1e. K/V windows (--kv-window) | done (re-checked: no shared input with the bump) |
| 1f. the --ram-cap-gib case | done (re-checked: offload path only, mutually exclusive with g_fast_want) |
| 1g. a request that must still be refused | done as a review item - and it FAILS on CUDA/HIP-non-rdna: that is F1, the FIX-FIRST ground |
| 2. cold experts in parts, read_many, pages (QFN's rule the model) | done (a8d37f7f62, 2d8c413f00, 4a84bdb841, 8f293c67ea, 975b39e4d2 reviewed; F2 + nits raised) |
| 2a. rest/store arithmetic | done (re-checked; F2 is the only defect) |
| 2b. layers with the leading dense ones | done (re-checked: dense lead skipped, blob_bytes offset matches expert_layout) |
| 2c. a memory cgroup below free RAM | done (ram_available is cgroup-aware; N4 the residual) |
| 2d. lane_ null | done (re-checked: `direct() \|\| !lane_`, copy_many needs no lane) |
| 2e. exceptions inside parallel_for | done (re-checked: bool-based, throws outside; fence hold mutex-guarded) |
| 2f. SAGUARO_HOST_EXPERT_PAGES=0 | done (re-checked: direct fds + DONTNEED, pre-change behaviour bit for bit; allowlisted) |
| 2g. the RAM ledger's figures | done (ledger notes store/cache mappings via OsHostMem - unchanged by pages) |
| 2h. two cards | done (tier opens once per Model; rest sums every card; bulk read card-independent) |
| 3. the log line when a fork finds no room; err cleared on every way out | done (8abf7f5c2c reviewed; OK, no findings) |
| Every finding needs a concrete failing case (input -> wrong result) and file:line | done (F1, F2 both carry one, re-derived here) |
| Verdict per change | done (report's table; re-affirmed and extended above) |
| Write REPORT-int-review7-144.md | done (220fcc7c81) |

Nothing the plan requires is missing or deferred. The FIX-FIRST verdict comes from item 1g's check failing on
CUDA (F1), not from a skipped item: a required check whose answer is "the protection no longer exists" cannot be
passed over.

Rules checked: D-069 (no decision by a card's product name anywhere in the diff - the rdna test at
src/ik2/ik2_main.cu:2855 is a capability probe, the only product name is a test comment quoting a past incident).
plans/arch-next/SPEC-saguaro.md is not present in this worktree, so no further rule ids apply; ref/RULES.md's
12-28 env rule was checked for the one new read (allowlist line present at config/env_reads_allow.txt:2221,
sorted; check_env_ban, gen_env_switch_table, test_settings_doc, test_legacy_env_warn all run below).

## Builds and tests I ran (CPU only, one at a time; no card touched)

Tests (all passed):

1. models/ling/ling_expert_tier_test (cmake, scratch/build): rc 0 - "6123 checks, 0 failed", including the new
   read_many check, the split_cold_parts blocks and the bit-parity blocks at the plan's cold counts.
2. host_loop_test (cmake, scratch/build): rc 0 - "host_loop_test: OK" (23,638 lines of its own log).
3. ik2_plan_test (standalone: g++ -std=c++20 tests/ik2_plan_test.cpp - the cmake target sits behind
   MAYA_ENABLE_CUDA; the test itself is no-GPU): "ik2_plan_test: ok".
4. tools/check_env_ban.py (the setup's venv python): "env ban: 3207 reads, all in the allowlist (2353 pairs)".
5. tools/gen_env_switch_table.py: serve/env_switches.py byte-identical after the run (sha256 verified).
6. tools.test_settings_doc: 5 tests OK. 7. serve.test_legacy_env_warn: 18 tests OK. (6-7: RULES.md's 12-28
   checks for the new env read.)

HIP (compile only, -fsyntax-only, gfx1201; the configure in scratch/hip-syntax was set up once with
tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257
--arch gfx1201 and its 668-file sweep stopped, per the standing instruction - the integration runs that once).
The two changed files went through their recorded compile_commands.json commands (ik2_main.cu has two recorded
compiles - the plain and the SAGUARO_IK2_HOSTED variant - both run):

- src/ik2/ik2_main.cu (saguaro-ik2 variant): rc 0. Warnings 234 lines, none in the changed regions; the one in
  the region (:2880, the `mem_info(&fr2, &tot)` nodiscard) is the pre-existing untouched line.
- src/ik2/ik2_main.cu (SAGUARO_IK2_HOSTED variant): rc 0, same shape.
- src/ling/ling_model.cu (ling_engine variant): rc 0, 148 warning lines, none in the changed regions
  (ling_model.cu:2613-2628, :2664, :3764-3880, :5279-5315) or in ling_expert_tier.hpp's new code.
- host_loop.cpp has no HIP part (plain C++, compiled by the host_loop_test build above); no HIP check owed for it.

CUDA (nvcc 13.1, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, sm_75, scratch/cuda-syntax, -j 6,
nice -n 10) - the full targets the change touches, not just the two TUs:

- saguaro-ik2: built and linked, rc 0 (scratch/cuda-syntax/saguaro-ik2). 0 errors. The 7 warnings are all
  pre-existing lines (ik2_main.cu 188/285/2244/4385/4393/4464/7765), none in the changed regions.
- ling_engine (an OBJECT library - its "build" is its objects): all objects built, rc 0, "ninja: no work to do"
  on the re-run confirming completion. 0 errors, 0 warnings in the changed files.

TMPDIR was scratch/tmp for every run; nothing was written outside the worktree; no GPU binary was run.

## GPU tests left to the manager (none run here - no card was touched)

1. ik2 / RX 9070 XT (the OOM row, ref/9070xt-oom.log: a 24,417-token first prompt inside the committed start
   step, 0.18 GiB free after the load): the first request must ANSWER (no dalloc); where the tier gave way the
   NOTE kv line must print and name a nonzero expert count; where the cache ended short of every expert the load
   must show the raised room (the budget line's figure) and the first prompt must still fit.
2. ik2 / F1's decision is a code call, not a card run - but if the refusal is kept, a card run should show a
   refused request failing clean (ERR line, engine standing) on a starved card.
3. ling / the small-RAM row (ref/9070xt-ram8.txt:54-59: 18/21/22 cold experts against the 16-slot cache): the
   chat must answer, the output must be bit-identical to the every-expert-in-memory run (lane parity), and the
   load line must read "O_DIRECT=off (through the page cache; SAGUARO_HOST_EXPERT_PAGES=0: past it)"; with
   SAGUARO_HOST_EXPERT_PAGES=0 it must read "off" and the direct reads resume.
4. ling / two cards: the load's rest/store figures appear once (the tier opens once) and no double count.
5. the model host / a slot under memory pressure where store_.fork fails: the stderr line
   "[host] slot N: no room for a copy of the chat it starts like (...): it goes on in that chat's place, from
   token R of F" must print, and the chat must continue on the original record.
6. The 1.4.0 soak on every target card (ref/RULES.md:4), as always.