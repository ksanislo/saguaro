# REPORT-int-review7-144 - the 12-29 hand-made changes on 1.4.4, read before the release candidate

Base: saguaro/q1-int-144. Range: `git diff fb32929e75 4eeece2f87` (CHANGELOG.md skipped, per the plan).
Rules: ref/RULES.md. Reading and CPU tests only; no GPU run, no code change (this job changes no code - the
only commit is this report; there was nothing to commit per numbered step).

## Verdicts

| # | change | verdict |
|---|--------|---------|
| 1 | src/ik2/ik2_main.cu (964b29db38): read_work_need / read_room / the load's room floor | the load's floor is sound; the read_room refusal relaxation is a finding (F1) - on CUDA it makes the refusal dead code |
| 2 | src/ling/ling_model.cu + ling_expert_tier.hpp (a8d37f7f62, 2d8c413f00, 4a84bdb841, 8f293c67ea, 975b39e4d2): cold experts in parts, read_many, the page cache | MERGE-WITH-NITS: F2 (the pages condition drops the cache term the model subtracts), three nits |
| 3 | runtime/sched/src/host_loop.cpp (8abf7f5c2c): the fork's log line, err cleared | OK - no findings |

## Change 1 - src/ik2/ik2_main.cu (964b29db38)

What changed: (a) the rdna rows' figure extracted from read_room into `read_work_need` (:2853-2862, same
arithmetic as before, now also called at the load); (b) read_room's refusal relaxed (:2882) and its NOTE
suppressed when no expert moved (:2892); (c) at the load, when the fast path's cache ends up short of every
expert, `room` is raised so the first prompt's work buffers stay free (:14768-14777).

### F1 (MEDIUM) - read_room now refuses nothing on CUDA, non-rdna HIP, and rdna once the rows are grown; the plan's "a request that must still be refused" fails there, and a refused-then-crashed request takes the whole engine with it

src/ik2/ik2_main.cu:2882: `if ((!ok || fr2 < floor_b) && fr2 < (work_need > work_have ? work_need - work_have : 0))`.
The second conjunct is `fr2 < 0` whenever `work_need <= work_have` - which is always on CUDA (read_work_need
returns 0, :2861; kv_lazy_work_have returns 0, :3628), on every non-rdna HIP model, and on rdna once the rows
are grown to the read's chunk. A size_t is never `< 0`, so the refusal branch - the whole of
ik2-first-read-oom-144's protection for requests that do not grow the commit (kv_grow returns at :845 before
its floor protects, when need <= used) - is dead code there.

Concrete failing case (CUDA): a 16 GB T4, elastic VMM start, a request inside the committed start step (no
grow), the card's free under the first-use buffers after kv_relief (say 10 MiB - a co-tenant process;
floor_b = 192 MiB with work_need = work_have = 0). Before: read_room refused - the ERR line
"the prompt read's work buffers need 0.19 GiB free ..." (:17248-17255), the request fails, the engine and
every other chat stand. Now: the read runs, the first cuBLAS/attention cudaMalloc fails, cu_fail (:8979) with
g_wd_busy set (the call at :17246 is after busy = true at :17236) prints its own ERR and `_Exit(4)` - the
whole engine process restarts, every live chat cut.

Same shape on RDNA's first read: free = 260 MiB, rows = 248 MiB (the crash row's chunk,
tests/ik2_plan_test.cpp:291): 260 >= 248 so no refusal; the rows fit, then the ~85 MiB attention first-use
buffers (ik2_plan.hpp:84-85) fail - `_Exit(4)`. Before: refused (floor_b = 440 MiB).

Context: the commit message says the relaxation is deliberate ("a missing margin alone refuses no request") -
the 192 MiB margin overstates the real first use, so the old rule refused requests that could have run. The
crash window is narrow (free < the rows' shortfall + the real first use), but on CUDA the entire refusal path
is dead, and the comment at :2843-2844 still promises "What cannot be covered fails the request with a
message, never crashes". The manager's call: keep and fix the comment, or refuse on `fr2 < floor_b` again (or
on `fr2 < shortfall + the real first-use figure`).

### The rest of change 1 - checked, sound

- The load's floor (:14768-14777): fires only on g_fast_want with rows_b > 0 (HIP rdna) and `fr > room`;
  raises room to kv_grow_floor(0, rows_b, 0) + 192 MiB = rows_b + 384 MiB when the experts' whole
  (256-byte-rounded per expert, :14774) do not fit beside it - budget (:14797-14798) then shrinks (to 0: the
  cache streams, starts empty) and the read's floor (192 MiB + rows) stays free. `fr > room` keeps
  `fr - room` from underflowing; W.Tm is set at :14345 before the call, and even_chunk divides by it (>= 1).
- A start whose cache streams and is empty: covered above; where fr is under the new room the budget is 0 and
  the first read is refused cleanly on rdna (shortfall > 0 still refuses) - the degenerate corner degrades to
  a refusal, not a crash.
- All experts fit: then all_b <= budget <= fr - room - lookup_room < fr - room, so no bump - nothing changes.
  (Nit, in passing: the trigger is `all_b > fr - room`, not `all_b > budget` - a cache short by less than
  lookup_room gets no bump. A window lookup_room wide.)
- Two T4 (--tp) and a P40: rows_b = 0 on CUDA - the block is skipped entirely; --tp's per-member all_b uses
  the member's share (eb / tpN at :13684, exp_b / g_tpn at :13073) consistently were it HIP. The only CUDA
  behaviour change at load is none; at request time it is F1.
- --kv-window (g_kv_window_req, :13746) touches only the kv_b planning figures - no shared input with the
  bump (fr, all_b, room). --ram-cap-gib (SAGUARO_IK2_RAM_GB) acts only on the offload path (g_off_dynamic,
  :13306; :6331-6379), mutually exclusive with g_fast_want - no interaction.
- `note && gave` (:2892): the "0 experts moved" NOTE no longer prints - an improvement.
- Observation (hosted): the bump reads `fr` before the hosted keep subtraction (:14795), so its trigger sees
  a rosier figure than the budget does. Hosted corner only.

## Change 2 - src/ling/ling_model.cu + ling_expert_tier.hpp (+ the page cache commit 975b39e4d2)

What changed: split_cold_parts (ling_expert_tier.hpp:80-127) and the served-in-parts path in run_cpu_entries
(ling_model.cu:3764-3880); HostExpertTier::read_many (ling_expert_tier.hpp:238-242); the bulk cold read in
ffn_moe_prefill_macro (ling_model.cu:5279-5315); the pages decision at the load (ling_model.cu:2613-2628) and
the log line (:2664); SAGUARO_HOST_EXPERT_PAGES allowlisted (config/env_reads_allow.txt:2221).

### F2 (LOW-MED) - the pages condition drops the drive cache's bytes the model subtracts; the window is cache_bytes wide

ling_model.cu:2619-2622: `pages = env-on && rest > store && have > store && rest - store <= have - store`,
which reduces to `rest <= have`. The model (models/qfn/qfn_shared_experts.cpp:120-127) asks `rest <= left`
with `left = available - take`, `take = budget + cache_bytes` - i.e. the drive remainder PLUS the RAM store
PLUS the cache all fit the free RAM. Ling's inequality cancels `store` on both sides and never counts the
cache (16 slots x the largest expert's page-rounded bytes, ling_expert_tier.hpp:71-77 - FileTier maps it as
RAM at file_tier.cpp:122-124).

Concrete case: 8 GiB free (have = rest = 8), store budget 6 GiB (store = 6), cache ~24 MiB. Ling: 8 > 6,
8 > 6, 2 <= 2 -> pages ON. QFN: left = 8 - 6.024 = 1.976 < 2 -> OFF. With pages on, after open the tier
holds store 6 GiB + cache + a 2 GiB page-cache remainder - over the free RAM by the cache's width; the page
cache cannot hold the remainder, its pages get reclaimed and the affected experts re-read from the drive on
every pick (thrashing). Not a crash - the pages are reclaimable by design - but the model's promise ("read
through the page cache WHILE the machine's free RAM holds it", qfn_shared_experts.cpp:120-121) does not hold
in that window. Fix: subtract the cache's bytes as QFN's take does.

### Nits and observations

- N1 (stats): the prefill bulk path counts every cold expert as an SSD fetch (ling_model.cu:5310
  `ssd_fetch_picks_.fetch_add(ids.size())`), but "cold" there means "not pinned" (:5283-5286) - a RAM-store
  copy that is not pinned is served from RAM (source.cpp:180-183) and counted as SSD. The old path counted
  exactly (read_expert_blob, ling_model.cu:3722-3740, ram vs ssd). Log figures only.
- N2: a token whose OWN cold experts exceed slots forms a part that still exceeds them (the flush needs
  `!cur.empty()`, ling_expert_tier.hpp:116), so begin() refuses it (source.cpp:126-131) and run_cpu_entries
  throws - the "never refused" goal does not hold in that corner. Unreachable in production (8 experts a
  token, docs/LING.md:13, against the fixed 16 slots, ling_expert_tier.hpp:71); reachable only with a small
  synthetic cache, and no test covers it. Same behaviour as before the change.
- N3: QFN raises the readers for page-cache reads (`if (fo.keep_pages) fo.threads = 8`,
  qfn_shared_experts.cpp:128); Ling keeps `max(2, lane_threads)` (ling_expert_tier.hpp:191). Perf only.
- N4: QFN's available is min(available, commit) (host_available_memory, qfn_shared_experts.cpp:100-102);
  Ling's `have` is MemAvailable under cgroup limits only (hy4_lane.cpp:636-648). A commit-limited machine
  could overestimate. Narrow.
- Exceptions inside parallel_for: Lane's workers carry no catch (hy4_lane.cpp:195-217), so an escaping
  exception would terminate the process. The new lambda is bool-based (read_many returns false + err; the ok
  flag throws OUTSIDE parallel_for, ling_model.cu:5305-5312), so every expected failure is safe; only an
  unexpected one (bad_alloc from copy_many's vectors, source.cpp:175-177) could terminate. Safe as written.
- docs/SETTINGS.md:342's line for SAGUARO_HOST_EXPERT_PAGES says "the model host, Qwen" - Ling now reads the
  same switch; the line could say both. (The rule's check passes: the switch is not read by serve/ or
  saguaro.py beyond the generated table.)

### The rest of change 2 - checked, sound

- rest/store arithmetic: h_slot is filled before the pages block (ling_model.cu:2505 vs :2615-2622), so
  `rest` counts exactly the experts outside VRAM; the dense-lead layers are skipped and blob_bytes offset by
  n_dense_lead (:2616-2618), the same lead expert_layout was built with (:2581); store = min(rest,
  ram_budget_bytes) with the budget from avail_ram - spare under the cap (:2301-2307). ✓ (F2 is the only
  defect in it.)
- A memory cgroup below free RAM: hy4::ram_available is cgroup-aware (ram_under_cgroup_limits,
  hy4_lane.cpp:645-647) - the 1.3.5 sizing class is covered. ✓ (N4 is the residual.)
- lane_ null: the bulk path takes `direct() || !lane_` (:5299); copy_many needs no lane. ✓
- SAGUARO_HOST_EXPERT_PAGES=0: pages false -> keep_pages false -> the O_DIRECT fds open (file_tier.cpp:108)
  and every read FADVs DONTNEED (:84-88) - the pre-change behaviour, bit for bit. The env test is QFN's
  expression verbatim (qfn_shared_experts.cpp:125-126). The read is allowlisted; check_env_ban passes
  (3207 reads, 2353 pairs) and gen_env_switch_table.py leaves serve/env_switches.py byte-identical. ✓
- The RAM ledger's figures: the ledger notes the store's and the cache's mappings through OsHostMem
  (host_mem.cpp:44-48) - unchanged by pages; the page-cache pages are noted by nobody, as in QFN (reclaimable,
  outside the user's cap - the comment at ling_model.cu:2613-2614 says so). ✓
- Two cards: the tier opens once per Model (the host_state block); rest sums h_slot over every card's layers;
  the prefill bulk read is card-independent. ✓
- The split's arithmetic and bit-identity: a token's entries stay in ONE part and in their entries' order
  (split_cold_parts groups by first appearance, keeps indices ascending), cpu_experts zeroes its output
  (hy4_lane.cpp:740) and adds each token's rows in the entries' order, so a part's rows are bit-identical to
  the one call's; out is pre-zeroed for the tokens no part covers (none). The test drives exactly this at the
  plan's cold counts (1/16/17/60/512) and compares bit for bit - passing. ✓
- read_many: copy_many claims no cache slot (the drive's bytes go past it, source.cpp:172-186), so duplicate
  ids and the concurrent one-by-one page-cache reads (ling_model.cu:5302-5306) are race-free; the per-part
  Batch releases at each part's end (source.hpp:68) freeing the slots for the next part. The staging's event
  sync stays once per call (:5296), as the old `waited` flag had it. ✓
- The refusal the change keeps: a single acquire of more cold experts than the cache holds is still refused
  by name (the test checks it) - only the layer-level serving moved to parts. ✓

## Change 3 - runtime/sched/src/host_loop.cpp (8abf7f5c2c)

OK - no findings.

- The log line (:808-811): the format and the arguments agree (slot %d int, err %s the fork's reason, reuse
  and fed.size() cast to long long); `rec` is still the original record there (every earlier exit either
  resets both rec and mt or returns: :763-772, :775-780, :783-791), so "from token %lld of %lld" names the
  record the chat goes on in. The message matches the behaviour: the fork failed, mt.from_ckpt stays true, the
  chat restores the checkpoint at :821 and writes on the record's place - the comment at :793-799's intended
  fallback ("the history gives way"), now said.
- `err` cleared on every way out: err is open()'s local. The fork's err is cleared at :812 on both branches.
  The ways out: :765 (err empty), :779 (err empty), :784 `hold(r, err)` (make_resident's reason, carried on
  purpose), :785 (discarded with the frame), and the tail `return true` - where err may still hold a stale
  make_resident reason from :783-790, but nothing reads it: the fork block is skipped (mt.rec null), create
  sets its own err on failure (store.cpp:737-743), and restore_checkpoint/unslide (:821-828) read err only
  after a call that returned false and set it. No leak. ✓

## Tests run (CPU only, one at a time) and their results

1. ik2_plan_test (standalone: g++ -std=c++20 tests/ik2_plan_test.cpp - the cmake target sits behind
   MAYA_ENABLE_CUDA; the test itself is no-GPU): "ik2_plan_test: ok".
2. ling_expert_tier_test (cmake, scratch/build): "ling_expert_tier_test: 6123 checks, 0 failed" - including
   the diff's new read_many check and the split_cold_parts / bit-parity blocks.
3. host_loop_test (cmake, scratch/build): rc 0, "host_loop_test: OK" (23,296 lines of its own log).
4. tools/check_env_ban.py (the setup's venv python): "env ban: 3207 reads, all in the allowlist (2353 pairs)".
5. tools/gen_env_switch_table.py: serve/env_switches.py byte-identical after the run (the table was current).
6. tools.test_settings_doc: 5 tests OK. 7. serve.test_legacy_env_warn: 18 tests OK. (6-7: RULES.md's 12-28
   checks for the new env read.)

TMPDIR was scratch/tmp for every run; nothing was written outside the worktree.

## Builds (no code change owed; done as a courtesy for the reviewed commits)

- HIP -fsyntax-only, gfx1201: tools/hip_syntax_check.py configured once (scratch/hip-syntax), its 668-file
  sweep stopped as instructed; then the two changed .cu files through their recorded commands:
  ik2_main.cu rc 0 (233 warnings, none in the changed regions - the one at :2880 is the untouched
  `mem_info(&fr2, &tot)` line), ling_model.cu rc 0 (147 warnings, none in the changed regions).
- CUDA, nvcc 13.1, sm_75 (scratch/cuda-syntax, -j 2, nice -n 10): both changed TUs compiled to objects,
  rc 0, no errors; ik2_main.cu's 7 warnings are all pre-existing lines (188/285/2244/4385/4393/4464/7765),
  ling_model.cu none. The full targets (saguaro-ik2, ling_engine) belong to the integration build.

## GPU tests left to the manager (none run here - no card was touched)

1. ik2 / RX 9070 XT (the OOM row, ref/9070xt-oom.log: a 24,417-token first prompt inside the committed
   start step, 0.18 GiB free after the load): the first request must ANSWER (no dalloc); where the tier gave
   way the NOTE kv line must print and name a nonzero expert count; where the cache ended short of every
   expert the load must show the raised room (the budget line's figure) and the first prompt must still fit.
2. ik2 / the F1 decision is a code call, not a card run - but if the refusal is kept, a card run should show
   a refused request failing clean (ERR line, engine standing) on a starved card.
3. ling / the small-RAM row (ref/9070xt-ram8.txt:54-59: 18/21/22 cold experts against the 16-slot cache):
   the chat must answer (the old engine served that machine), the output must be bit-identical to the
   every-expert-in-memory run (lane parity), and the load line must read "O_DIRECT=off (through the page
   cache; SAGUARO_HOST_EXPERT_PAGES=0: past it)"; with SAGUARO_HOST_EXPERT_PAGES=0 it must read "off" and
   the direct reads resume. Thin the store with --expert-ram-gib / --ram-cap-gib on a big PC to stage it.
4. ling / two cards: the load's rest/store figures appear once (the tier opens once) and no double count.
5. the model host / a slot under memory pressure where store_.fork fails: the stderr line
   "[host] slot N: no room for a copy of the chat it starts like (...): it goes on in that chat's place,
   from token R of F" must print, and the chat must continue on the original record.
6. The 1.4.0 soak on every target card (RULES.md:4), as always.

## Open questions

1. F1: keep the relaxation (and correct the :2843-2844 comment and accept the crash window + the dead CUDA
   refusal), or refuse again on `fr2 < floor_b` / on `shortfall + the real first-use figure`?
2. F2: subtract the drive cache's bytes from the pages condition as QFN's take does?
3. N1: count the bulk path's store-served copies as RAM fetches (as read_expert_blob did)?
4. docs/SETTINGS.md:342: name Ling beside Qwen on the SAGUARO_HOST_EXPERT_PAGES line?
5. This report is tracked per this run's instruction although RULES.md:14 and tools/test_repo_tidy.py bar a
   tracked task file (cf. 7723ddd751): drop it at the merge, as that commit's message says.