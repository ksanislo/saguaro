# FIX-REPORT-int-review7-144 - the REVIEW-RESULT's findings fixed on this branch

Range: the four fix commits on top of the review's HEAD (3ae7c7f910): e0b5aa0704 (F1), 99d93788c8 (F2),
071f1eb6b1 (N1), 6483d78ee5 (the docs nit). Every FIX-FIRST finding is fixed; of the nits, the cheap ones are
fixed and the three that are not are left with reasons below. Nothing blocked: no manager decision was needed -
F1 took the review's own second suggested fix, which keeps the 12-29 change's intent alive.

## F1 (HIGH) - the read_room refusal, dead on CUDA - FIXED (e0b5aa0704, src/ik2/ik2_main.cu)

What the review found: the refusal's second conjunct `fr2 < (work_need > work_have ? work_need - work_have : 0)`
is `fr2 < 0` - never true for a size_t - whenever `work_need <= work_have`: every CUDA build (read_work_need 0),
non-rdna HIP, and rdna once the rows are grown. The protection ik2-first-read-oom-144 added failed nothing any
more, and a starved no-grow request ran into the first-use cudaMallocs and cu_fail's `_Exit(4)`, the whole
engine with it, where :2843-2844 promises a message.

What I changed (the review's option B, "refuse on fr2 < shortfall + the real first-use figure"): the test is now
`(!ok || fr2 < floor_b) && fr2 < need_b` with `need_b = rows_short + ik2plan::kBlasFallbackSlack` - the rows'
shortfall plus the slack kv_grow_floor keeps for exactly those first-use buffers (the BLAS workspaces' and the
attention's; ik2_plan.hpp:84-85, the review's "~85 MiB on gfx1201"). The gate is kept as it was (it is implied by
`fr2 < need_b`, since need_b < floor_b always - read_room passes blas_pending 0). The ERR line now names the
figure it refused on (need_b, whose description - "the BLAS workspaces' slack and the AMD grouped experts' rows
at the read's chunk" - is exactly need_b). The 964b29db38 relaxation survives in its intended form: the room
margin alone (kKvGrowRoom's 64 MiB, the band need_b .. floor_b) still refuses nothing. The :2843-2844 never-crash
comment is true again; no waiver needed.

The review's failing cases now refuse: CUDA, 10 MiB free after relief (need_b = 0 + 128 MiB): 10 < 128, refused.
RDNA first read, 260 MiB free against 248 MiB rows (need_b = 376 MiB): 260 < 376, refused, where the old floor
(440 MiB) refused cleanly. The relaxation case still runs: rows_short = 100 MiB, 240 MiB free (need_b = 228):
240 >= 228, the read runs (the old floor refused it; the margin alone refuses nothing, as 964b29db38 intended).

Checked: HIP -fsyntax-only gfx1201, both recorded ik2 commands (plain and SAGUARO_IK2_HOSTED), rc 0, no warning
in the changed region (the :2880 nodiscard is the pre-existing untouched mem_info line); ik2_plan_test ok (the
floor arithmetic the fix rides on, kv_grow_floor/rdna_moe_bytes); CUDA saguaro-ik2 built and linked rc 0.

## F2 (LOW-MED) - the pages condition dropped the drive cache's bytes - FIXED (99d93788c8, src/ling/ling_model.cu)

What the review found: `rest - store <= have - store` cancels `store` and reduces to `rest <= have`, dropping the
cache's bytes QFN's take subtracts (qfn_shared_experts.cpp:122-126: `take = budget + cache_bytes`,
`left = available - take`, `rest <= left`). In that cache-wide window the page cache cannot hold the drive
remainder: its pages get reclaimed and the affected experts re-read from the drive on every pick - thrashing.

What I changed: the QFN model ported as it stands - `left = have > store + cache_b ? have - store - cache_b : 0`
(the clamp stands in for QFN's `available > take ? ... : 0`), and `pages = env-on && rest > store && rest - store
<= left`. `cache_b = expert_file_bytes(layout.max_blob())` - the one number the family books and the engine
opens with - is now computed once and passed to the tier's open as well, so the decision and the cache cannot
drift apart. The review's case (8 GiB free, 6 GiB store, ~24 MiB cache) now reads OFF like QFN (left = 1.976 < 2).
SAGUARO_HOST_EXPERT_PAGES=0 is untouched (the env conjunct still comes first; pages false -> direct fds +
DONTNEED, bit for bit as before).

Checked: HIP -fsyntax-only gfx1201 rc 0, no new warning; ling_expert_tier_test 6123 checks 0 failed (the parts
machinery the decision gates); CUDA ling_engine's objects rc 0.

Note for the card run (item 3 below), corrected per the round-2 review's F3: in the review's window - and with
SAGUARO_HOST_EXPERT_PAGES=0 - pages is now false where the cache cannot hold the remainder, as Qwen's is. The
load line (ling_model.cu:2670) then reads "O_DIRECT=on" where the file system opens the O_DIRECT fd (the direct
reads resume - that is the fix, matching Qwen), and plain "O_DIRECT=off" only where the O_DIRECT fd cannot open
(buffered reads then; FileTier's note for it is nowhere surfaced). The old wording here paired the resumed direct
reads with "off" - F3: that string cannot coexist with them (file_tier.cpp:108-118, file_tier.hpp:69).

## N1 - the bulk path counted unpinned store copies as SSD fetches - FIXED (071f1eb6b1, src/ling/ling_model.cu)

The prefill bulk path's "cold" is "not pinned" (tier_->pinned), and a store copy that is not pinned is served
from RAM (copy_many copies it, source.cpp:180-183 counts it ram_hits_) - yet every cold expert was counted as an
SSD fetch. Each unpinned expert is now classified by the store's own test - TieredSource::tier (source.cpp:192-194,
the ram_.find copy_many itself makes) - before the read (copy_many's own find runs within it), and the RAM/SSD
counts are exact, as the kept path counts batch.blobs[].from (:3812-3817) and the parts path does (:3863-3868).
Log figures only; no token path. Checked: HIP rc 0, no new warning; ling_expert_tier_test 6123/0; CUDA rc 0.

## N2 - a token's own cold experts past the slots still refused - NOT FIXED (why)

Unreachable in production (8 experts a token against the fixed 16 slots - the review's own words) and identical
to the pre-change behaviour; the review demands no action. Fixing it is a behaviour change in the parts machinery
for a corner that cannot be reached - not the cheap kind, and not owed. Left as it stands.

## N3 - QFN's readers=8 for page-cache reads not ported - NOT FIXED (why)

Perf only, no verdict impact. Raising the page-cache readers to QFN's 8 is an unmeasured perf change: RULES.md
holds every change behind its switch, OFF until measured, and the two figures already agree wherever
cpu_threads >= 8 (the default is 8 - ling_model.cu's `o_.cpu_threads > 0 ? o_.cpu_threads : 8`). A card
measurement decides it; left to the manager.

## N4 - Ling's `have` not commit-aware - NOT FIXED (why)

Narrow residual (the review's word): a commit-limited machine could overestimate. Porting QFN's
min(available, commit) changes a sizing decision on that class of machine - a measured change, not a cheap one.
The cgroup case the plan names (2c) is already covered: hy4::ram_available is cgroup-aware (the review re-checked
it); N4 is the residual overcommit-limit reading only. Left to the manager with N3.

## docs/SETTINGS.md:342 - the row named only Qwen - FIXED (6483d78ee5)

The row now reads "the model host, Qwen and Ling" - Ling reads the same switch (config/env_reads_allow.txt:2221,
unchanged by these fixes). tools.test_settings_doc: 5 tests OK.

## Observations - no action taken (the review: "no action demanded")

- The tracked task files: REPORT-int-review7-144.md and REVIEW-RESULT.md stay tracked (the review: the standing
  pattern 7723ddd751 drops them at the merge). This FIX-REPORT.md is committed the same way the review's own two
  reports were - named-path `git add -f` past the shared git-dir's exclude (the run's instruction is to commit
  it) - so tools/test_repo_tidy.py bars all three until the merge drops them.
- host_loop.cpp (change 3): unchanged by these fixes; the review's OK stands. host_loop_test not re-run.
- The review's other observations (the unexercised fork-failure stderr line, the untested CPU-side refusal/pages
  conditions, the bump's lookup_room-wide trigger window and its rosier `fr`) - unchanged by these fixes; noted,
  not demanded.

## Builds and tests (CPU only, one at a time; no card touched, no GPU binary run)

HIP (compile only, -fsyntax-only, gfx1201, the recorded compile_commands.json commands from scratch/hip-syntax -
configured once with tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
--ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201; its 668-file sweep not run, per the standing
instruction - the integration runs it once):

- src/ik2/ik2_main.cu: both recorded commands (plain and SAGUARO_IK2_HOSTED) rc 0 after the F1 fix; the only
  warning near the region is the pre-existing :2880 mem_info nodiscard.
- src/ling/ling_model.cu: rc 0 after the F2 and N1 fixes; the warning-site diff against the review's log is line
  shifts only (+6, +8) - no new warning.
- src/ling/ling_expert_tier.hpp: not changed by these fixes; its code rides ling_model.cu's compile (above).
- runtime/sched/src/host_loop.cpp: no HIP part (plain C++; unchanged here) - no HIP check owed.
- docs/SETTINGS.md: no compile part - no HIP check owed.

CUDA (nvcc 13.1, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, sm_75, scratch/cuda-syntax, -j 6,
nice -n 10) - the full targets the fixes touch:

- saguaro-ik2: built and linked, rc 0. 0 errors; the 7 warnings are the review's pre-existing lines shifted +7
  (ik2_main.cu 188/285/2244/4392/4400/4471/7772), none in the changed regions.
- ling_engine (OBJECT library): all objects built, rc 0; 0 errors, no warning in the changed files.

CPU tests (the plan's named modules, one at a time; all passed):

1. ik2_plan_test (standalone g++ -std=c++20 tests/ik2_plan_test.cpp): "ik2_plan_test: ok".
2. ling_expert_tier_test (cmake, scratch/build): "6123 checks, 0 failed".
3. tools.test_settings_doc: 5 tests OK.
4. tools/check_env_ban.py: "env ban: 3207 reads, all in the allowlist (2353 pairs)" - no env read added, moved or
   removed by these fixes (the SAGUARO_HOST_EXPERT_PAGES getenv stays in ling_model.cu, allowlisted at :2221).

Not re-run, and why: host_loop_test (host_loop.cpp unchanged; the review's run stands); gen_env_switch_table.py
and serve.test_legacy_env_warn (no env read changed - the allowlist and serve/env_switches.py untouched;
check_env_ban above confirms the tree's reads).

## GPU tests left to the manager (none run here - no card was touched)

1. ik2 / RX 9070 XT (the OOM row, ref/9070xt-oom.log: a 24,417-token first prompt inside the committed start
   step, 0.18 GiB free after the load): the first request must ANSWER (no dalloc); where the tier gave way the
   NOTE kv line must print and name a nonzero expert count; where the cache ended short of every expert the load
   must show the raised room (the budget line's figure) and the first prompt must still fit.
2. ik2 / the F1 refusal is KEPT by the fix (the review's item 2, now definite): on a starved card a request
   inside the committed start step must fail clean - the ERR line "the prompt read's work buffers need %.2f GiB
   free (the BLAS workspaces' slack and the AMD grouped experts' rows at the read's chunk) and the card had %.2f
   GiB", naming the rows' shortfall plus the 128 MiB first-use slack (0.12 GiB on CUDA) - and the engine and
   every other chat must stand.
3. ling / the small-RAM row (ref/9070xt-ram8.txt:54-59: 18/21/22 cold experts against the 16-slot cache): the
   chat must answer, the output must be bit-identical to the every-expert-in-memory run (lane parity). The load
   line (src/ling/ling_model.cu:2670), corrected per F3 - where free RAM holds store + cache + remainder the line
   reads "O_DIRECT=off (through the page cache; SAGUARO_HOST_EXPERT_PAGES=0: past it)" (pages on); with
   SAGUARO_HOST_EXPERT_PAGES=0, or in F2's cache-wide window where pages is now false, it reads "O_DIRECT=on"
   where the file system opens the O_DIRECT fd (the direct reads resume - that is the fix, matching Qwen), and
   plain "O_DIRECT=off" only where the O_DIRECT fd cannot be opened (buffered reads then; FileTier's note for it
   is nowhere surfaced). Do not read the "on" as a failure.
4. ling / two cards: the load's rest/store figures appear once (the tier opens once) and no double count.
5. the model host / a slot under memory pressure where store_.fork fails: the stderr line "[host] slot N: no room
   for a copy of the chat it starts like (...): it goes on in that chat's place, from token R of F" must print,
   and the chat must continue on the original record. (Unchanged by these fixes - the review's item stands.)
6. The 1.4.0 soak on every target card (ref/RULES.md:4), as always.