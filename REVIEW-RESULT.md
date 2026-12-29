# REVIEW-RESULT-int-review7-144 (round 2) - the 12-29 fix commits on 1.4.4, re-reviewed before the release candidate

Verdict: FIX-FIRST

Range reviewed: `git diff 4eeece2f87..HEAD` - the report commit 220fcc7c81, the round-1 verdict 3ae7c7f910, the
four fix commits (e0b5aa0704 F1, 99d93788c8 F2, 071f1eb6b1 N1, 6483d78ee5 the docs row) and the fix report
3e0a9d9187 (FIX-REPORT.md). The plan is PLAN-int-review7-144.md (the review of the three 12-29 hand-made
changes); the coder's report for this range is FIX-REPORT.md. Every line number below is this worktree's HEAD,
and every claim was re-derived by reading the code here, not taken from either report.

The headline: the four code fixes are all correct - F1, F2 and N1 each reproduce as sound against the code and
against the Qwen model they port (verification below, with the arithmetic re-done). The single FIX-FIRST ground
is F3: the FIX-REPORT's card-run instruction for F2 states the wrong expected load line - an expectation that
cannot hold as written, on the one card run whose whole purpose is to verify F2. No code impact; the fix is a
prose correction to FIX-REPORT.md. The code is mergeable; the report's verification instruction is not yet right.

## The fixes, verified correct

### F1 (e0b5aa0704, src/ik2/ik2_main.cu) - read_room's refusal lives again: CORRECT

What the fix does (src/ik2/ik2_main.cu:2887-2894): `rows_short = work_need > work_have ? work_need - work_have
: 0`; `need_b = rows_short + ik2plan::kBlasFallbackSlack`; the refusal is `(!ok || fr2 < floor_b) && fr2 <
need_b`, and the ERR line now names `need_b`. This is the round-1 review's own option B ("refuse on shortfall +
the real first-use figure").

Re-derived, it is sound on every axis:

- The figure. `kBlasFallbackSlack` is 128 MiB (src/ik2/ik2_plan.hpp:84-85), the constant `kv_grow_floor`
  already keeps free for exactly these first-use buffers ("hipBLAS / rocBLAS / cuBLAS workspaces and the
  attention's first-use buffers: ~85 MiB on gfx1201"). `floor_b = kv_grow_floor(0, work_need, work_have)`
  (ik2_main.cu:2871) = kKvGrowRoom 64 MiB + kBlasFallbackSlack 128 MiB + blas_pending 0 + rows_short
  (ik2_plan.hpp:86-88), so `need_b < floor_b` always (the gap is the 64 MiB room) and the gate
  `(!ok || fr2 < floor_b)` is implied by `fr2 < need_b` - the gate is redundant but harmless, kept as it was.
  The hipBLASLt workspace is reserved before the free figure is read (ik2_main.cu:2868, "the workspace is
  reserved before the free figure is read"), which is why blas_pending is 0 here; what is left to first use is
  the fallback slack plus the rows - exactly `need_b`.
- The dead branch is dead no more. On CUDA `read_work_need` returns 0 (ik2_main.cu:2861) and
  `kv_lazy_work_have` returns 0 (:3635), so rows_short = 0 and need_b = 128 MiB: a starved read (fr2 under
  128 MiB) is refused again, where 964b29db38's `fr2 < 0` refused nothing. The round-1 failing case reproduces
  as refused: 16 GB card, elastic VMM start, a no-grow request inside the committed start step, 10 MiB free
  after relief - 10 < 128, refused; the call site fails the request cleanly (NOTE kv + ERR + DONE cancel, busy
  reset, ik2_main.cu:17253-17266) and the engine and its other chats stand, where before the fix the read ran
  into the first-use cudaMallocs and cu_fail's `_Exit(4)` took the whole engine. The RDNA case refuses too:
  260 MiB free against 248 MiB rows -> need_b = 376 MiB, 260 < 376, refused (the old floor refused at 440).
- The 964b29db38 relaxation survives in its intended form. The refusal window shrank from `fr2 < floor_b`
  (the pre-964b29db38 test, `git show 964b29db38`) to `fr2 < need_b`; the band [need_b, floor_b) - the 64 MiB
  room margin - still refuses nothing, which is exactly what 964b29db38 intended ("a missing margin alone
  refuses no request"). The fix's relaxation case checks out: rows_short 100 MiB, 240 MiB free -> need_b 228,
  240 >= 228, the read runs. So the fix over-refuses nothing relative to the pre-relaxation behaviour and
  under-refuses nothing relative to the dead branch.
- The never-crash comment is true again. ik2_main.cu:2843-2844 ("What cannot be covered fails the request with
  a message, never a crash") now holds on CUDA, non-rdna HIP and rdna-alike; no waiver is owed.
- Feature-OFF / no-pressure behaviour is unchanged: with the card's free at or above need_b nothing is refused,
  exactly as before; the only behaviour change is the restored refusal in the starved window. The CLI call site
  (:17940) and the serve call site (:17253) both take the same clean-fail path.

### F2 (99d93788c8, src/ling/ling_model.cu) - the pages condition subtracts the cache's bytes: CORRECT, a faithful port

What the fix does (src/ling/ling_model.cu:2619-2628): `cache_b = expert_file_bytes(layout.max_blob())` computed
once and passed to the tier's open as well (:2632); `left = have > store + cache_b ? have - store - cache_b :
0`; `pages = env-on && rest > store && rest - store <= left`.

Re-derived against the model the plan names (models/qfn/qfn_shared_experts.cpp:122-126): QFN asks
`rest <= left` with `left = available - take`, `take = budget + cache_bytes`. Both sides reduce to the same
rule - the store cancels: QFN's `all - budget <= available - budget - cache` is `all + cache <= available`;
Ling's `rest - store <= have - store - cache` is `rest + cache <= have` (rest being the experts outside VRAM,
QFN's `all` playing the same role). The clamps match (QFN's `available > take ? ... : 0` is Ling's
`have > store + cache_b ? ... : 0`), and the `rest > store` conjunct is Ling's `!all_fit` (the store cannot
hold every expert). The round-1 concrete case now reads OFF like QFN: 8 GiB free, 6 GiB store, ~24 MiB cache ->
left = 1.976, rest - store = 2 > 1.976, pages off (the old form reduced to `rest <= have` and read ON). The
cache's bytes are the one number the family books and the engine opens with (src/ling/ling_expert_tier.hpp:75-77,
16 slots of the largest expert's page-rounded bytes), now computed once (:2619) so the decision and the open
cannot drift. No overflow: store and cache_b are both bounded by realistic RAM figures. Feature-OFF is
untouched: the env conjunct still comes first, so SAGUARO_HOST_EXPERT_PAGES=0 gives pages false -> keep_pages
false -> the O_DIRECT fds open (runtime/experts/src/file_tier.cpp:108-118) and every read FADVs DONTNEED
(file_tier.cpp:87) - the pre-change behaviour, bit for bit. The only behaviour change is the intended one: in
the cache-wide window where the page cache cannot hold the remainder, pages is now false (direct reads resume)
where it was true (thrashing).

### N1 (071f1eb6b1, src/ling/ling_model.cu) - the bulk path's fetch stats count exactly: CORRECT

What the fix does (src/ling/ling_model.cu:5308-5310, :5323-5324): before the bulk read, each unpinned ("cold")
expert is classified by `tier_->source().tier(li, ids[k]) != experts::Tier::Ram`; the read then adds
`ids.size() - ssd` to `ram_fetch_picks_` and `ssd` to `ssd_fetch_picks_`.

Re-derived, it is sound: `TieredSource::tier` (runtime/experts/src/source.cpp:192-194) is
`ram_.find(layer, expert) != nullptr ? Tier::Ram : Tier::File` - the store's own test, the very `ram_.find`
`copy_many` makes (:180-183), so the classification matches what the read will do, as the kept path counts
`batch.blobs[].from` (ling_model.cu:3812-3818) and the parts path (:3863-3869). `ssd <= ids.size()` (one bump
per id), so `ids.size() - ssd` cannot underflow; both counters are `std::atomic<unsigned long long>`
(src/ling/ling_model.hpp:699-700) and the cast matches. `tier()` is lock-free and advisory only - it never
dereferences (RamStore::find reads an atomic `where_` over immutable `places_`, runtime/experts/src/ram_store.cpp)
and the read itself holds the fence and re-finds inside `copy_many`, so a concurrent give-way/take-back between
the classification and the read can miscount a log figure by one at worst; the token path is untouched and the
output stays bit-identical. Log figures only, as rated.

### The docs row (6483d78ee5, docs/SETTINGS.md:342): CORRECT

The SAGUARO_HOST_EXPERT_PAGES row now reads "the model host, Qwen and Ling" - Ling reads the same switch
(allowlisted at config/env_reads_allow.txt:2221, unchanged by these fixes). tools.test_settings_doc passes
(5 tests, below).

## Finding

### F3 (the FIX-FIRST ground; LOW-MED in kind - report prose, no code impact - but it breaks the verification of F2, so it cannot pass) - the FIX-REPORT's card-run item 3 states the wrong expected O_DIRECT load line

FIX-REPORT.md:147-152 (card-run item 3) and FIX-REPORT.md:53-55 (the note for it) say, for the pages-off cases,
that the load line "may read plain 'off' (the direct reads resume)" in F2's cache-wide window, and "With
SAGUARO_HOST_EXPERT_PAGES=0 it must read 'off' and the direct reads resume, as before". The line in question is
src/ling/ling_model.cu:2670:

    tier_->source().files().direct() ? "on" : pages ? "off (through the page cache; SAGUARO_HOST_EXPERT_PAGES=0: past it)" : "off"

Concrete failing case (the manager's own card run, input -> wrong expectation): on any machine whose filesystem
opens O_DIRECT (a normal Linux fs), with SAGUARO_HOST_EXPERT_PAGES=0 - or in F2's cache-wide window, where the
fix makes pages false - the load line reads `O_DIRECT=on`, not "off". The chain: pages false -> keep_pages
false (src/ling/ling_expert_tier.hpp:192) -> FileTier::open takes `if (o.direct && !o.keep_pages)` and opens the
O_DIRECT fds (runtime/experts/src/file_tier.cpp:108-118; `o.direct` defaults true, file_tier.hpp:25, and Ling
never sets it false) -> `direct()` is true (file_tier.hpp:69) -> the first branch, "on". "O_DIRECT=on" is
precisely what "the direct reads resume" means; the FIX-REPORT pairs that behaviour with the wrong string. The
sentence is self-contradictory under either regime: where O_DIRECT opens, the expected string is wrong ("on",
not "off" - and "as before" the page-cache change the same line read "on", 975b39e4d2^:src/ling/ling_model.cu
with no keep_pages in the tier, so the direct fds always opened); where O_DIRECT cannot open, the line does read
plain "off" (the third branch, file_tier.cpp:110-116) but then the direct reads do NOT resume - buffered reads
do - and FileTier's explanatory note ("cannot open ... past the page cache") is never surfaced anywhere (no
caller of FileTier::note()). The first clause of item 3 (pages on -> "off (through the page cache; ...)") is
correct; it is the two pages-off expectations that are not.

Why this is the FIX-FIRST ground and not a nit: ref/RULES.md:6 (the plan's named rules) requires the report to
"say exactly what a card run must show", and the card run in question is the one that verifies F2 - the load
line is F2's only load-time observable, so an expectation that cannot hold sets the verification up to read a
correct fix as a failure (or, worse, to "fix" correct code to match the report). The error also propagated
unverified through REPORT-int-review7-144.md:203-205 and the round-1 REVIEW-RESULT's item 3; this round is the
first to check the code, and passing it a third time with only a note would repeat the pattern the 12-15 rule
exists to stop. The fix is cheap and touches no code: correct FIX-REPORT item 3 and its note to state both
regimes (pages off and the O_DIRECT fd opens -> "O_DIRECT=on", the direct reads resume; pages off and the
O_DIRECT fd cannot open -> plain "O_DIRECT=off", buffered reads), or the test machine's regime. The corrected
expectation is carried in the GPU-test list below so the manager has it either way.

## Observations and nits (no verdict impact)

- Log-message nits in F1's region, both pre-existing wording the fix did not owe: the ERR line's body still says
  "the AMD grouped experts' rows at the read's chunk" on CUDA, where rows_short is 0 (ik2_main.cu:2892-2894);
  and the NOTE at :2900-2904 still prints floor_b, overstating the read's requirement by the 64 MiB room now
  that the refusal figure is need_b. Log figures only.
- No new CPU test accompanies the fixes. The changed conditions live in engine code (read_room's refusal, the
  load-time pages decision, the prefill bulk counters) that no CPU test reaches; tests/ik2_plan_test.cpp covers
  the floor arithmetic they ride on (kv_grow_floor/rdna_moe_bytes) and the parts machinery is covered by
  ling_expert_tier_test, both passing below. The plan's checks for these are reading checks plus card runs -
  consistent with the round-1 observation ("noted, not required"), so this is noted, not demanded.
- N2/N3/N4 left unfixed with reasons (FIX-REPORT.md:66-84): accepted. N2 is unreachable in production (8
  experts a token against the fixed 16 slots) and unchanged from before; N3 (QFN's page-cache readers = 8) and
  N4 (commit-aware available) are unmeasured perf/sizing changes, and RULES.md holds every change behind its
  switch OFF until measured - leaving them is the rule-compliant choice. None is a plan item.
- The tracked task files (REPORT/REVIEW-RESULT/FIX-REPORT/PLAN) stay tracked per this run's instruction, past
  the shared git-dir exclude by named-path `git add -f` - the standing pattern (7723ddd751) drops them at the
  merge, so tools/test_repo_tidy.py bars them until then. Noted, not demanded.

## Per-change verdicts

| # | change | verdict |
|---|--------|---------|
| 1 | src/ik2/ik2_main.cu (964b29db38) + the F1 fix (e0b5aa0704) | the fix is correct - the refusal lives again, the relaxation kept; no code finding |
| 2 | src/ling/ling_model.cu + ling_expert_tier.hpp (the 12-29 changes) + the F2/N1 fixes (99d93788c8, 071f1eb6b1) | the fixes are correct - a faithful QFN port and exact stats; no code finding |
| 3 | runtime/sched/src/host_loop.cpp (8abf7f5c2c) | unchanged by these fixes; the round-1 OK stands (host_loop_test re-run green below) |
| - | the FIX-REPORT's card-run instruction (item 3) | FIX-FIRST - F3, the wrong expected O_DIRECT line; a prose correction, no code change |

## Plan conformance

Every numbered item the PLAN (PLAN-int-review7-144.md) and the rules it names (ref/RULES.md) require, against
the commits on the branch. The plan is the review of the three 12-29 changes; its items were carried out in
round 1 (REPORT 220fcc7c81, verdict 3ae7c7f910) and the FIX-FIRST ground it produced (F1) is fixed and verified
here. N2/N3/N4 are the round-1 reviewer's nits, not plan items, and are left with reasons (above).

| PLAN item | status |
|-----------|--------|
| Range `git diff fb32929e75 4eeece2f87`, CHANGELOG.md skipped | done (220fcc7c81's report reviews exactly that range) |
| Rules: ref/RULES.md; reading and CPU tests only; no GPU, no code changes (the review job) | done (round 1 changed no code; this round's code changes are the fix job the FIX-FIRST verdict authorised, and every test below is CPU-only) |
| 1. read_work_need / read_room / the load's room floor | done (964b29db38 reviewed round 1; F1 raised; the fix e0b5aa0704 verified correct above) |
| 1a. a start whose cache streams and is empty | done (round 1; degrades to a clean refusal on rdna - and with F1 fixed, the starved no-grow case refuses clean on CUDA too) |
| 1b. all experts fit (nothing may change) | done (round 1: no bump, nothing changes; the lookup_room-wide trigger window noted there, unchanged) |
| 1c. two T4 (--tp) | done (round 1: rows_b = 0 on CUDA, block skipped; --tp's per-member share consistent) |
| 1d. a P40 | done (round 1: rows_b = 0 on CUDA) |
| 1e. K/V windows (--kv-window) | done (round 1: no shared input with the bump) |
| 1f. the --ram-cap-gib case | done (round 1: offload path only, mutually exclusive with g_fast_want) |
| 1g. a request that must still be refused | done - and now it holds: round 1 raised F1 (the refusal was dead on CUDA), the fix e0b5aa0704 restores it, re-verified above (the 10 MiB-free case refuses clean) |
| 2. cold experts in parts, read_many, pages (QFN's rule the model) | done (the 12-29 changes reviewed round 1; F2 + nits raised; the fixes 99d93788c8, 071f1eb6b1 verified correct above) |
| 2a. rest/store arithmetic | done (round 1; F2 was the only defect, now fixed - the condition reduces to rest + cache <= have, QFN's rule) |
| 2b. layers with the leading dense ones | done (round 1: dense lead skipped, blob_bytes offset matches expert_layout) |
| 2c. a memory cgroup below free RAM | done (round 1: ram_available is cgroup-aware; N4 the residual, left with reasons) |
| 2d. lane_ null | done (round 1: `direct() \|\| !lane_`, copy_many needs no lane) |
| 2e. exceptions inside parallel_for | done (round 1: bool-based, throws outside; the N1 fix adds no throw inside the loop - tier() cannot throw) |
| 2f. SAGUARO_HOST_EXPERT_PAGES=0 | done (round 1 + re-checked here: direct fds + DONTNEED, pre-change behaviour bit for bit; allowlisted; check_env_ban clean below) |
| 2g. the RAM ledger's figures | done (round 1: the ledger notes store/cache mappings via OsHostMem - unchanged by the fix; cache_b is the one number, now passed to open too) |
| 2h. two cards | done (round 1: tier opens once per Model; rest sums every card; bulk read card-independent) |
| 3. the log line when a fork finds no room; err cleared on every way out | done (8abf7f5c2c reviewed round 1, OK; unchanged by these fixes; host_loop_test re-run green below) |
| Every finding needs a concrete failing case (input -> wrong result) and file:line | done (round 1's F1/F2 carried one each; F3 here carries one) |
| Verdict per change | done (the table above) |
| Write REPORT-int-review7-144.md | done (220fcc7c81); the fix round's FIX-REPORT.md (3e0a9d9187) is committed the same way |
| RULES.md:6 - say in the report exactly what a card run must show | NOT met for card-run item 3: the FIX-REPORT states the wrong expected O_DIRECT load line for the pages-off cases (F3) - the FIX-FIRST ground |

Nothing the plan requires is missing or deferred by the coder; the FIX-FIRST verdict comes from the one row
above - a required report statement that is wrong, on the card run that verifies F2. It is a prose correction,
not a code one: the three code fixes are correct and mergeable.

Rules checked: D-069 (no decision by a card's product name anywhere in the diff - the code changes name none;
the product names in the range are test/incident references in the report files, and the rdna probe at
ik2_main.cu:2856 is a capability test). plans/arch-next/SPEC-saguaro.md is not present in this worktree, so no
further rule ids apply; ref/RULES.md's 12-28 env rule was re-checked for the unchanged SAGUARO_HOST_EXPERT_PAGES
read (allowlist line present at config/env_reads_allow.txt:2221; check_env_ban, gen_env_switch_table and
test_settings_doc all run below). tools/review_lint.py is run on this file below.

## Builds and tests I ran (CPU only, one at a time; no card touched, no GPU binary run)

Tests (all passed):

1. ik2_plan_test (standalone, fresh: `g++ -std=c++20 -O2 tests/ik2_plan_test.cpp -o scratch/ik2_plan_test_r2`):
   "ik2_plan_test: ok" - the floor arithmetic (kv_grow_floor/rdna_moe_bytes) the F1 fix rides on.
2. ling_expert_tier_test (cmake, scratch/build; ninja up to date, run fresh): "6123 checks, 0 failed".
3. host_loop_test (cmake, scratch/build; run fresh): rc 0, "host_loop_test: OK" (23,498 lines of its own log).
4. tools/check_env_ban.py (the setup's venv python): "env ban: 3207 reads, all in the allowlist (2353 pairs)" -
   no env read added, moved or removed by these fixes.
5. tools/gen_env_switch_table.py: serve/env_switches.py byte-identical after the run (sha256 verified, git
   status clean) - the generated table is current.
6. tools/test_settings_doc.py: 5 tests OK (the docs/SETTINGS.md row).

HIP (compile only, -fsyntax-only, gfx1201). The configure in scratch/hip-syntax was set up once earlier in this
worktree's run with tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
/data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201, and its 668-file sweep was stopped then, per the
standing instruction - the integration runs that once; I re-used that configure (no build-system file changed
since it was written - the diff touches only the two .cu files, the docs row and the reports) and ran the
changed files' own recorded compile_commands.json commands, the -o/-c pair dropped and -fsyntax-only added
exactly as the tool does it, TMPDIR=scratch/tmp:

- src/ik2/ik2_main.cu (saguaro-ik2 variant): rc 0, 0 errors; 234 warning lines, the only one in the changed
  region the pre-existing :2880 `mem_info(&fr2, &tot)` nodiscard (the untouched line beside the fix).
- src/ik2/ik2_main.cu (SAGUARO_IK2_HOSTED variant): rc 0, 0 errors; same - only the :2880 nodiscard in region.
- src/ling/ling_model.cu (ling_engine variant): rc 0, 0 errors; 148 warning lines, none in the changed regions
  (ling_model.cu:2619-2628, :5304-5324).
- src/ling/ling_expert_tier.hpp: not changed by these fixes; its code rides ling_model.cu's compile.
- runtime/sched/src/host_loop.cpp and docs/SETTINGS.md: no HIP part (plain C++ / prose) - no HIP check owed.

CUDA (nvcc 13.1, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc, sm_75, scratch/cuda-syntax, -j 6, nice
-n 10) - the full targets the changes touch, not just the two TUs. I removed the two changed TUs' objects and
the linked binary first, so the compile below is fresh against this worktree's sources:

- saguaro-ik2: built and linked, rc 0 (scratch/cuda-syntax/saguaro-ik2). 0 errors. The 7 warnings are all
  pre-existing lines (ik2_main.cu 188/285/2244/4392/4400/4471/7772), none in the changed region.
- ling_engine (an OBJECT library - its "build" is its objects): all objects built, rc 0. 0 errors, 0 warnings
  in ling_model.cu.

TMPDIR was scratch/tmp for every run; nothing was written outside the worktree; no GPU binary was run.

## GPU tests left to the manager (none run here - no card was touched)

1. ik2 / RX 9070 XT (the OOM row, ref/9070xt-oom.log: a 24,417-token first prompt inside the committed start
   step, 0.18 GiB free after the load): the first request must ANSWER (no dalloc); where the tier gave way the
   NOTE kv line must print and name a nonzero expert count; where the cache ended short of every expert the load
   must show the raised room (the budget line's figure) and the first prompt must still fit.
2. ik2 / the F1 refusal is KEPT by the fix: on a starved card a request inside the committed start step must
   fail clean - the ERR line "the prompt read's work buffers need %.2f GiB free (the BLAS workspaces' slack and
   the AMD grouped experts' rows at the read's chunk) and the card had %.2f GiB", naming the rows' shortfall
   plus the 128 MiB first-use slack (0.13 GiB on CUDA, where rows_short is 0) - and the engine and every other
   chat must stand.
3. ling / the small-RAM row (ref/9070xt-ram8.txt:54-59: 18/21/22 cold experts against the 16-slot cache): the
   chat must answer, the output must be bit-identical to the every-expert-in-memory run (lane parity). The load
   line (src/ling/ling_model.cu:2670), corrected per F3 - where free RAM holds store + cache + remainder the
   line reads "O_DIRECT=off (through the page cache; SAGUARO_HOST_EXPERT_PAGES=0: past it)" (pages on); with
   SAGUARO_HOST_EXPERT_PAGES=0, or in F2's cache-wide window where pages is now false, it reads "O_DIRECT=on"
   where the filesystem opens O_DIRECT (the direct reads resume - that is the fix, matching Qwen), and plain
   "O_DIRECT=off" only where the O_DIRECT fd cannot be opened (buffered reads then; FileTier's note for it is
   not surfaced). The FIX-REPORT's item 3 says "off" for these cases - that expectation is wrong (F3); do not
   read the "on" as a failure.
4. ling / two cards: the load's rest/store figures appear once (the tier opens once) and no double count.
5. the model host / a slot under memory pressure where store_.fork fails: the stderr line "[host] slot N: no
   room for a copy of the chat it starts like (...): it goes on in that chat's place, from token R of F" must
   print, and the chat must continue on the original record. (Unchanged by these fixes - the round-1 item
   stands.)
6. The 1.4.0 soak on every target card (ref/RULES.md:4), as always.

## Open questions for the manager

1. F3: correct FIX-REPORT item 3 and its note to the two-regime expectation above (a prose edit; the corrected
   expectation is already carried in GPU-test item 3 here)?
2. The two log-message nits in F1's region (the ERR body's "AMD grouped experts' rows" on CUDA; the NOTE's
   floor_b figure now that the refusal figure is need_b) - worth a follow-up, or left as pre-existing wording?
3. As in round 1: drop the tracked task files (REPORT/REVIEW-RESULT/FIX-REPORT/PLAN) at the merge, per the
   standing pattern 7723ddd751.