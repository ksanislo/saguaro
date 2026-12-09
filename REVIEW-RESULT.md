# REVIEW-RESULT-ple-auto-metal-fnext

MERGE-WITH-NITS

The task's diff over the brief's range is report-only: `ec20e9978..HEAD` is 362 commits, of which the first 361
(`ec20e9978..d4762a34c`) are the branch's fast-forward onto the plan's base v1.3.5-rc5 (the tag resolves at
`d4762a34c`; the range is the branch's own already-merged history — win2, bl37b, kv-elastic-vram, the rc2..rc5
releases — the same pattern the ple-auto-oom2 review scoped out), and the one commit of this task is `e4bc71f99`
(REPORT-ple-auto-metal-fnext.md, +93, no code). The plan is a read-and-verify task ("fix only if wrong"); the
report's verdict — the 1.3.5-rc5 Metal fix is correct for Flash-Next, nothing to fix — checks out. Every code
citation, every figure and both test modules were re-verified from the committed tree. Three NITs, all in the
report's wording, nothing owed in code.

## Findings

### NIT-1 — the quoted decision log line is truncated (REPORT:62-64)

The report quotes the engine's log line for the rc4 gate's figure as ending `...beside every consumer): direct`.
The real `decide()` direct arm (engines/qfn/include/strata/core/ple_auto.hpp:88-91) continues
`, with a 65536-row cache (0.01 GiB, the room's eighth within [65536, 67108864] rows; --ple-row-cache sets it)`.
The report's own simulation prints the full line (scratch/flash_next_decision.cpp:80-81, re-run here: the tail is
present). The quote is incomplete, not wrong — a reader checking the simulation sees more than the report quotes.

### NIT-2 — GiB/GB for the rc4 gate's free figure is inconsistent (REPORT:31 vs REPORT:62-63)

REPORT:31 says the rc4 failure mode was "ram chosen on 16.9 GiB free" (matching the rc5 commit `b8699ebb6`'s
"ram chosen on 16.9 GiB free"), but REPORT:62-63 and the simulation (scratch/flash_next_decision.cpp:64,68 —
`avail_g = 16.9` fed as `avail_g * GB` with `GB = 1e9`) use 16.9 **GB** = 15.74 GiB, and REPORT:63 calls it "the
rc4 gate's 16.9 GB figure". 16.9 GiB (18.15 GB) and 16.9 GB (15.74 GiB) are different figures. The conclusion is
unaffected — the 26.82 GiB table does not fit a 32 GB Mac under either — but the report should say which figure the
rc4 gate actually read, or use one unit throughout.

### NIT-3 — "the only remaining 192s" is slightly over-stated (REPORT:37-38)

The core claim is correct: no site sizes the mapped PLE table by 192 any more — window.cpp:1526 is the only such
site and rc5 fixed it to `rows * row_bytes()`. But the parenthetical "the only remaining `192`s are a reader stress
test's header/spec constants" is imprecise: 192 also appears in ple_reader_test.cpp:43 and host_pressure_test.cpp:78
(the same PLE-header constant family as the stress test), ref_quant.cpp:204 (a Q6_K block-scale offset, unrelated),
and vmm.cpp:66,84,265,269 (error-buffer sizes). None of these sizes the mapped table, so the substance holds; the
wording just over-narrows where the other 192s live.

## Verified clean (no finding)

- **The three plan questions, answered correctly.** (1) auto chooses direct with the arena counted: the decision
  (generate.cpp:7179) sets `pf.tier = expert_tier_want(...)` (generate.cpp:7203-7206), which is 0 on Metal because
  `--mmap-experts` is forced (generate.cpp:4312) and no `--resident-budget-gib` is given (expert_source.hpp:135 —
  the `mmap_experts` arm returns 0; the Mac config never sets a resident flag, saguaro.py:12245-12247), then under
  `#if defined(SAGUARO_GPU_METAL)` adds `ple_auto_window_bytes()` (generate.cpp:7207-7211), which opens the shard
  (`g_shard1`, set at generate.cpp:4311 before the decision), finds `ExpertStream::wanted` true (stream.cpp:37,
  `SAGUARO_METAL_STREAM=1` from saguaro.py:12261) and returns `arena_budget(am)` — with `SAGUARO_METAL_ARENA_GB`
  set that is the configured arena outright (arena_budget.h:113). (2) the stream plan sizes the mapped table by
  `row_bytes()` (window.cpp:1526), the rc5 change from the 192.0 guess. (3) no uncounted Metal RAM consumer for this
  config: no `--vision`/picture tower (METAL.md:17-19), no `--mtp` (MTP needs it, generate.cpp:5245/5265/6742) and
  `--suffix-draft 0` when streaming (saguaro.py:12246), `--spec 2` inert without a draft layer; K/V growth is met by
  the arena giving way (window.cpp:3309-3383, "the expert arena gave way" at :3361), not the table.
- **The arithmetic.** 320,001,536 x 90 B = 28.80 GB = 26.82 GiB (ngram.hpp:34,48-49: PLE_HEAD_DIM 160, rows
  320001536, IQ4_NL row (160/32)*18 = 90); the 192/row guess would say 61.44 GB (2.1x over); the Qwen4 table
  160,003,584 x 72 = 10.73 GiB (the rc4 bug's shape); the Mac arenas 12.8 / 9.3 GB follow from
  `qfn_metal_arena_gb` (saguaro.py:12088-12095: 32 x 1.073741824 x 0.75 - held - 6.0, rounded); the log line's
  figures (15.74 / 11.92 / 0.47 / 4.00 GiB, room 0) reproduce exactly.
- **The tests, re-run from the committed tree, one at a time, CPU-only.** `ple_auto_test.cpp` rebuilt
  `-std=c++20 -Wall -Wextra -Werror -O2`, **50 checks passed**, rc 0 (it pins Flash-Next's 26.82 GiB table as not
  fitting a small room -> direct, ple_auto_test.cpp:156-160). `arena_budget_test.cpp` rebuilt clean, **all passed**
  (53 checks, 0 FAIL), rc 0 — including the M4 32 GB figures and `SAGUARO_METAL_ARENA_GB` winning outright. The
  scratch simulation (gitignored, .gitignore:22) re-run: every 32 GB-Mac figure chooses DIRECT with the arena
  counted, and the counterfactual (arena not counted, 30 GB free) is still DIRECT.
- **Feature-OFF / generated-file / locks.** This task's diff changes no code, so there is no new OFF-path risk; the
  rc5 fix it verifies is Metal-only and guarded (`#if defined(SAGUARO_GPU_METAL)` at generate.cpp:7207-7211 and the
  declaration at :185-187; window.cpp is a Metal-engine file), so CUDA/HIP builds are byte-identical. The hook runs
  single-threaded at startup (the decision block is in main's start path); no new locks, no stdout interleaving
  concern. `serve/qfn_engine.py` is untouched by the task and is the source (its header: "This file is the source:
  edit it directly"; the generator was deleted in 3b064de7d) — the generated-file rule is not engaged.
- **Hygiene.** Single author (Ken Sanislo), no Co-Authored-By / Claude-Session / Assisted-by trailers, named-path
  commit of the REPORT only, the REPORT force-added past the shared info/exclude that names `REPORT-*.md` (line 28,
  and the specific line 927) — the house way; `scratch/` gitignored; no paths outside the repo and no secrets in the
  added lines; the plan's one real start on the Mac's beta install is correctly listed for the manager (REPORT:80-87)
  as not runnable in this CPU-only, Mac-less worktree.

## GPU / Mac tests left to the manager (carried from the report, REPORT:78-87)

1. The plan's one real start of the Flash-Next config on the Mac's **beta** install (production's :8080 stays up):
   capture the `--ple-io auto:` decision line and the `strata metal stream:` planned-footprint line, confirm the
   choice is **direct** with the arena in the tier figure, then stop it — the on-hardware confirmation of the
   simulation.
2. A longer-conversation run on the Mac to watch the K/V growth give way from the arena ("the expert arena gave
   way" / "grew back") with the table direct.
3. (Unchanged from rc5's own gate) the Qwen4 streamed-arena regression on the Mac, if the rc4 fix is to be
   re-confirmed on hardware.

Nothing edited but this file. Force-added past the shared info/exclude that names REVIEW-RESULT.md (line 42), the
house way for the task's review; named-path commit of this file only.