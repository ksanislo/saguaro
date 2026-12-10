# REVIEW-RESULT port-start-total-ngram: MERGE-WITH-NITS over 39e2655b4f..HEAD (0036660daa, the report alone - a NO-GAP audit on the plan's else branch, report-only)

The audit's answer - "nothing missing", the start's one total already includes the n-gram
table - holds. The diff is the report file only (git diff --stat 39e2655b4f..HEAD:
REPORT-port-start-total-ngram.md, +205, one file); no code changed, so feature-OFF is
unchanged trivially, locks/threads/stdout are moot, the generated-file rule is moot and
honoured (serve/qfn_engine.py untouched - and in this tree the file is its own source,
serve/qfn_engine.py:3, the extractor tools/saguaro/extract_qfn_engine.py deleted at
3b064de7d9, so the rule cannot engage), and no test module is named by the plan. Every
load-bearing file:line in the report verifies at HEAD, the Basalt side of the comparison
verifies in the in-worktree clone, and the report's hygiene claims verify. Three NITs
(two wording/arithmetic slips and a citation drift class, all resolving, none changing a
conclusion) and three INFOs, nothing blocking, nothing owed.

## The verdict's own claims, verified

- **The baseline is merged here, as the report says.** ple-auto-oom2's four commits
  (24c2563b60, b8fd4cb9e, 48af5a4a3, a24010e991) and the 1.3.5 merge 91a54d5ebd are all
  ancestors of HEAD (git merge-base --is-ancestor, each checked). ple-locked-double-count
  is NOT here: 4657095438/a59ba53db2/966beff95a/408fe50584 are all non-ancestors, the
  branch saguaro/q1-ple-locked-double-count cuts from f85d416c7 (the merge-base of HEAD
  and that branch is exactly f85d416c7, the ple-auto-oom2 tip - the report's "cut from
  ple-auto-oom2's tip" verified), and its tip 499bcfd35e is the "REVIEW-RESULT
  ple-locked-double-count: MERGE" commit the report names. HEAD's plan condition at
  generate.cpp:10263 indeed still lacks the `!ple_table.locked()` flag (the line reads
  `ple_table.is_open() && ple_table.mode() == ...Mmap`), so finding 1 is accurate.
- **The engine's start's one total counts the table on every shape** (REPORT section 1):
  the auto decision at generate.cpp:7179-7290 (`o.ple_io == "auto" && ple_table.is_open()`
  at :7179) counts the table's own bytes (pf.table_bytes = rows x row_bytes at
  :7181-7182) beside the expert RAM expert_tier_want gives for every shape
  (expert_source.hpp:130-140: named budget / what-fits clamp / the stock arena's
  expert_bytes + max_blob / mmap-experts' 0 - all four arms read) and the committed K/V
  over MemAvailable less the plan's 4 GiB margin (ple_auto.hpp:59-92's decide:
  room = available - tier - kv - kReserveBytes at :72, ram when table_bytes <= room at
  :77, else direct with rows = room/8/row_bytes clamped [65536, 67108864] at :84-85;
  kReserveBytes = 4 GiB at host_ram_plan.hpp:31, kCacheRoomDivisor = 8 at ple_auto.hpp:41
  - the arithmetic the report quotes, re-derived). The host-RAM plan counts the table when
  IN RAM (generate.cpp:10263-10265: Mmap -> rows x row_bytes, else the row cache's want)
  and the mlock-downgrade gate is tier + K/V + margin (generate.cpp:7265-7286: the
  `ch.ram && !ple_table.locked()` gate, `need = tier + kv + kReserveBytes`, the reopen at
  :7273-7279). The table's open (:4968-5020's block, the open at :4986) precedes the
  decision (:7179), matching Basalt's loader order - the report's ordering claim holds.
  The Metal window's arena is counted too (generate.cpp:7208-7211's SAGUARO_GPU_METAL
  `pf.tier += ple_auto_window_bytes()`; the rc4 origin b8699ebb6c and the CHANGELOG 1.3.5
  Mac line both verified) - so "every shape (CUDA/HIP/Metal)" stands.
- **The Basalt comparison is accurate** (read in the in-worktree clone scratch/basalt -
  main tip 41f19c6da, b583adde4 an ancestor of it, both verified; the clone is gitignored,
  scratch/ at .gitignore:22, and stays untracked): b583adde4's own diff shows what the
  report says - the table becomes a LoadItem::part "n-gram table" of the start's plan,
  core::RamTable takes its memory at open (ram_table.hpp's new-file comment: "open() takes
  the table's memory before the start sizes anything else"), and the expert tier's
  host_cache_keep correction goes (the field deleted from expert_tier.hpp's diff, the
  `a - s_.host_cache_keep` reading replaced in expert_tier.cpp's). Basalt is MIT
  (scratch/basalt/LICENSE), so the plan's credit rule is live for ported code - and
  nothing was ported (INFO-1).
- **Site 2.1 (setup's RAM question) - no gap, as argued.** qfn_ram_question
  (saguaro.py:1307-1331) is the expert-tier knob: top = held + full with
  held = QFN_RAM_HELD_GIB = 4.0 (:1299, :1314), the answer maps to
  --resident-budget-gib = answer - held (:1330's return), and the engine's resident
  headroom IS 4 GiB on that flag (generate.cpp:3610) - the report's parenthetical checks
  out. The setup writes no --ple-io by design at both sites (saguaro.py:10954-10962 and
  :11646-11653, each carrying the "PLAN-ple-disk-stalls item 1" comment and the keep_args
  that preserves a hand-set one - the report's :10955-10958/:11650-11653/:10958-10962
  resolve to these). The decision then counts the named tier exactly (expert_tier_want's
  first arm returns resident_budget), so every answer the question can write is bounded at
  start by the decision's arithmetic plus the what-fits clamp plus the plan's tier cut -
  and the plan's cut is the tier's alone (expert_source.cpp:4019-4030: only
  `budget_bytes = plan.tier.bytes` executes; the ple want is display there), so counting
  the table into the question's top would indeed only change what the answer means. The
  setup-side table counting the report names verifies: qwen4_fit.ram_holds
  (tools/qwen4_fit.py:554-563: spill + engram_gib + RAM_HEADROOM_GIB + kv_pinned_gib),
  the quant ladder's gate (:579-604), fit's engram line (:346-356), and the Flash-Next
  twin's row-cache want (tools/qfn_fit.py:215-260's host_ram_plan, PLE_ROW_CACHE_GIB at
  :73 = 1M rows x 90 B).
- **Site 2.2 (the Models page) - no gap, as argued.** fit_notes
  (serve/model_pull.py:163-227, Hy4-Flash / Inkling 2 Mini) and the page's qfn_fit
  (serve/model_pull.py:107-128, CYBER-FROST / Qwen3.8-Flash-Next - the catalog rows at
  :59-70) answer can-it-run; the setup-side qfn_fit.unsupported/comfortable
  (tools/qfn_fit.py:421-465) price the dense weights, the engine's buffers and the system
  (the RAM refusal line at :440-445 names dense_gib/RAM_BUFFER_GIB/RAM_SYSTEM_GIB), and
  the direct/SSD arm never refuses - "streaming experts from RAM and the SSD is the
  engine's point" is qfn_fit.unsupported's own words (:429). Qwen4-35B-A3B (the table's
  biggest owner) is not on the page's catalog: QUANTS (tools/maya_quants.py:155-177)
  carries glm/deepseek/minimax/hy4/ling only, catalog() adds the qfn and ik2 rows
  (serve/model_pull.py:59-78), and the notes merge reaches hy4/ik2 only
  (:57, :76) - the deepseek rows carry no fit check, as the report says. The other
  Engram regimes verify: Hy4's hash is file-backed and reclaimable (hy4_pack.hpp:192's
  engram() reads engram.bin through std::ifstream - see NIT-2 on the wording), DeepSeek's
  RAM mode is opt-in and Linux-only (src/ds4/ds4_model.cu:5491's SAGUARO_DS4_ENGRAM_RAM,
  src/ds4/ds4_engram_io.hpp:152's "Engram RAM mode requires Linux").
- **Site 2.3 (the server's pre-load check) - no gap in the total, the window recorded.**
  warn_tight_ram (serve/server.py:10791-10809, called at :11723 and :12258) counts
  arena_mib only (left = total - arena_mib, warn under 6 GiB at :10801-10802), written for
  issue #27's OOM kills (its docstring). arena_mib is the expert layout's total
  (generate.cpp:14726's value in the :14710 INFO format). The engine reports no PLE-table
  RAM figure anywhere - the INFO region (generate.cpp:14706-14745) carries no ple/table
  key (grep clean), and the table's only lines are the two fprintf statements at
  :5074-5076 and :7247-7249 (the report's :5075/:7248 resolve inside them - NIT-3). The
  report's bounding argument holds: the table is locked in RAM only when the decision found
  table + tier + K/V + the 4 GiB margin under MemAvailable (ple_auto.hpp:72-84), and a
  table that could not be locked is downgraded under the same sum
  (generate.cpp:7265-7286) - so the warning's silent window cannot hide an OOM the
  decision should have prevented. Porting the table into the warning would need a new
  engine INFO key (a protocol change) for an advisory; recording it as finding 3 rather
  than porting it is within the plan's "port only the gaps".

## Findings by severity

### NIT-1 - finding 2's row-cache figure is mis-unit'd (REPORT:166-168)

"the plan counts o.ple_row_cache's default 1M rows x 90 B = 88 MiB" - 2^20 rows x 90 B =
94,371,840 B = 90 MiB = 0.088 GiB (PLE_ROW_BYTES = 90 at ngram.hpp:49, the default
1 << 20 rows at generate.cpp:698, the same figure tools/qfn_fit.py:73 carries as
0.0879 GiB and the locked-branch review printed as "0.09 GiB"). The "88 MiB" reads as
0.088 GiB misread as MiB. The finding's substance is unaffected - the plan's line counts
the flag's cache while the decision's cache is the room's eighth (ple_auto.hpp:84-86),
display-only, safe by the decision's arithmetic, both halves verified at
generate.cpp:7216-7222/:7275 and :10263-10265.

### NIT-2 - "read from the mapped pack shards" overstates Hy4's Engram path (REPORT:109-111)

hy4_pack.hpp's engram() (:192-218) reads engram.bin through std::ifstream - a plain file
read, not a mapping, and engram.bin is its own file, not a shard. The header's :2 "each
shard mapped once" describes the TENSOR path (tensors.txt), which the sentence folds in.
The report's substantive point stands unchanged: the Engram bytes are file-backed, the
page cache's and reclaimable - not the locked-RAM regime the plan's fix is about - so
Hy4 owes nothing here either way.

### NIT-3 - citation drift, all resolving (the class the prior reviews recorded)

REPORT:40-41's ":10262-10265" (the ram_others.ple assignment is :10263-10265);
REPORT:41-42's ":7264-7284" (the gate block is :7265-7286); REPORT:123-124's
"generate.cpp:5075/:7248" (the fprintf statements start at :5074/:7247); REPORT:96's
"qfn_fit :107-131" (the function is serve/model_pull.py:107-128); REPORT:167-168's
":10264-10265" (same site as the first). Every citation resolves to the site it names;
none misleads. The same "a few lines off, both resolve" drift the ple-auto-oom2 and
hip-lowram reviews recorded as INFOs.

### INFO-1 - the no-NOTICE/no-CHANGELOG outcome is precedent-backed on both sides

The report cites ple-auto-hip-lowram for "no CHANGELOG line (no code changed)" - the
quote exists (b933c4ee2f's open questions) and that branch touched no NOTICE.md and no
CHANGELOG line either (its three commits 7fcefd954b/b933c4ee2f/83bbd8cb95 carry the test,
the report and the review only). The NOTICE side has an even closer precedent on this
same base: the batch-window-slots no-coupling audit (71196241f8, reviewed 99299d98a6
MERGE-WITH-NITS) - "No CHANGELOG line (nothing user-facing shipped), no NOTICE.md credit
(no basalt code re-implemented; MIT source credited in this body)" - the outcome the
review called "the no-code-audit precedents d6a57cf0d0 / abe591cbb". The plan's
"credit the source in NOTICE.md + the commit body" fires on re-implementing; nothing was
re-implemented, and the commit body does credit Basalt b583adde4 throughout (0036660daa's
body). Basalt is MIT (scratch/basalt/LICENSE), so had code moved, the credit would be
owed - it did not move.

### INFO-2 - tests: the plan names none and the coder ran none; this review re-ran the plan-relevant CPU module

The plan's test clause is a constraint ("CPU tests + compile checks only, no GPU runs"),
not a module name, and nothing changed, so the report's "no test module named, nothing
run" is the correct reading - and the baseline evidence it rests on holds: I rebuilt and
ran ple_auto_test.cpp (the CPU module for the audited decision logic) from the committed
tree at HEAD, CPU-only, CUDA_VISIBLE_DEVICES empty, nice -n 19, the binary under
scratch/review/: g++ -std=c++20 -Wall -Wextra -Werror -O2, zero warnings, rc 0, 50 checks
passed - the report's section 6 figure confirmed live (the test file is byte-identical to
a24010e991, git diff empty, so "50 at HEAD's ple-auto-oom2 state" and "50 at HEAD" are
the same fact; the 56 on the locked-double-count branch stands as recorded at
499bcfd35e). generate.cpp / expert_source.cpp full -fsyntax-only NOT run - both unchanged
and both include <cuda_runtime.h> whose toolkit lives outside the worktree (the line the
prior ple reviews and the CI's CPU-only blocks take); left to the manager. No GPU of any
kind was touched by this review: no CUDA/HIP binary, no engine, no nvidia-smi.

### INFO-3 - the CHANGELOG's duplicated 1.3.6 header is pre-existing at the base

CHANGELOG.md carries "### Saguaro 1.3.6 (unreleased)" twice (:22 with the vram-reserve
fix line, :26 empty) - and both headers exist at the base 39e2655b4f (git show
39e2655b4f:CHANGELOG.md verified), so this task did not create them and owes no fold.
Recorded because the next 1.3.6 line (ple-locked-double-count's, when the manager merges
it) will land in that neighbourhood and should fold into one header - the
ple-locked-double-count review already disclosed "the fold at the int-136 merge".

## Hygiene, boundary and the manager's list

- The diff is one file, one commit (0036660daa), single author (Ken Sanislo), zero
  trailers, no attribution lines, named-path; the REPORT was force-added past the shared
  info/exclude that names REPORT-*.md at its line 28 (git check-ignore --no-index reads
  the shared exclude through git's own mechanism - the house's disclosed precedent; the
  PLAN stays untracked + ignored at the exclude's line 27, the house way). No git add -A
  anywhere. scratch/basalt is gitignored and untracked (git ls-files scratch empty);
  the worktree was clean at start and is clean apart from this review's file.
- No paths outside the repo and no secrets in the diff or the report (grep for
  /data, /tmp, /opt, /home and secret-shaped strings over the report: clean; the report's
  only path-like references are in-worktree relative ones).
- Feature-OFF unchanged: trivially (no code). Locks/threads/stdout interleaving: moot
  (no code). The generated-file rule: moot and honoured (serve/qfn_engine.py untouched;
  in this tree it is its own source at :3 and no extractor exists - 3b064de7d9 deleted
  Strata's dead server).
- The GPU list for the manager: nothing new is owed from this branch (no code changed).
  The report's section 7 carries the baseline's list, restated so it stands alone, and it
  verifies as the carried list of the prior reviews: the CUDA/HIP builds and the binary
  with the full syntax check; the production shape's regression (the unlocked box still
  counts the table); the mlock-downgrade staging; the LOW-1 window on hardware (a named
  budget + ram/auto->ram + mlock OK on a ~23-30 GiB-available box must read 'all as
  asked' - rides with finding 1's merge of saguaro/q1-ple-locked-double-count); ctest in
  the tests-on tree; the auto-ram-vs-auto-direct exactness gate. None run here, none owed
  by this branch.
- The report's three open questions are dispositioned as designed: Q1 (the
  ple-locked-double-count merge order) is the manager's call on its own reviewed branch;
  Q2 (warn_tight_ram + the table) is recorded, not owed - the plan's "port only the gaps"
  does not reach an advisory warning the start's one total already bounds, and the fix
  shape the report sketches (an engine INFO key the warning subtracts) is a protocol
  change, correctly labelled as such; Q3 (the scratch/basalt clone) - gitignored, the
  manager may delete at leave.
- This review ran read-only in-worktree: the one execution is the INFO-2 CPU test rebuild
  under scratch/review/ (no GPU, no engine, no nvidia-smi, no model); no path outside the
  worktree read, listed or written; no sub-agents; no git stash. REVIEW-RESULT.md
  force-added past the shared info/exclude that names it at its line 42, the house way
  for the task's review; named-path commit of this file only, no attribution lines.