# REPORT-port-start-total-ngram - the start's RAM total includes the n-gram table: audited against Basalt b583adde4, answer: nothing missing

The plan's question - "list anything the start's one total still misses (setup's RAM
question in saguaro.py, the Models page's fit check, the server's pre-load check)" -
answered by reading: **nothing missing.** The engine's start's one total already
includes the n-gram table for every config shape (the 1.3.5 fixes the plan names as
the baseline), and each of the three named sites excludes the table deliberately or
necessarily, with the engine's decision the start's one total and the safety net
behind all three. No code changed; no NOTICE credit and no CHANGELOG line are owed
(no product change - the ple-auto-hip-lowram precedent: "no CHANGELOG line (no code
changed)"). No test module is named by the plan and nothing was run; the CPU list for
the manager is unchanged from the baseline's (section 7).

Base: HEAD 39e2655b4f (1.3.6-dev), branch saguaro/q1-port-start-total-ngram.
Basalt read from a fresh clone at scratch/basalt (main 41f19c6da; the plan's
b583adde4 fetched with it) - the 1209 precedent, the clone inside the worktree.

## 1. The baseline: what our 1.3.5 fixes already do (the plan's comparison input)

Basalt b583adde4 ("load: the n-gram table in RAM is a part of the start's one
total") makes the table an item of the start's plan (LoadItem::part, "n-gram
table") and takes its memory at open (core::RamTable), so everything sized after
from the free RAM/VRAM already lacks it - and removes the expert tier's
host_cache_keep correction that the old order needed (b583adde4's
expert_tier.hpp/-diff: the correction struct and the `a - host_cache_keep`
reading gone).

Our tree reached the same place by the other road, and it is merged:

- **ple-auto-oom2** (24c2563b60 + b8fd4cb9e + 48af5a4a3 + a24010e991, merged via
  91a54d5ebd into 1.3.5; all ancestors of HEAD, verified): the `--ple-io auto`
  decision (engines/qfn/src/program/generate.cpp:7179-7290) counts the PLE table's
  own bytes (pf.table_bytes = rows x row_bytes, :7181-7182) beside the expert RAM
  the config will claim - expert_tier_want (engines/qfn/include/strata/core/
  expert_source.hpp:130-140) gives that figure for EVERY shape (named budget /
  what-fits clamp / the stock arena / mmap-experts' 0) - and beside the committed
  K/V, over MemAvailable less the plan's 4 GiB margin (ple_auto.hpp:59-92's
  decide: ram when table <= room = available - tier - kv - 4 GiB, else direct with
  the row cache sized from the room's eighth). The host-RAM plan counts the table's
  bytes when the table is IN RAM (generate.cpp:10262-10265: Mmap mode -> rows x
  row_bytes, else the row cache's flag bytes), and the mlock-downgrade gate is the
  tier + K/V + margin, not the margin alone (:7264-7284).
- **ple-locked-double-count** (4657095438 + a59ba53db2 + 966beff95a + 408fe50584,
  reviewed MERGE at 499bcfd35e): the plan counts the table ONLY when it is NOT
  locked - a locked table's pages are already excluded from the pin-time reading.
  **Not merged into this branch** (it rides on saguaro/q1-ple-locked-double-count,
  cut from ple-auto-oom2's tip f85d416c7; merge-base verified): HEAD's plan
  condition at generate.cpp:10263 still lacks the `!ple_table.locked()` flag. The
  effect is display-only (the plan's line over-commits on a locked-table box with
  room; the executed cut is the tier's alone) - the manager merges that branch, not
  this task.

So the start's one total - the decision + the plan - includes the n-gram table on
every shape (CUDA/HIP/Metal; the Metal window's arena counted since rc4/rc5,
CHANGELOG 1.3.5). Basalt's RamTable-takes-memory-at-open has no second order to
correct here: our decision counts the table explicitly and the table's open
(generate.cpp:4966-5020) precedes the decision, exactly as Basalt's loader order
now does.

## 2. The three named sites - what each still misses, and why nothing is owed

### 2.1 setup's RAM question in saguaro.py (qfn_ram_question) - misses the table BY DESIGN

- The question (saguaro.py:1307-1331) is the expert-tier knob: top = held (4 GiB,
  the engine's resident headroom) + full (the tier or the experts' GiB); the answer
  maps to --resident-budget-gib = answer - held. The table is not the tier.
- The setup deliberately writes no --ple-io (saguaro.py:10955-10958 and
  :11650-11653, PLAN-ple-disk-stalls item 1): "the engine's own default is auto,
  which chooses at start whether the table fits the RAM the install may use (ram)
  or not (direct with a row cache sized from the spare RAM)". A hand-set --ple-io
  in an old config is kept and said (:10958-10962). So the start's one total IS the
  engine's decision - with the live MemAvailable the setup cannot have - and every
  answer the question can write is adapted at start by the decision's arithmetic
  (section 1) and the what-fits clamp / plan's tier cut behind it. No answer the
  setup can give leads to an OOM the decision should have prevented; that was
  ple-auto-oom2's fix.
- The Qwen4 setup already counts the table where a setup-side number is shown or
  chosen: qwen4_fit.ram_holds (tools/qwen4_fit.py:554-562) judges a quant by
  spill + engram_gib + RAM_HEADROOM_GIB + the pinned K/V (the quant ladder's gate,
  :579-604), and qwen4_fit.fit reports engram_gib and says whether the table sits
  in the RAM left after the experts or is read from the SSD (tools/qwen4_fit.py:
  346-356). The Flash-Next side's host_ram_plan twin (tools/qfn_fit.py:215-260)
  counts the PLE ROW CACHE (PLE_ROW_CACHE_GIB, :73) - the table-not-in-RAM case -
  which is the case that matters for the setup's tier decision; the table-in-RAM
  case is the engine's live choice, and the plan's cuts are display-only there
  anyway (expert_source.cpp:4010-4030: only the tier's cut executes).
- Verdict: no gap. Counting the table into the question's top would change what the
  answer means (the mapping tier = answer - held would charge the table's bytes to
  the tier) for no safety gain - the safety is the decision's, and it is already
  complete.

### 2.2 the Models page's fit check - the table never changes a fit verdict

- The page's fit checks (serve/model_pull.py's fit_notes :163-227 for Hy4-Flash /
  Inkling 2 Mini, qfn_fit :107-131 for CYBER-FROST / Qwen3.8-Flash-Next) answer
  "can this PC run the model at all" - qfn_fit.unsupported/comfortable
  (tools/qfn_fit.py:421-465) price the dense weights, the engine's buffers and the
  system against VRAM/RAM. The PLE table is not in that arithmetic because it never
  refuses a run: the engine's direct mode reads the table from the SSD (ple_auto.hpp
  's direct arm; the SSD read is "the engine's point", qfn_fit.unsupported's own
  words), and its RAM cost exists only when the decision found the margin to hold
  it (section 1). A fit verdict that ignored the table is a verdict that cannot be
  wrong about running.
- Qwen4-35B-A3B - the table's biggest owner (10.73 GiB IQ4_NL) - is not on the
  page's download catalog (tools/maya_quants.py's QUANTS :155-177: glm/deepseek/
  minimax/hy4/ling + the qfn/ik2 rows added in catalog()); its fit lives in
  qwen4_fit (setup-side), which counts the table (section 2.1).
- The other n-gram tables in the tree are not the locked-RAM regime the plan's fix
  is about: Hy4's Engram hash is read from the mapped pack shards (src/hy4/
  hy4_pack.hpp:2, :192-218 - file-backed, the page cache's, reclaimable), and
  DeepSeek's Engram RAM mode is opt-in (SAGUARO_DS4_ENGRAM_RAM, src/ds4/
  ds4_model.cu:5491; Linux-only, src/ds4/ds4_engram_io.hpp:152). The deepseek rows
  carry no fit check at all (catalog() merges only notes.get for hy4/ik2).
- Verdict: no gap.

### 2.3 the server's pre-load check - warn_tight_ram counts the arena, and the table's RAM is bounded by the decision

- The server's one RAM check at start is warn_tight_ram (serve/server.py:10791-
  10809, called after the engine's INFO at :11723 and :12258): left = total -
  arena_mib, warn under 6 GiB. It was written for the maya engines' expert arena
  (issue #27's OOM kills) and counts the engine's arena_mib - for QFN, the expert
  layout's total (generate.cpp:14726) - not the PLE table. The engine reports no
  PLE-table RAM figure anywhere (no INFO key; the table's lines are fprintf lines
  at generate.cpp:5075/:7248), so there is nothing for the server to add today.
- The miss is bounded by the start's one total: the table is locked in RAM only
  when the decision found table + tier + K/V + the 4 GiB margin under MemAvailable
  (ple_auto.hpp:72-84), and a table that could not be locked is downgraded to
  direct under the same sum (generate.cpp:7264-7284). So in the window where
  warn_tight_ram's arena-only arithmetic would stay silent (its 6 GiB threshold
  vs the decision's 4 GiB margin, a locked table on a tight box), the engine has
  already kept the machine's RAM under the plan's margin - the OOM-kill case the
  warning exists for is the case the decision prevents. Porting the table into the
  warning would need a new engine INFO key (a log-protocol change to the engine's
  fragile one-line INFO printf) for an advisory warning whose dangerous case the
  start's one total already covers - not a gap in the total, and not owed here.
- Verdict: no gap in the start's one total; the warning's narrow window is recorded
  as a finding (section 5), not ported.

## 3. What changed

Nothing. The audit's answer is "nothing missing": the idea Basalt b583adde4 lands
(the n-gram table inside the start's one RAM total) is already in our tree's start's
one total - ple-auto-oom2, merged into 1.3.5 - and the three named sites each
exclude the table deliberately (2.1: the engine decides with live MemAvailable;
2.2: the table never refuses a run) or within the decision's bound (2.3).

## 4. Files

None but this report (force-added past the shared info/exclude's REPORT-*.md, the
house way). No code, no NOTICE.md, no CHANGELOG.md change - no product change to
credit or log. The Basalt clone under scratch/ is gitignored (scratch/ at
.gitignore:22) and stays for the manager's reading.

## 5. Findings (no port owed, recorded for the manager)

1. **ple-locked-double-count is unmerged here.** HEAD's host-RAM plan condition
   (generate.cpp:10263) lacks the `!ple_table.locked()` flag, so the plan's line
   double-counts a LOCKED table (display-only: the over-commit <= the table's want,
   absorbed; the executed tier cut cannot fire on an unchanged machine - the
   ple-auto-oom2 review's LOW-1, fixed and verified on
   saguaro/q1-ple-locked-double-count, review 499bcfd35e MERGE). The plan names it
   in the baseline, so it is listed as a baseline member that rides a branch, not
   this task's.
2. **The plan's ple want counts the flag's row cache, not the decision's.** After
   an auto-direct reopen the table's cache is the decision's ch.row_cache (the
   room's eighth, ple_auto.hpp:84-86), while the plan counts o.ple_row_cache's
   default 1M rows x 90 B = 88 MiB (generate.cpp:10264-10265). Display-only, and
   safe by construction: the decision's arithmetic keeps cache + tier + K/V +
   margin under available whatever the plan's line says.
3. **warn_tight_ram's arena-only arithmetic** (section 2.3): the locked-table
   window between the decision's 4 GiB margin and the warning's 6 GiB threshold
   stays silent. Bounded by the decision; a fix would need an engine INFO key. If
   the manager ever wants it, the shape is: the engine says the table's RAM in the
   INFO line, warn_tight_ram subtracts it - a protocol change, not an accounting
   gap in the start's one total.

## 6. Tests run and their results

None. The plan names no test module ("Run ONLY the test modules the plan names" -
there are none), and nothing changed, so there was nothing to test. The baseline's
CPU evidence stands as recorded where it was made: ple_auto_test 50 checks passed
at HEAD's ple-auto-oom2 state (a24010e991; -std=c++20 -Wall -Wextra -Werror -O2,
zero warnings) and 56 on the ple-locked-double-count branch (499bcfd35e's re-run).
No GPU of any kind was touched: no CUDA/HIP binary, no engine, no nvidia-smi load.

## 7. GPU list for the manager (unchanged from the baseline's)

This task changed nothing, so nothing new needs a card. The baseline's carried
list, restated so this report stands alone: the CUDA/HIP builds and the binary with
the full syntax check; the production shape's regression (the unlocked box still
counts the table); the mlock-downgrade staging; the LOW-1 window on hardware (a
named budget + ram/auto->ram + mlock OK on a ~23-30 GiB-available box must read
'all as asked' - this rides with finding 1's merge); ctest in the tests-on tree and
the auto-ram-vs-auto-direct exactness gate.

## 8. Open questions

1. Whether the manager merges ple-locked-double-count before or with the next
   release cut (finding 1) - it is reviewed MERGE and waits on its own branch.
2. warn_tight_ram + the table (finding 3): left as a recorded option, not a task -
   it needs an engine INFO key and the plan's own text ("port only the gaps") does
   not reach an advisory warning the start's one total already bounds.
3. The Basalt clone at scratch/basalt is kept for re-reading (the plan's commit
   b583adde4 and its parents); it is gitignored and can be deleted at the manager's
   leave.