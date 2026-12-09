# REVIEW-RESULT-ple-auto-oom2

MERGE-WITH-NITS

The 1.3.5 blocker's second round is fixed correctly and plan-completely over e0806cf3a..HEAD (the six commits:
steps 1-4, the CHANGELOG, the REPORT). The brief's ec20e9978..HEAD range additionally carries the fast-forward
onto the plan's base, ple-auto-oom's already-reviewed-and-merged work (2237f927f, reviewed at 32457ca2f) and
the rc2 release commit - the same convention the previous review recorded; this review's scope is the task's own
five commits plus its report. One LOW finding (step 2's plan double-counts a LOCKED table - a misleading startup
line on a healthy shape, no executed behaviour change on an unchanged machine); four INFOs, nothing owed. The
plan's five steps and its NOTE are all answered; every report citation resolves; the plan-named CPU module was
rebuilt and run from the committed tree (50 checks, rc 0, zero warnings) and the scratch repro reproduces the
rc2 log's numbers. No GPU of any kind was run here.

## Scope of the diff

- ec20e9978..HEAD = 354 commits: the fast-forward onto the plan's base, ple-auto-oom's d3ad433d8..598f4fcb5
  (merged, reviewed), the rc2 release (e0806cf3a), then this task's 24c2563b6..b3e26489c.
- This task's work (e0806cf3a..HEAD), 5 files: engines/qfn/include/strata/core/expert_source.hpp (+27),
  engines/qfn/src/program/generate.cpp (+79/-32 across three commits), engines/qfn/src/core/ple_auto_test.cpp
  (+108), CHANGELOG.md (one line, the 1.3.5 fix line amended), REPORT-ple-auto-oom2.md (force-added past the
  shared exclude, the house way). serve/qfn_engine.py is untouched by this task (and the generator rule is moot
  in this tree anyway: 3b064de7d deleted engines/qfn/serve and tools/saguaro/extract_qfn_engine.py; the file's
  own header, serve/qfn_engine.py:3, says "This file is the source: edit it directly").

## What was verified (file:line)

### Step 1 (24c2563b6) - expert_tier_want, the decision counts the expert RAM of EVERY shape

- The one function: expert_source.hpp:130-140. Shapes: named budget (N, the cap applied above the decision at
  generate.cpp:7131-7168 before the call); resident mode on auto -> clamp_resident_budget(~0, ...) - the SAME
  clamp and the SAME sentinel as FileExpertSource's what-fits path (kResidentWhatFits == ~0ull,
  expert_source.hpp:804; the pin-time clamp at expert_source.cpp:4034); the stock shape (no resident, no
  --mmap-experts) -> the arena's total + max_blob - the same figure ArenaExpertSource::open's #633 check uses
  (expert_source.cpp:6403, 6479: need = want + blob); --mmap-experts without a budget -> 0; unloaded layout /
  no experts -> 0 (the expert_bytes > 0 guard, expert_source.hpp:136).
- Call site: generate.cpp:7203-7206. Argument order and types match the signature (resident_cpu_experts,
  resident_budget, mmap_experts, expert_bytes=expert_layout().total, max_blob, physical=hm.available,
  commit=hm.commit, headroom=o.resident_headroom - uint64_t throughout, expert_layout.hpp:32-33).
- The layout IS loaded at the decision: expert_layout_load at generate.cpp:4355 (main exits on failure), the
  decision at :7179. The arena opens later (:7496) - the claim is computed before the decision, as the plan asks.
- The flag shapes cannot diverge: --resident-budget-gib requires N > 0 and sets resident_cpu_experts +
  mmap_experts at parse (generate.cpp:3605-3610), so the budget>0 branch is consistent; a lone
  --resident-cpu-experts is refused without --mmap-experts + profile (:3893-3896), so resident-mode-on implies
  the FileExpertSource path; --resident-experts sets mmap_experts + the 4 GiB headroom (:3595-3604).
- Behaviour unchanged where it should be: named budget -> the same capped budget as the old pf.tier =
  o.resident_budget (the cap block runs above both); resident-auto -> the same clamp on the same reading
  (available_memory_bytes wraps host_available_memory, expert_source.cpp:496-503; on Linux commit = ~0, so
  min(available, commit) = available either way); !hm_ok -> 0 under the new code too (clamp with available 0
  returns 0, expert_source.hpp:107-113 - the old hm_ok guard is not needed); --mmap-experts-no-budget -> 0;
  ple_auto.hpp's decide is untouched (not in the diff), so the decision line's format stands and only the tier
  figure changes. The block is gated on o.ple_io == "auto" && ple_table.is_open() (generate.cpp:7179): an
  explicit --ple-io never reaches it.
- The report's finding (nothing turns the resident tier on; the stock config takes the ARENA) checks out: the
  resident mode is set by the command line only (generate.cpp:3594-3615, no engine path / env / default reads
  it); the expert source is chosen by o.mmap_experts (:7286) and the else branch is the arena (:7388-7504);
  the server's start line for the stock shape is experts_loading_words' default branch (serve/qfn_engine.py:640,
  cited correctly). The plan's FileExpertSource attribution is the production config's shape (that config's
  --resident-budget-gib 8 sets the resident mode at parse); the report says so (open question 2).

### Step 2 (b8fd4cb9e) - the host-RAM plan counts the PLE table when the table is in RAM

- generate.cpp:10246-10248: Mmap mode -> rows() x row_bytes() (the table's own bytes; PleTable::rows/mode/
  row_bytes at ngram.cpp:475-490, the whole table's rows, the format's row bytes); Direct or closed -> the old
  formula byte-for-byte (o.ple_row_cache x PLE_ROW_BYTES). is_open() short-circuits before mode(). The block is
  inside the --mmap-experts/resident branch, and the plan is made only for a named budget (!what_fits,
  expert_source.cpp:4019-4030); the #467 what-fits retry passes no others (:10263-10264) - unchanged, as the
  report says.
- The sum the plan asks of: ram mode carries no row cache (row_cache_rows() is 0 in Mmap mode, ngram.hpp:212-214,
  cited correctly), so counting the table is the right want there; the decision (step 1) already keeps
  table + tier + K/V + margin under available, so on an unchanged machine the plan fits and no cut is made.
- LOW-1 below: the locked-table shape double-counts (the pin-time reading already excludes mlocked pages).

### Step 3 (48af5a4a3) - the mlock downgrade's gate

- generate.cpp:7260-7284. The gate is now left < sat_add(sat_add(pf.tier, pf.kv), kReserveBytes)
  (:7264-7266) instead of the margin alone. need >= kReserveBytes always, so the new gate is a SUPERSET of the
  old one: every old firing still fires; the extra firings are exactly the shape that died (the decision counted
  the tier beside the table, `left` read high because the table's file-backed pages are still counted, the arena
  then doomed). The rc2 figures reproduce: left 19.3 < 18.25 + 4 = 22.25 fires; the old gate (19.3 < 4) missed
  (pinned in the test at ple_auto_test.cpp:319-324 and reproduced in scratch/ple_repro.cpp - both run here).
- The downgrade path is unchanged where it should be: only inside the auto gate (:7179) - an explicit --ple-io
  never reaches it; the provisional open under auto is Direct, so ch.ram always reopens (:7213, :7233-7245);
  the reopen goes through the same rebuild lambda with the mode flipped (:7271); down_cache honours
  --ple-row-cache-explicit like want_cache (:7269-7270); pf.available = left makes decide's room 0 (left < need
  => room 0), so the reopen is direct at the rule's cache. The stale comment's claim is gone, as the report says.
- With tier 0 and kv 0 the gate is the old one exactly; with committed K/V > 0 it is slightly stricter (see
  INFO-1). No new env read, no new lock, no thread: still main()'s single-threaded init, stderr only.

### Step 4 (a24010e99) - the CPU test

- ple_auto_test.cpp: +18 checks (32 standing unchanged - the diff is additions only; the file's missing trailing
  newline is pre-existing). Rebuilt at HEAD with the report's command (g++ 14.2.0, -std=c++20 -Wall -Wextra
  -Werror -O2 -I engines/qfn/include): zero warnings, rc 0; run: 50 checks passed, rc 0. The plan's step 4 is
  covered: the 31.25 GiB / 20 GiB host with THIS config's knobs (no resident flag, no --mmap-experts) chooses
  direct with the arena's 18.25 GiB in the line (:283-287); a 4 GiB arena keeps ram (:296-301); a 251 GiB host
  keeps ram (:304-312); the sum check pinned on both sides (:292-298); expert_tier_want's five shapes pinned
  (:261-272); the downgrade's gate pinned on the rc2 figures (:319-324); the plan's side pinned through
  plan_host_ram (:329-342). --expert-cache auto indeed does not enter the decision's arithmetic (the decision
  block reads no expert-cache option; the VRAM sizing is later, :7984+).
- The test drives the pure pieces (the same function and the same decide the engine calls); generate.cpp's
  main()-level wiring is not executable without the model and the card - the report says so (the module header,
  ple_auto_test.cpp:1-3), and this review read the wiring against the signature instead (above).

### Step 5 - the standalone repro

- scratch/ple_repro.cpp (git-ignored, .gitignore:22) compiled and run here: (a) tier 0 -> "15.30 GiB of room ...
  : ram" - the log's line modulo the 0.01 (the report's open question 7 covers it); (b) the arena counted ->
  direct for every expert total swept (14-22 GiB); (c) the old gate MISSED at left 19.30, the new one fires.
  The report's claims reproduce exactly.

### CHANGELOG (2d1925cd0)

- One line changed (the diff is 1+/1-), the ple-auto-oom "Fixed: --ple-io auto OOM" line under
  "### Saguaro 1.3.5 (release candidate rc2, 2026-12-09)" (CHANGELOG.md:22, the line at :38) - amended as the
  plan asks, the feature line and the rest untouched.

### The plan's NOTE

- Answered: nothing turns the tier on (above); the setup answer (open question 3) resolves - write_config_qwen4
  writes --resident-budget-gib only when the RAM question's answer is below the top (saguaro.py:11553-11555:
  `if rb[0] is not None`), qfn_ram_question at saguaro.py:1307-1331, QFN_RAM_HELD_GIB = 4.0 (saguaro.py:1299,
  the "12 - the 4 GiB held = 8" arithmetic), ASK_RAM_MAX_GIB = 64 (tools/ram_budget.py:11). The stock config's
  missing flag means a top answer, a small spill or a hand-written config - the configs are not in the worktree,
  as the report says. "Should the setup write a tier for such a PC" is dispositioned as a product decision,
  flagged not done - right call for this plan's scope.

### Hygiene

- Six commits (24c2563b6, b8fd4cb9e, 48af5a4a3, a24010e99, 2d1925cd0, b3e26489c), single author, zero trailers
  (no Co-Authored-By / Claude-Session / Assisted-by), each naming only its paths (step 1's two files are one
  commit, as the report describes); no git add -A. PLAN-ple-auto-oom2.md uncommitted (the shared exclude names
  it, git check-ignore confirmed); the REPORT force-added past the shared exclude that names REPORT-*.md (the
  house way); scratch/ git-ignored and holds the per-step patches, the repro and the test binary + output, as
  the report's hygiene section says. The working tree is clean at b3e26489c.
- No paths outside the repo and no secrets in the diff (scanned); the report names the logs it quotes as not
  in the worktree (paul-rc2-server.log, paul-beta-config.json - the previous report noted the same for rc1's).
- No locks/threads/stdout concerns: every changed line is in main()'s init before any thread starts; the new
  lines are stderr fprintfs in the existing sequence; nothing in serve/ or tools/ parses the changed downgrade
  line (grepped), and ple_auto.hpp's decision-line format is unchanged.

## Findings by severity

### LOW-1 - step 2's plan double-counts a LOCKED table: a misleading "over-committed" line on a healthy shape

- Where: generate.cpp:10246-10248 (the Mmap branch now passes the table's bytes as the plan's ple want) against
  expert_source.cpp:4006 (the plan's available is re-read at pin time via available_memory_bytes ->
  host_available_memory) and ngram.cpp:410 (ram mode mlocks the mapping; mlocked pages are unevictable, so
  MemAvailable already excludes them).
- Mechanism: with the table LOCKED in RAM (auto chose ram, mlock succeeded - or an explicit --ple-io ram) and a
  named budget, the pin-time reading has already paid for the table, and w.ple asks for it again. On a machine
  whose available at the decision falls in [tier + table + K/V + margin, tier + 2 x table + margin) - e.g. a
  ~23-30 GiB-available box, --resident-budget-gib 8, the 10.73 GiB table, ram chosen - the plan computes an
  overage of up to table - K/V and prints "over-committed ... cut ... the PLE row cache: 10.73 -> X GiB" on a
  machine that has room and cuts nothing (in Mmap mode there is no row cache; the plan's ple cut is display-only
  - expert_source.cpp:4030 carries out the tier's cut alone). The old code printed the correct "all as asked"
  line in that window (its ~90 MB row-cache want in Mmap mode was near-zero and the table was already paid for).
- Bounded: on an unchanged machine the executed tier cut CANNOT fire - the overage is at most the table's want
  (over = tier + table - available' + margin <= table - K/V, from the decision's own guarantee available >=
  tier + table + K/V + margin), and the plan cuts pinned, conversation and ple before the tier
  (host_ram_plan.hpp:123-126), so the ple want absorbs it all. The K/V and pinned/conversation wants only shift
  the absorbed amount, not the order. A machine that DEGRADES between the decision and the pin can push the
  overage past the table's want and cut the tier (executed) - a defensible direction (the box is tighter than
  the decision saw; the pressure ladder is the backstop), but the "PLE row cache gives way" the line claims did
  not happen - the tier gave.
- The new accounting is correct and NECESSARY for the shape that died: the UNLOCKED Mmap table (mlock failed,
  no downgrade - the rc2 shape) has its file-backed pages still counted in MemAvailable, so the plan must
  subtract the table explicitly; there the old code under-counted (the table absent, the row cache near-zero).
  Direct mode is byte-identical. So the fix lands on the right shape and the regression is a wrong log line on
  the healthy one - no OOM risk, no executed behaviour change on an unchanged machine, nothing in serve/ or
  tools/ reads the line.
- Suggested direction (not done - review is read-only): pass the table's bytes only when the table is in Mmap
  mode AND not locked (the committed bytes are already out of the reading then); or subtract the locked table's
  bytes from the want. The test's plan pin (ple_auto_test.cpp:329-342) passes available = 20 GiB as if the table
  were not committed - it models the unlocked shape; a locked-shape pin would catch the double-count.

### INFO-1 - the report's step 3 wording and two stale line refs

- "With the tier at 0 ... the gate degenerates to the old one, byte-for-byte the same decision" (REPORT step 3)
  holds only when pf.kv == 0: need includes pf.kv (generate.cpp:7264-7266), so with committed K/V the gate is
  slightly stricter than the old margin-alone one (need = K/V + margin). The direction is safe (a cache gives
  way when the committed K/V and the margin must be left beside it); pf.kv read 0.00 on Paul's box, so the
  wording is true for the evidence's shapes.
- The report's refs "generate.cpp:7278" (the expert source's choice) and "7380-7516" (the arena) are 8 lines
  stale - computed before step 3's +8-line edit shifted them: the mmap branch is at :7286 and the arena opens at
  :7496 now. Every other citation resolves exactly (generate.cpp:3594-3615, expert_source.cpp:6471-6500,
  ngram.hpp:212-214, serve/qfn_engine.py:640, the saguaro.py and ram_budget.py refs above).

### INFO-2 - SAGUARO_ARENA_MMAP=1 over-counts (conservative), like --shared-expert-arena

- expert_tier_want (expert_source.hpp:136) counts the arena's full claim even when SAGUARO_ARENA_MMAP=1 maps
  experts.bin read-only instead of loading an anonymous arena (expert_source.cpp:6439-6468 - the page cache, not
  anonymous RAM, is the claim there). The decision then counts RAM the engine will not take -> direct where ram
  might fit. Bounded, rare env knob, conservative direction; the same class as the report's open question 5
  (--shared-expert-arena, also conservative - the #633 check does not check the shared file either,
  expert_source.cpp:6477-6478). Noted, nothing owed.

### INFO-3 - the plan line's label in Mmap mode

- host_ram_plan.hpp is untouched (correctly - the plan's order and arithmetic stand), but its line and cut
  entries say "the PLE row cache" (host_ram_plan.hpp:101, 125, 136) where the want is now the TABLE's bytes in
  Mmap mode. Cosmetic misnomer on the printed line; the table is the PLE consumer's RAM there, as the report
  says. Fold into a LOW-1 follow-up if one is made.

### INFO-4 - the residual arena risk (disclosed, not a code defect)

- The arena still loads every expert when available < its need - it warns, it does not force (expert_source.cpp:
  6492-6499, recommend-not-force). On Paul's 31 GiB box with the stock config the arena (~18-20 GiB for this
  quant) is over-committed by construction against ~19.3 GiB available EVEN with PLE direct: the fix makes the
  PLE decision correct for the shape, but whether the box survives the arena alone is the card run's answer
  (the report's open question 1 and manager list item 2 say exactly this; the plan's scope is the decision).
  Carried to the manager's list below.

## Tests run here (CPU only, the plan's module, one at a time; no GPU of any kind)

- ple_auto_test (engines/qfn/src/core/ple_auto_test.cpp), rebuilt fresh at HEAD b3e26489c with
  `g++ -std=c++20 -Wall -Wextra -Werror -O2 -I engines/qfn/include` (g++ 14.2.0): zero warnings, build rc 0;
  run rc 0, **50 checks passed** (32 standing + 18 new), the new decisions printed with the report's figures
  (the 31.25 GiB stock shape direct with "18.25 GiB expert tier" in the line, the 4 GiB arena ram, the 251 GiB
  ram, the ple-auto-oom figures unchanged). Binary and output under scratch/ (git-ignored).
- scratch/ple_repro.cpp compiled and run: the three claims reproduce (the bug's ram line, direct for every
  swept arena, the old gate MISSED / the new one fires).
- generate.cpp and expert_source.cpp were NOT re-syntax-checked here: the CUDA toolkit is outside the worktree
  and this review stays inside it; the report claims -fsyntax-only clean at every committed step, and the new
  header compiles clean under -Werror through the test's translation unit (which includes expert_source.hpp).
  The full builds are the manager's (list item 1).

## The manager's list (GPU / card work - left undone here, the report's list carried)

1. The full CUDA and HIP builds of the engine and the binary (only -fsyntax-only was claimed; nvcc never run).
2. Paul's 31 GiB box with the STOCK beta config (the release gate's served smoke + the mangonel/mortar smoke,
   the plan's card check): the --ple-io auto line must now read direct with the ARENA's real total + max_blob;
   no mlock failure to downgrade; no OOM - and watch whether the box survives the arena ALONE (the #633 line
   warns-not-forces; INFO-4).
3. The mlock-downgrade staging on a card box: force the lock to fail (a low RLIMIT_MEMLOCK or a full box) with
   a config whose decision is ram; confirm the new gate fires ("under the X GiB the expert tier and the plan's
   margin need") and the table reopens direct; and the tier-0 no-fire case (the table stays).
4. The production shape's regression (Paul's --resident-budget-gib 8 config, or any named tier): the decision
   line still counts the named budget and chooses direct on the 31 GiB box; the host-RAM plan line still prints
   (direct shape: the row cache's want, unchanged). Also watch the LOW-1 window on hardware: a named budget +
   auto -> ram + mlock OK on a ~23-30 GiB-available box may print an over-committed plan line though the machine
   has room (the tier's executed cut cannot fire on an unchanged machine).
5. A big box (the 251 GiB shape): the stock knobs still choose ram on hardware (the test pins the rule; the
   card run pins the engine's reading).
6. ple_auto_test in the tests-on tree (ctest), and the auto-ram-vs-auto-direct exactness gate (the same tokens
   in both modes - the mode code is untouched here).

## Disposition

The fix is correct, plan-complete, tested and honest about its limits; the ONE real finding (LOW-1) is a
misleading startup line on a healthy shape with no executed effect on an unchanged machine - it does not block
the release and is flagged for a follow-up (or for the manager's card run to confirm the window). MERGE-WITH-NITS.