# FIX-REPORT - port-poly-draft-head (fixes for REVIEW-RESULT.md)

Per-finding disposition: what changed, where it is, and why. The review's verdict was FIX-FIRST on the card
script's fact parsing only - the engine port itself (the seven commits ec20e9978..1b1f50a99) is merge-ready
as it stands, re-verified independently by the review. Every finding below is addressed: two changed (H1 the
FIX-FIRST, N3 with it), two carried as the review's own dispositions direct (N1 keep + note, N2 disclosure
call-out). All fixes verified CPU-only; no GPU, no engine run, no nvidia-smi; everything inside the worktree
(relative paths only); named-path commits, no attribution lines. Commits on saguaro/q1-port-poly-draft-head
over the reviewed head aa1e3b7d5: 1662c22b7 the card script fix (H1 + N3), this report (dispositions).

## H1 (FIX-FIRST) - ab_head2.py's BDONE facts are read from a log that never holds them - FIXED (1662c22b7)

The tool read per-request facts as BDONE lines out of engine.log. Two independent reasons that could never
work, both re-verified here at the source before fixing: BDONE is a stdout protocol line (the engine prints it
with std::printf, generate.cpp:16055 and its batch-slot kin; serve spawns the engine with stdout=PIPE and
stderr -> the config's log, serve/qfn_engine.py:985-986; the pump consumes stdout in-process and mirrors only
ERR lines to the log, :1174-1177, while BT/BDONE/BRA/BRE route to the in-memory slot queues, :703/:1264-1269)
- and the tool's sequential one-at-a-time asks go on the solo GEN path anyway (serve/qfn_engine.py:2145-2146,
:2199-2200), which ends in DONE, never BDONE. Every real run raised "the engine logged 0 BDONE lines for 5
requests" and exited 1 before any measurement - the plan's per-class speed deliverable could not be produced.
Same bug class as port-maya-960's cycle-1 FIX-FIRST, fixed there at 674e59d06 by reading the engine's real
per-request stderr lines.

Changed (scratch/port-poly-draft-head/ab_head2.py, + run.sh's section-4 comment which described the same
premise): the parser now reads the engine's own per-request summary on its stderr - the line the log DOES
carry, one per solo request, in arrival order:

    saguaro serve: prompt P tokens = C reused + N read in R ms (PP tok/s), G generated in D ms (TG tok/s),
    drafts accepted X of Y, K checkpoints                      (generate.cpp:26495-26498)

It carries every fact the tool uses (generated, decode ms at %.0f, drafts accepted/offered; the finish was
never a log fact - it comes from the API reply via cardrun.answer_of, unchanged). Details worth naming:

- SERVE_RE follows serve/qfn_engine.py's own ENGINE_REQUEST (:415, the echo_requests reader's), extended with
  the drafts tail - the same line tools/qwen4/served_smoke.py:148 already reads ("drafts accepted X of Y").
  The moved-turn tail and the cancelled read ("N of M") are tolerated shapes the sequential asks never
  produce. INFO_RE / BDONE_RE / bdone_facts are gone; serve_facts returns the same dict keys as before, so
  tok_s() and the grading prints are untouched.
- The log stamps every line with a time by default (serve/logctx.py's StampedLog, SAGUARO_LOG_TIME on), so
  the regex searches instead of matching from the line start - the old ^BDONE anchor would have missed every
  stamped line even had the lines been there.
- NEW - the wait: the summary prints AFTER the reply's DONE line (generate.cpp:26241 vs :26495), so the last
  request's line can land in the log moments behind the last reply. run_variant now polls the engine log
  until all five summary lines are there (FACTS_WAIT_S = 60 s; served_smoke.py's drafting check waits 10 s
  for its line the same way), and the count check's error names the run's engine.log. The arrival-order
  assumption the BDONE parse leaned on is the same one the review's fix direction names; the sequential asks
  keep it exact.
- The happy path is unconditional: the only two return 1 between the DONE printf and the summary
  (generate.cpp:26305 the batch-admission MTP failure, :26461 the lazy_land ERR) are failure-only, and both
  fail the run loudly rather than miscount.

Verified (CPU-only, no GPU / engine / nvidia-smi): smoke_parsers.py rewritten to feed the parsers a FAITHFUL
engine log - the summary formatted by a helper mimicking C's %.0f/%.1f, with StampedLog stamps, the bind
lines, and the decoys that must NOT match: a BDONE-only log (the cycle-1 premise) yields zero facts, and the
INFO line, the "prompt chunk" planning lines (generate.cpp:10387-10399), the echo_requests restatement and
the ERR mirror are noise. Plus the repo's own golden lines (serve/test_server.py's EngineRequestLine, moved
tail included) parse to the expected figures; the cancelled-read and moved variants parse; head2_state's
on / refused / not-active and tok_s's arithmetic assertions carry over unchanged. Green. py_compile clean,
bash -n clean, --help wires through cardrun.parse_common. smoke_parsers.py stays untracked, the house pattern
the original commit set (scratch evidence untracked; run.sh and ab_head2.py committed).

Owed on the first real card run (unchanged from the review's item 3): confirm the tool's premise against a
REAL engine log - five "saguaro serve: prompt ... tokens = ..." lines per arm's engine.log under pair*/ -
before trusting any numbers. This fix is verified against the source's format strings and the repo's own
golden line, not a live log (no engine may run here); H1's bug class otherwise produces confident-looking
zero/empty output.

## N1 - the loader validation runs with the switch OFF - KEPT, noted for the merge (no code change)

The review's disposition: "Keep, and note it in the merge." Re-verified at the source: draft_vocab_raw
(mtp.cpp:302-333) now checks alignment, bounds and duplicates regardless of SAGUARO_MTP_HEAD2 - a faithful
port of upstream's load_draft_vocab_file (9fb8d0ce0) and a fix for a real UB (an out-of-range id was an
out-of-range gather). For well-formed files the path is byte-identical - the review cmp'd the shipped
data/draft_vocab_qwen4.bin against the extracted upstream file: 106,299 ids, max 248,319, no repeats, none
negative - so the switch-OFF experience is unchanged bar the malformed-file slice: a file with repeated ids
(previously accepted, a subset with repeated rows) or out-of-range ids (previously UB) now skips the subset
with a printed reason, and the head becomes the whole head. Strictly the plan's "behind a switch default OFF
if numerics change" (PLAN:3) does not cover this slice. MERGE NOTE: this validation rides along with the
merge even with the switch OFF; it is disclosed in REPORT-port-poly-draft-head.md sections 2 and 3 step 4.

## N2 - per-slot over-reservation of the shared copy - NOT changed (opt-in, safe direction); the per-slot multiplication is called out here

The review's disposition: disclosed in REPORT section 7 item 5, but "the per-slot multiplication is not
called out" - the cheap fix is the call-out, and it is here. Re-verified: bind_bytes adds the full copy +
scratch + guess per drafter when head2_env() (mtp.cpp:757-764), and generate.cpp:7177 / :7585 calls
bind_bytes once per --batch-mtp slot - but the copy is shared (mtp.cpp:906-908) and allocated once, in the
main drafter's bind (mtp.cpp:941-943; the slot drafters allocate only their scratch and guess array,
mtp.cpp:976-986). So N slots RESERVE N x (152 MiB + scratch + guess) while the device ALLOCATES 1 x copy +
N x (scratch + guess): the expert cache shrinks by up to (N-1) x ~152 MiB more than the device uses. Also,
when the copy packs, the subset bytes bind_bytes reserved (mtp.cpp:746-755) go unused - the subset build is
skipped (mtp.cpp:989) - the pre-existing over-reserve pattern, slightly amplified. Both slices are opt-in
(head2_env()), in the safe direction (over-reserve -> a smaller expert cache, never a bind overrun), and a
code fix would re-cut the VRAM sizing arithmetic of every --mtp config with the switch on - not a
review-fix-pass change. MERGE NOTE: on a --batch-mtp config with SAGUARO_MTP_HEAD2=1, expect the expert
cache to come up smaller than the 152 MiB line suggests; the guess quality is unaffected (the copy is shared
read-only).

## N3 - the INFO mtp= print never fires on a real log - FIXED with H1 (dropped, 1662c22b7)

The review: "cosmetic, part of H1's premise: fix together with H1 or drop." INFO is stdout too - the pump
parses it in-process at serve/qfn_engine.py:1011 and never mirrors it to the log - so the read could only
ever come up empty. Dropped: INFO_RE, the run_variant "mtp" key and the ", INFO mtp=" print suffix. The bind
line - stderr, mtp.cpp:963 (took) / :921-966 (refused) - stays the load-bearing activation fact, and
head2_state's parsing is unchanged (the review verified those lines DO land in the log).

## Observations - no action (non-blocking, verified by the review)

Carried as the review left them, one considered and deliberately left: the missing --mtp-draft-vocab file
skips the subset silently yet still refuses head2 with "the draft vocabulary subset ... names what the head
covers" (mtp.cpp:919, :932) - the stated reason misleads in that rare user-error case. Left: the review
classified it a non-blocking observation, and changing an engine message would need an engine rebuild and
re-verification outside a review-fix pass (the review's own gate list owns the engine's card runs). The
record_top2 dead path (mtp.cpp:726-742, needs the coupled sampler's refusal if SAGUARO_MTP_TOP2 is ever
wired), the DMTP + switch combination (mechanically sound, untested), the screening approximations being
upstream's design, and every other observation stand exactly as the review verified them.

## Tests

The plan names no test module to run (the review's Tests section agrees), so none was run; the change's only
test, mtp_head2_test, is a GPU test binary and was not run per the no-GPU rule. CPU-only verifications in
this pass: the rewritten smoke (green, above), py_compile on both scripts, bash -n on run.sh, --help through
cardrun.parse_common, and the source re-verification of every line this report and the fix cite (the summary
format at generate.cpp:26495-26498, the DONE ordering at :26241, the failure-only returns at :26305/:26461,
the bind lines at mtp.cpp:921-966/:963, the N1 validation at mtp.cpp:302-333, the N2 sites at
mtp.cpp:744-764/:906-908/:941-943/:976-986/:989 and generate.cpp:7177/:7585).

## GPU tests left to the manager (per host class)

The review's list stands, item 3 amended for the fix:

1. The builds not compiled here (REPORT sections 7.2-7.3): P40 sm_61 on a CUDA 12.x toolkit
   (tools/build.py ... --arch 61), RX 9070 XT gfx1201 (--backend hip), and the gfx906 compat build.
2. mtp_head2_test on T4 sm_75, P40 sm_61 and gfx1201 (exit 77 = no device, read as SKIP; 1 = FAIL;
   engines/qfn/CMakeLists.txt:2013 TIMEOUT 300) - via run.sh's exactness half or ctest.
3. The full A/B card run via scratch/port-poly-draft-head/run.sh on each applying class (T4, P40, gfx1201;
   Mac Metal NOT APPLICABLE - run.sh:57-61 says so and exits 0), grading POS/NEU/NEG into
   plans/q1/PORT-RESULTS.md - and on the FIRST real run, confirm the tool's premise against the real engine
   log (five "saguaro serve: prompt ... tokens = ..." summary lines per arm's engine.log under pair*/; a
   missing-line FAIL names the log) before trusting any numbers - H1's bug class produces confident-looking
   zero/empty output otherwise.
4. A live engine run with SAGUARO_MTP_HEAD2=1 on a real Qwen4 config: the bind line (mtp.cpp:963), guesses
   from the copy, and the --batch-mtp slot path (REPORT section 7 item 7: wired, not run).
5. Optional: the DMTP + switch combination (REPORT section 7 item 1) and the SAGUARO_MTP_TOP2 dead-path note
   (section 7 item 6) if TOP2 is ever wired.

## Boundary disclosures

No GPU run, no engine, no nvidia-smi (not even a query); nothing outside the worktree read, listed or
written (relative paths only; the one external path is the sanctioned house python,
/opt/llm/saguaro/.venv/bin/python, for the CPU-only smoke and py_compile); temp files and the commit-message
draft under scratch/ only; serve/qfn_engine.py and engines/qfn/serve/server.py untouched (the
generated-file rule is not engaged - the fix touches neither, and the engine's protocol is unchanged);
PLAN-port-poly-draft-head.md and REPORT-port-poly-draft-head.md stay uncommitted per the plan (REPORT's
N1/N2 disclosures are mirrored in the merge notes above); smoke_parsers.py stays untracked per the house
pattern; this file added with -f past the shared info/exclude that names it - the house way the sibling
reports use; named-path commits, no attribution lines; no sub-agents, no git stash, no pkill -f / pgrep -f.