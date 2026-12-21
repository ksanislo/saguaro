# REPORT-gl1-7-harness.md - the GL1.7 card harness rows: what was built, what was run, what is owed

Job: PLAN-gl1-7-harness.md (the GL1.7 row of ref/PLAN-glimmer.md), base saguaro/q1-int-gl0a
(b8ef817d3), branch saguaro/q1-gl1-7-harness, run 2026-12-20, unattended, CPU only - no card, no
engine, no GPU program, no nvidia-smi; serve/qfn_engine.py untouched.  The job is "written,
unit-tested on canned outputs, not run (no card)": the rows below are the manager's card work's
plan and machinery; the real figures are the manager's over the seams each row names.

Commits on the local branch (the manager pushes): 08696e146 (step 1, the rows), eb8ab007a (step 2,
the load-based parity script), 8e8f7fc7b (the one-line import cleanup step 2 left out), and this
report.

## 1. What was built

**The rows (step 1 - tools/glimmer/card_rows.py + card_rows_run.py).**  The GL1.7 row's list, as
data + machinery in the house's card-batch contract (GL0.9's card_batch.py pattern: the rows MEASURE,
they do not decide; a row whose seam is not built is SKIP, never an abort - D-005's shape; one JSON
result table, per row {row, host, gate, status, figure, bar, note, fake}).  The bars are the gates'
own, called and never copied: g2.py's pass_rule (KL <= max(1.5 x the same-session base-vs-base
floor, 1e-3 nats)), g3.py's PERF-1 tolerance (5 %), g4.py's pass_rule (a step's exit code is its
verdict, 77 = SKIP).  62 rows across the plan's three hosts - the Mac is NOT a row here (its Glimmer
work is metal-unify's, Q12):

- **G2 - the KL matrix** (section 7's gates + Q3/Q4/Q5): every offered file x both K/V formats
  (INT4 g32 as trained the default, INT8 the setting - Q3) x both activation paths (q8_1 the
  bring-up base, the trained per-token INT8 the per-arch default where G2 holds - Q4) at the 2K /
  32K / 120K prompts, against the saved llama.cpp CPU reference (the same Meta Q4_K file, FP16 K/V,
  F32 logits saved once).  mangonel carries the ggml-org Q8_0 option too (Q5); mortar and Paul
  carry Meta's Q4_K.  The llama.cpp #35154 q4_1-global / F16-SWA comparison arm is named in every
  KL row's bar while the PR is open.  The per-arch activation default is chosen FROM these rows (Q4:
  the result goes into tuning/glimmer.toml).
- **G2 - the needle rows** (section 7: "Beyond 128K: needle retrieval at 256K and 1M (Basalt's
  method), for both K/V formats"): mangonel 256K + 1M x both formats, mortar 256K only (its 1M is
  out of fit - one conversation up to ~360K, Q8/section 6), Paul 256K + 1M (the 1M is the
  one-conversation case, loud on the context bar, Q11).  The tool's thinking-off kwarg is Qwen4's
  spelling; Glimmer's ATEM has no "off" (Q13: off = low) - the rows name the mapping as owed.
- **G3 - the PERF-3 rows per host and layout**: mangonel TP4 / TP2 x 2 stages / one pair TP2 in the
  same round (Q6, GR11) + the ggml-org Q8_0 option (Q5); mortar Q8's (a) vs (b) (Q8 - the faster
  becomes the default); Paul's single card + drafter (idle-only, Q11).  Every row carries the full
  PERF-3 arm list (decode 1/2/4, 8K/32K reads, TTFT under load, decode during a 65K read, resume,
  edits; ARCH 15.1's read-beside / lone-chat extensions named in the notes).  The first rows become
  the family's floors (D-011); the section-3 speed estimates ride as context, never graded; the arms
  today's tools do not measure (g3.py's COVERAGE) are reported, not passed.
- **G4**: 1M smoke (mangonel + Paul; mortar excluded - out of fit), pictures on the GPU (the loan
  counted in the guarantee, D-031; R1's park-K/V-then-encode order) AND on the CPU (mortar's
  default, Q9; Paul's at a 1M conversation), video (2 fps, <= 600 frames, 256 tokens a frame), and
  DFlash-2 drafting (draft-on = draft-off where the window is exact; the acceptance rate recorded;
  under TP, GR6's #28777 class).
- **GM**: VER-4's steps per host (200K + max_context + restores + two long at once + the impossible
  config rejected + the 1M saved-file restore; the reconcile within 64 MiB a card / 256 MiB host),
  on tools/release_gate.py's MODEL_STEPS once P0 item 3 wires them (run.py's PENDING_WHY names it).
- **LOAD**: NEW-MODEL-CHECKLIST section 1 on mangonel + mortar (the plan's two hosts), clock-locked
  - the seven steps of load_parity.py below, the time-to-correct-answer RECORDED, never judged
  (Q17), the same runs feeding Q13's high-vs-xhigh call.
- **The budgets pin the plan's card-time bands** (section 7): mangonel's G2+needle+G3 round 4.5 h
  (the plan's 4-6 h), mortar's (a)/(b)+encode round 2.1 h (the plan's 2-3 h), Paul's core 2 h, and
  19.4 h across the three hosts (the plan's ~15-24 h total).  G4/GM/LOAD ride beyond the named
  rounds; the 1M read rows' wall time is the read itself (section 3's estimates), the manager's
  call whether one rides a round.

The entry (card_rows_run.py): `--host mangonel|mortar|paul --gate G2|G3|G4|GM|LOAD|ALL --plan
--out`; the dry run writes the result table under scratch/gl1-7/ with the fake backend's figures,
every result marked fake (card_batch.py's contract).  The fake backend carries one scripted FAIL
per gate per host's rows (the KL row meta_q4_k/int8/int8 on every host, the 1M needle's int8,
mortar's q8b arm, the video step) so the dry run exercises both sides of the grading.

**The load-based parity script (step 2 - tools/glimmer/load_parity.py).**  The plan's "the
load-based parity test script": the checklist's workload against a server that is ALREADY UP (the
cardrun test-copy shape - the script never starts a server, runs a GPU program or touches a card),
over fully injectable seams (ask / sample_busy / now / restart / filler).  The seven steps (the
names pinned against card_rows.py's LOAD rows - one name across the harness, test_load_parity
pins it):

1. load_4conv_decode - mangonel's 4 conversations at ~30K/100K/250K, mortar within its
   one-conversation fit (the plan's Q8 clause); the solo decode tok/s baseline for step 2.
2. load_read_beside - the 64K+ read under a decoder; the decoder's share of its solo speed
   recorded, the step FAILED below the checklist's 50 % (section 2's rule).
3. load_picture_beside - a picture during decode on BOTH encode paths (GPU and CPU - Q9/R1); the
   path taken is the server's own report (R1's order is the server's).
4. load_displaced_back - slots + 1 conversations, the displaced ones brought back; the park /
   restore evidence lines from the engine's log.
5. load_reload_saved - the restart the script does not own: SKIP 77 without --restart-cmd (the
   manager restarts the test copy by hand and re-runs the step).
6. load_10min_figures - tokens a minute + per-card busy % (the dmon parse) + the idle-stretch rule
   (the checklist's "any stretch where every card and the bus sit at 0" - a stretch of >= 5
   consecutive samples fails the run).
7. load_tta_record - the time to a correct answer against production Qwen4 (thinking on, 128K cap)
   RECORDED, never judged (Q17); --tta-url names the production server.

The verdict: g4.pass_rule's step rule (called, never copied) + the stretch rule; a failed step
cascades SKIPs to the steps after it (D-005's shape).  The dmon parser reads the SM/MEM columns BY
THE HEADER with a fixed fallback (the real column order is not verifiable on this box - no
nvidia-smi - and --busy-cmd names mortar's own utilisation read).  Modes: --plan (the step table +
the host's shape), the real run (--url; the manager's), --steps-json (judge a recorded run).

**The "as NemoChonk's nc-n1-8-harness" note.**  Corrected by the fix run (REVIEW-RESULT.md's F2):
the sibling job EXISTS.  This paragraph originally claimed the branch saguaro/q1-nc-n1-8-harness
was at c6823bbd2 (the int-nc0 tip) with no nc-n1-8 commit anywhere in the history; that was true
only before the harness landed on it and was never re-verified - the review caught it false at
HEAD.  At the correction the branch carries the nc-n1-8 harness: six step commits under
tools/nemochonk/ (563ece89b nc_cards.py's entry, c7531868c nc_g2.py, 2cc90dfef nc_g3.py, 8297527fb
nc_g4.py, 18e18cad1 nc_parity.py, 4e6487e29 the tests + two fixes) plus its report (fab729be8,
REPORT-nc-n1-8-harness.md at the root).  The branch's own review (d0d7b95f9) came back FIX-FIRST
(its F1: the final KL verdict ignored --bar-ratio; its F2: a --g3-layouts-only run fell through to
another family's config), and all seven of its findings are since fixed on that branch (45cbb00a8,
c291372ca, 5a0a98eb2, 1e3ee17ab, dc5271feb, 166f241af, 2a25a9c90), with its FIX-REPORT at the tip
(7628c8012 - the branch is live and moved twice during this correction's own verification, so the
hashes pin the state as of this commit).  The job followed the N1.8 row of PLAN-nemochonk.md (in
git history at c793fe522: "Card harness rows: G2 KL vs the CPU reference, G3 PERF-3 row per
candidate layout (picks the defaults), G4 1M smoke + pictures + drafting, GM; the load-based parity
test script | our harness" - the quoted row itself verified accurate) and the tree's own harness
infrastructure (the GL0.9 card_batch pattern, tools/gate's g2/g3/g4 rules, tools/card_tests'
cardrun shape).  Integration: the two families' harnesses now exist side by side and should share
machinery, but which shape is the pattern - card_rows.py's rows + fake backend + result table, or
nc_cards.py's release_gate-protocol entry over p3_exit's timing guard - is an integration decision
to make by reading both (the sibling's shape carries its own review's verdicts, folded in; its
parity harness's read-line attribution, pick_read, is the same rule this branch's F1 fix mirrors in
load_parity.py's pick_read_line), not a carry-over to take on trust.

## 2. Files

- tools/glimmer/card_rows.py (new) - the row table (62 rows), the bars (the gates' own, imported),
  render_plan / grade / FakeBackend / run_dry.
- tools/glimmer/card_rows_run.py (new) - the entry: --host / --gate / --plan / --out; the dry run
  under scratch/gl1-7/.
- tools/glimmer/test_card_rows.py (new) - 31 pins on canned outputs.
- tools/glimmer/load_parity.py (new) - the load-based parity test script (the seven steps, the pure
  parsers, the verdict, the entry).
- tools/glimmer/test_load_parity.py (new) - 22 pins on canned outputs.
- REPORT-gl1-7-harness.md (this file).

Nothing else touched: no CMake, no registry, no generated file, no serve/ engines/ src/ path, no
tuning/*.toml, no docs.  The rows are additive Python under tools/glimmer/ (the family's tool folder,
beside GL0.1's ref/fixtures and GL0.9's card_batch on its branch).

## 3. Tests run and their results (one module at a time; CPU only)

- `python3 -m unittest tools.glimmer.test_card_rows` - **31/31 OK**: the row content (every row
  carries measure/seam/bar/budget; the bar kinds; the hosts are the plan's three and the Mac is
  refused); the G2 matrix (every offered file x both K/V formats x both activation paths per host,
  the 2K/32K/120K prompts named, no row for an unoffered file); the needle rows per the hosts' fit;
  the bar is g2's rule (the module IS tools/gate/g2.py - imported, not copied); the reference
  prereq (llama.cpp, FP16 K/V, saved once, the 6e57182938 pin + the 48 h re-pin, the same-session
  floor); the G3 layouts (Q5/Q6/Q8's set) + the PERF-3 arm list + the budget bands + Paul idle-only
  on EVERY row (Q11); the G4 feature rows (1M smoke / pictures both paths / video / drafting, the
  mortar 1M exclusion); GM's VER-4 pieces + the reconcile budget; the LOAD rows (the checklist's
  steps named, mangonel + mortar only, the tta recorded-never-judged); the grading's pass+fail on
  every bar kind (the kl single + per-prompt shapes, the needle, the floor's missing arm, the steps
  via g4's own rule incl. the all-SKIP fail, the report kind); the fake backend's both-sides
  coverage + the table round-trip + the gate narrowing; the plan naming every row + the prereq +
  the protocol; the entry script's dry run.
- `python3 -m unittest tools.glimmer.test_load_parity` - **22/22 OK**: the dmon parser on canned
  output (header-driven columns, junk skipped), the idle-stretch rule (the 6-sample stretch found,
  under the limit not, busy never), the read-line parser (both spellings), tokens/min (the zero
  guard), the busy summary; the shapes (mangonel 4 / mortar 1 / mac refused); the prompt sizing at
  the house's 3.2 chars/token; the driver end to end on fakes - the pass flow (all seven steps,
  the evidence shapes), the mortar fit, the fail flow (one broken conversation -> rc 1 + the
  cascade SKIPs + the tta record still runs), the slow decoder failing read-beside below 50 %, the
  no-restart SKIP, the idle stretch failing the run, the tta never a criterion; the verdict
  (g4's rule incl. all-SKIP, the stretch, the no-mechanics fail); the entry (--plan, --steps-json
  judge pass + fail, the real run needing --url); the cross-module pin (the LOAD rows' names ==
  the script's step names).
- The HIP syntax check, the task's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
  gfx1201 -j 16`): **rc 0 - src/ 106 of 106, engines/qfn 82 of 82 HIP compiles clean for gfx1201**
  (scratch/gl1-7/hip-syntax-check.log).  This job adds no HIP/CUDA source (pure Python), so the
  result is the base's baseline unchanged (the int-gl0a review's figures: 106/106 + 82/82) - run
  and recorded, not deferred.
- Spot checks: the plan renders for all three hosts (mangonel 28 rows / mortar 20 / Paul 14; the
  prereq + protocol + every row); the entry script's dry run writes scratch/gl1-7/card-rows-*.json
  (gitignored); the load script's --plan renders both hosts.

## 4. GPU / card work owed to the manager (listed, never run here)

1. **The G2 CPU reference** (the prereq, not a row): llama.cpp (pin 6e57182938; re-pin per section
   8 to the newest master with no Glimmer fix in the 48 h after it) on mangonel's CPU over the full
   Meta Q4_K file, FP16 K/V, F32 logits saved once at the 2K / 32K / 120K prompts - ~10-20 tok/s on
   20 AVX1 cores, ~3-5 h; run idle, below the agents, never during a timing test (the plan's own
   words).  The dump lands beside the slice goldens, sha256-pinned.
2. **The G2 KL matrix** per host (the rows above) once the engine's logits dump exists (GL1.1's
   Model - owed); the per-arch activation default decided from the rows (Q4) into tuning/glimmer.
   toml; the #35154 comparison arm when the PR merges.
3. **The needle rounds**: 256K / 1M, both K/V formats, per the hosts' fit (the tool's thinking-off
   mapping owed - Q13).
4. **The G3 rounds**: mangonel 4-6 h (TP4 vs TP2 x 2 vs one pair, the Q8_0 option - Q6/Q5 pick the
   layout); mortar 2-3 h ((a) vs (b) - Q8 picks the default; GPU vs CPU encode); Paul 2-3 h
   IDLE-ONLY (Q11).  Clean stamped builds (PERF-8), clocks locked on mangonel (PERF-6, the 1590 pin),
   mortar unlocked noted per row.  The first rows become the family's floors (D-011).
5. **The G4 rows**: 1M smoke (the 1M read is ~70 min on mangonel, ESTIMATE), pictures on both
   encode paths (the loan + R1's order), video, drafting (the acceptance rate recorded; under TP on
   mangonel).
6. **GM** per host once run.py's P0 item 3 wires the GM steps (the 1M saved-file builder owed -
   tools/qwen4/prepare_long_session.py's pattern).
7. **The load-based parity test** on mangonel + mortar, clock-locked, the cards claimed first;
   --tta-url against production Qwen4 for the recorded time-to-correct-answer (Q17 - mechanics gate
   the release; the model-switch decision is separate); the same runs feed Q13's high-vs-xhigh call.
8. The GL0.9 card batches (mortar / Paul's tuning rows) are separate owed work - not this job's.

## 5. Open questions (for the manager)

1. **The G2 floor's reading.**  The plan says "Bar = 1.5 x the base-vs-base floor" with base = the
   llama.cpp CPU reference whose logits are "saved once"; a base-vs-base floor computed in the same
   session (g2.py's ask) cannot re-run a saved-once reference cheaply.  The rows carry the
   same-session reading (p100_kl.py's --floor: a second run of the reference arm - for Glimmer, the
   engine's own base arm (FP16 K/V + q8_1) answered twice from two loads); REFERENCE["floor"]
   records both readings.  Which floor the bar applies to is the manager's call; the bar itself
   (g2.pass_rule) is the same either way.
2. **The dmon column order.**  Not verifiable on this box (no nvidia-smi allowed): the parser reads
   the SM/MEM columns by the header with a fixed Idx-GPU-SM-MEM fallback.  The manager's first real
   run confirms it (or --busy-cmd names mortar's own utilisation read, whose output shape the
   parser does not know at all).
3. **The owed seams** (named "owed" in the rows, per the house honesty rule): the saguaro-glimmer
   engine + its logits dump (GL1.1), the server family + the ATEM reasoning mapping (GL1.4), the
   vision process + the CPU backend (GL1.5), the setup catalog (GL1.6 - card_rows.py's FILES list
   should be checked against tools/glimmer/models.json when that branch lands; the Q8_0 option's
   offered_on is mangonel per Q5), the GL1.3 host-tier engine side (the 1M smoke), the GM 1M
   saved-file builder, and the G3 arms today's tools do not measure (g3.py's COVERAGE: 32K read,
   TTFT under load, decode-during-a-65K-read, resume, edits - reported, not passed; extending
   maya_bench / needle_bench for the first Glimmer round is a scope decision).
4. **The gate wiring.**  The rows are standalone (GL0.9's card_batch pattern) and are NOT wired into
   tools/gate/run.py's GATES: g2.py still refuses families other than qfn/deepseek ("land the
   family's runner first"), and LOAD is not a gate name there.  Wiring the Glimmer G2 runner + a
   LOAD gate into tools/gate (and the GL1.7 rows into tools/gate/run.py's host table) is an
   integration decision - flagged, not taken (the shared modules belong to every family).
5. **The budgets.**  The plan's card-time bands are pinned in the tests (mangonel 4-6 h for the
   G2+G3 round, mortar 2-3 h for (a)/(b)+encode, ~15-24 h total - 19.4 h as built); the G4/GM/LOAD
   rows ride beyond the named rounds, and the 1M read rows' wall time is the read itself - whether
   one rides a round or gets its own is the manager's.
6. **The Mac.**  No rows here (Q12: metal-unify's, 3-5 h there).  If the manager wants the Mac's
   G2/G3 rows in this harness, they are a follow-up (the rows' shape carries over unchanged).

## 6. Rules kept

CPU only; no GPU program, no engine, no nvidia-smi, no CUDA/HIP test binary run (the HIP syntax
check is the task's own compile-only command).  No path outside the worktree read, listed or
written, except the task's own two toolchain arguments to the plan-named tool (and /opt/llm/saguaro
was not needed - the system python3 ran everything).  Temp files and command output under
scratch/ (gitignored); relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no
sub-agents; no questions asked (unattended); named-path commits, no git add -A; no Co-Authored-By /
Claude-Session / Assisted-by lines; no push (the manager pushes).  This report is named in the
shared clone's info/exclude (line 2143): committed with git add -f, the house pattern.