# FIX-REPORT-ik2-draft-144 - review fixes (Inkling 2 drafting on the model host)

Base: 3764d2be66 (the review's own commit; the reviewed code is c00d894616 + 7376ad030a). This responds to
REVIEW-RESULT.md (VERDICT: FIX-FIRST) on branch saguaro/q1-ik2-draft-144. Every FIX-FIRST ground and every nit is
fixed; four commits, one per fix:

- be0c63f79f - step 2: the prompt lookup drafter (finding 1)
- ab82f2f6d4 - step 3: the DSpark drafter as spec::ModelDrafter (finding 2; nit 2's comment rode with it, same file)
- b8622e2c8c - nit 1: run_window's stopped path writes draft_meta for the rows that ran
- 8ff823adfb - the report's exact card test commands (finding 3)

No card, no engine start, no GPU used (the plan's and the brief's rule); ref/RULES.md binds and is checked at the end.

## Finding -> what I changed (or why not)

1. Step 2 missing (no `drafter()` override; the host kept max_draft 0; step 1 inert) - fixed in be0c63f79f.
   - The open decision settled first, as the plan delegates ("Nobody reads questions: decide, write the reason,
     finish"): `DraftKind` gains `lookup` (include/saguaro/model/model.hpp). The reason: the enum's own contract
     (model.hpp:56-58) names lookup / suffix as runtime-provided, never a family's declaration, so `Caps::drafts`
     stays free of it and nothing switches on the kind's value; the review pointed at the same contract.
   - `models/ik2/ik2_lookup.hpp` (new): `LookupDrafter` wraps the runtime's `maya::spec::SuffixDrafter` (CPU, no
     weights) behind `spec::ModelDrafter` - one index per conversation synced from `DraftReq.text` (the store's
     `fed`, which only grows), a 64-entry LRU, q the host's 1.0 (a point mass; the host samples and accepts). The
     family precedent is models/qfn/qfn_lookup.hpp (the review's reference).
   - The review's note for the fix, not a separate ground, is covered: `max_drafts() = ::ik2::host::kWindowMax - 1 =
     7`, so the host's width can never drive run_window past kWindowMax (the suffix drafter's max_match of 32 is not
     exposed as the width).
   - `Ik2Model::drafter()` returns it where `ModelConfig::drafter` is on; a refusal still decodes without drafts
     (host_loop.cpp:1906, untouched).
   - The plan's test that fails without the change: `models/ik2/tests/ik2_lookup_test.cpp` (new). Proof, run here:
     with `drafter()` stubbed to nullptr it reports "FAIL: the family has a drafter (ModelConfig::drafter on)" -
     116 checks, 1 failed; restored, 120 checks, 0 failed (scratch/lookup_proof.txt, scratch/build-proof.log).

2. Step 3 missing (ik2_draft.cu not a spec::ModelDrafter) - fixed in ab82f2f6d4.
   - `models/ik2/ik2_spark.hpp` (new): `SparkDrafter` wraps the engine's DSpark drafter (`ik2::draft`) behind
     `spec::ModelDrafter` of `DraftKind::dspark`; `max_drafts() = kWindowMax - 1 = 7` (the review's cap note). On a
     CPU build (no engine) `propose()` fails by name ("no Inkling 2 kernels") - the host's refusal path keeps a
     drafter error from ending an answer, as the plan requires; that refusal is what the CPU test checks.
   - `src/ik2/ik2_host.hpp`: `Config::draft` (the drafter pack), `Row.conv` (the row's conversation), `DraftRow`,
     `draft()` / `has_drafter()` - the hosted draft call.
   - `src/ik2/ik2_main.cu` (the SAGUARO_IK2_HOSTED block, the only GPU code that changes): the engine's own
     `--draft <path>` load takes the drafter (its fit, its head fold, its taps' rows - no second loading path);
     `hosted_taps()` writes the drafter's context from the passes that just ran (a read's chunks as they run, a
     window's rows whole; a pass at position 0 takes the context over); `hosted_draft()` answers `draft()` one row at
     a time. A row drafts only where the drafter's one context cache and the engine's last taps-filling pass are its
     conversation's - the engine's rule since the CLI, "a drafter's state is one conversation's" - else `n = 0`. The
     host verifies every token, so no drafts is always safe, only slower. The parallel step invalidates the taps (its
     rows leave none in g_taps). Per-conversation contexts are a later unit (DRAFT-3), noted in the report.
   - `models/ik2/ik2_model.cpp`: `bind()` names the pack (`c.draft = tp_ == 1 ? cfg_.mtp_pack : ""` - the engine's
     `--draft` is one GPU only, so a pair serves the prompt lookup; the engine dies on --draft past one GPU, the
     family never asks); `drafter()` prefers the DSpark head where the engine's load took one, else the lookup;
     `run()` / `run_window()` carry each row's `conv`.
   - `models/ik2/ik2_spec.hpp`: `describe()` declares `caps.drafts = {DraftKind::dspark}` where the config names a
     drafter pack; the engine's own fit is a second refusal (it leaves the drafter out where it does not fit, and says
     so in a NOTE line).
   - Off until measured (RULES): `--draft` defaults 0, the host asks a drafter only above 0, and `Config::draft` is
     empty without `mtp_pack` - the feature-off build is unchanged.

3. The plan's "exact card test commands (one T4 first)" deferred - fixed in 8ff823adfb. REPORT-ik2-draft-144.md now
   carries them: the sm_75 build; the ik2_card_test baseline (--chats 2, --slots for experts in RAM); the engine-side
   tools/ik2/t4_check.sh; the model host's lookup run (two configs, draft 0 vs 7, the same greedy request, answers
   byte-identical - a flip is a finding, not noise; two chats at once; a chat parked in mid-answer) and the DSpark run
   (one more config key, mtp_pack). What a card run must show is written out (the engine's INFO dspark= / drafting=
   line, the host's per-request draft line at host_loop.cpp:2325, the booked draft_rec / draft_meta). The report's
   Done / Not done / Known gaps sections were updated with steps 2 / 3 (they were stale after the fixes).

Nits:

- run_window's stopped path (models/ik2/ik2_model.cpp) - fixed in b8622e2c8c: before returning stopped it writes
  draft_meta for the rows the engine reached (done / W of them), so a stop ever added to window() leaves no
  conversation ahead of its window. Unreachable today (the review says so; window() is all-or-error), and the fix is
  inside #ifdef IK2_MODEL_ENGINE, so the CPU build cannot reach it - it is compile-verified under CUDA (ik2_model
  builds with IK2_MODEL_ENGINE=1).
- src/ik2/ik2_host.hpp:83's comment ("done: the rows written" -> "done: the tokens written") - fixed in ab82f2f6d4
  (same file as step 3; the review says "fix alongside steps 2/3").
- SAGUARO_IK2_PFX_WIN's reachability (INFO) - no action, as the review itself states: defaults are unchanged, the
  path runs its windows back to back with no rollback, "no stale-records hazard; noted only because a dormant path's
  reachability moved". Nothing to fix; noted here for completeness.

## Verification run here (builds and CPU tests only - no GPU used)

- CPU tests, one at a time, from scratch/build-cpu at the fix commits: ik2_lookup_test "126 checks, 0 failed" (new;
  step 2's version was 120/0 before the spark checks), ik2_host_test "311 checks, 0 failed", ik2_store_test "29
  checks, 0 failed", ik2_hosted_call_test "15 checks, 0 failed" - the review's three numbers unchanged. saguaro-model
  (CPU build) builds clean with the changed enum and family.
- CUDA build of the changed targets (nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75, -j6,
  nice -n 10, scratch/build-cuda): ik2_engine (the changed SAGUARO_IK2_HOSTED block), ik2_model (IK2_MODEL_ENGINE=1,
  so run_window's engine branch and the stopped-path fix compile), saguaro-model and saguaro-ik2 (the old program -
  unchanged and still builds): all clean, only pre-existing warnings (the same ones as the review's
  scratch/cuda_ik2_main.log - 14099's unreachable loop, 7496's unused K, 255's Shards::num, 2162's g_apu; none of
  them is at a line this branch changed).
- HIP: -fsyntax-only through scratch/hip-ik2/configure/compile_commands.json (configured once with
  tools/hip_syntax_check.py for gfx1201, the review's configure) on the one branch-changed GPU file,
  src/ik2/ik2_main.cu (the ik2_engine entry with SAGUARO_IK2_HOSTED): compiles clean; the 236 warning lines are the
  pre-existing ones (ik2_vmm.hpp's nodiscard and friends; the only one in a line range near this branch's edits is
  hosted_drop's, code that exists at the merge base - src/ik2/ik2_main.cu:17890 there - the branch does not add or
  remove it, the line only moved). The full 668-file sweep was not run (the integration runs it once). The other
  changed files (models/ik2/*.hpp/.cpp, the two tests, include/saguaro/model/model.hpp,
  src/ik2/ik2_host.hpp) are CPU C++ with no HIP part - they need no HIP check; the CPU build covers them.
- Fail-without-change proof for step 2 above (scratch/lookup_proof.txt). Step 3's wrapper refusal ("no Inkling 2
  kernels" without the engine) is checked by ik2_lookup_test's spark section on every run.

## GPU tests left to the manager (none run here, per the no-GPU rule)

The plan's card runs, now writable - the exact commands are in REPORT-ik2-draft-144.md ("Card test commands (one T4
first)"): the sm_75 build; ik2_card_test's greedy baseline with --chats 2 and --slots; tools/ik2/t4_check.sh; the
model host's lookup drafting run (draft 0 vs 7, greedy same tokens, two chats, a chat parked in mid-answer, experts
in RAM) and the DSpark run (mtp_pack). The engine's INFO line and the host's per-request draft line say what each run
must show.

## Rules checked

- ref/RULES.md: every change behind its own switch, off until measured (--draft defaults 0; Config::draft empty
  without mtp_pack; the feature-off build is byte-for-byte the old behaviour - width stays 1, the old program is
  untouched and builds); QFN is the reference (qfn_lookup.hpp is the lookup's precedent; NemoChonk's window pattern
  is step 1's, already reviewed); new buffers booked (draft_rec / draft_meta, step 1, unchanged here); the report
  says exactly what a card run must show.
- D-069 (the review's named rule): not touched - no code decides by a card's product name; "one T4 first" is the
  plan's own card-test requirement, sm_75 / gfx1201 are compile targets, and the report states its memory figures are
  the plan's, not measured.