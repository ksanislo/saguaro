# REVIEW-RESULT.md - ik2-draft-144 (unit 2 of docs/design/IK2-ON-HOST.md) - second review, after the FIX-FIRST

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 213d9699066ca255b5784b957e46940a3a7d61cb..HEAD` (8 commits: step 1 c00d894616, the first report
7376ad030a, this review's own FIX-FIRST 3764d2be66, step 2 be0c63f79f, step 3 ab82f2f6d4, the stopped-path nit
b8622e2c8c, the card commands 8ff823adfb, the fix report 38953ee597) against PLAN-ik2-draft-144.md,
REPORT-ik2-draft-144.md and FIX-REPORT.md. The previous review's three FIX-FIRST grounds (steps 2 and 3 missing,
card test commands deferred) are all answered: step 2 (be0c63f79f), step 3 (ab82f2f6d4) and the commands
(8ff823adfb) are here, and its two actionable nits are fixed too (b8622e2c8c for the stopped path; ik2_host.hpp's
done-comment rode with step 3 - the third was INFO and needed no action, as the review's own words said). Step 1's
code was reviewed then and re-checked here; nothing in it changed except the stopped-path nit
fix. No correctness bug found in any of the three steps; the four nits below do not block. Every ground is either
fixed or the manager's GPU job, so no BLOCKED.md (reason at the end).

## Plan conformance

| # | Plan item (PLAN-ik2-draft-144.md) | Status |
|---|-----------------------------------|--------|
| 1 | Step 1: decode with width > 1; the convolution tails right after a partly accepted window; the records as a state part that follows the chat through park and save (NemoChonk keeps its window so) | done (c00d894616, nit b8622e2c8c) - re-verified below; the NemoChonk pattern is followed and quoted in the report (REPORT:33-35: nc_state.hpp's nc_meta win_base/win_n, nc_model.cpp's in-window rollback; the same test and `j = sv.pos - m.win_base` at src/ik2/ik2_main.cu:18112-18113) |
| 2 | Step 2: prompt lookup (the host's own drafter) on that path | done (be0c63f79f) - `LookupDrafter` (models/ik2/ik2_lookup.hpp:22-85) wraps the runtime's `maya::spec::SuffixDrafter` (CPU, no weights) behind `spec::ModelDrafter`, wired at models/ik2/ik2_model.cpp:20-25 and returned by `drafter()` (models/ik2/ik2_model.cpp:191-198); `DraftKind::lookup` added at the enum's end (include/saguaro/model/model.hpp:61) with `Caps::drafts` kept free of it per the contract (model.hpp:56-60) |
| 3 | Step 3: ik2_draft.cu as spec::ModelDrafter; widths, sampling, acceptance are the HOST's; a drafter error never ends an answer | done (ab82f2f6d4) - `SparkDrafter` (models/ik2/ik2_spark.hpp:26-56) over the engine's own `ik2::draft` through the new hosted `draft()` call (src/ik2/ik2_main.cu:18138-18160, 18248-18252); widths/sampling/acceptance stay the host's (runtime/sched/src/host_loop.cpp:1847-1929); an error fails `propose()` and the host's refusal path decodes without drafts (host_loop.cpp:1905-1907) - the CPU-build refusal by name is tested (models/ik2/tests/ik2_lookup_test.cpp:100-119) |
| 4 | Must hold: same tokens with drafts on and off (greedy), two chats, a chat parked in mid-answer, experts in RAM | done on the code side - the plan and ref/RULES.md:4 allow NO card run here, and the rule's own ask ("say in the report exactly what a card run must show") is met: the commands and what each run must show are REPORT:106-162 (draft 0 vs 7 byte-identical greedy answers, --chats 2, a cancel-mid-stream park, --slots 4, the engine's INFO dspark=/drafting= line, the host's per-request draft line, the booked draft_rec/draft_meta). The CPU-side analogues run here: the records' park/save carry (models/ik2/tests/ik2_store_test.cpp:56-61, 89, 99, 108) and the gate's two-thread calls (ik2_hosted_call_test). The card runs themselves are the manager's - listed at the end |
| 5 | Tests: the family's fake-card tests plus one that FAILS without the change (prove it: take the change out, show the failure) | done - the family's tests re-run here at HEAD: ik2_host_test "311 checks, 0 failed", ik2_store_test "29 checks, 0 failed", ik2_hosted_call_test "15 checks, 0 failed"; the new ik2_lookup_test "126 checks, 0 failed"; the fail-without-change proof re-run by me: `drafter()` stubbed to nullptr -> "122 checks, 2 failed" ("the family has a drafter", "the CPU build's drafter is the lookup"), restored via git -> 126/0 and the tree clean (scratch/review-proof-build.log). Step 1's proof stands from the previous review (200 failed with the rec-extraction out) |
| 6 | Commit per step | done - c00d894616 (step 1), be0c63f79f (step 2), ab82f2f6d4 (step 3), b8622e2c8c (nit), 8ff823adfb (report); checked: no Co-Authored-By / Claude-Session / Assisted-by trailers on any of the eight commits |
| 7 | REPORT with: done / not done (honest); new card memory booked in the plan; the exact card test commands (one T4 first); known gaps | done - REPORT:90-94 states what remains (the card run and the DSpark pack's availability - both outside this worktree); the memory booking is real (REPORT:96-104: draft_rec ~14 MiB a chat VRAM + draft_meta 16 B host, declared either way at models/ik2/ik2_spec.hpp:289-300 and counted by the host's fit); the commands are REPORT:106-162 and match the binaries' real CLIs (models/ik2/tests/ik2_card_test.cpp:3-5; tools/ik2/t4_check.sh and the ik2_kernels_test target exist); the gaps are REPORT:164-176 (the GPU paths are compile-verified only - stated plainly) |

Rules checked: D-069 (the review brief's named rule; plans/arch-next/SPEC-saguaro.md is not in this worktree) -
not touched: no code decides by a card's product name (the drafting refusal reads the compute-capability class from
the card, src/ik2/ik2_main.cu:12678-12688); the report's "one T4 first" is a card-host choice for the manager's
run and its sm_75 / gfx1201 mentions are compile targets; the report states its memory figures are the plan's, not
measured (REPORT:104). ref/RULES.md (the plan's binder) also holds: off until measured (--draft defaults 0,
app/model_host/host_main.cpp:101; the engine's INFO line says drafting=on at load, src/ik2/ik2_main.cu:15756),
QFN/NemoChonk referenced (the report quotes NemoChonk file:line; the lookup follows models/qfn/qfn_lookup.hpp:16-19
TextDrafts - quoted in the code header, models/ik2/ik2_lookup.hpp:5-6, see nit 4), every new buffer booked
(REPORT:96-104).

## Findings

### Nits (do not block; fix alongside the next change to these files)

1. The engine's own conv records are orphaned when the hosted engine keeps a DSpark drafter: the engine's `--draft`
   load dallocs `rec_old` / `rec_x` per visit (src/ik2/ik2_main.cu:13885-13891), but every hosted bind overwrites
   M.V's record pointers with the conversation's family `draft_rec` records (src/ik2/ik2_main.cu:17962-17964) and
   the CLI's own rollback paths are unreachable under hosted_serve - so those allocations are never read nor freed
   (about 14 MiB a card for the process's life, only when mtp_pack is named and the engine's fit keeps the drafter).
   No answer effect (host_recs points the block path at the family's records, src/ik2/ik2_main.cu:18074-18089), and
   the drafter's fit measures free memory after the dalloc, so the worst case is the drafter leaving itself out (the
   NOTE line; the family serves the lookup). Worth a line in the card run's expectations: the manager will see the
   family's per-chat draft_rec on top of this one-shot engine allocation. Suggest: skip the dalloc under
   SAGUARO_IK2_HOSTED, or free it at the first bind.
2. `caps.drafts` can declare a kind the model will not serve: describe() sets `caps.drafts = {DraftKind::dspark}`
   whenever `cfg.mtp_pack` is non-empty (models/ik2/ik2_spec.hpp:253), but `drafter()` returns the lookup where the
   engine's load left the drafter out (models/ik2/ik2_model.cpp:191-198) and nullptr where `cfg.drafter` is off
   (models/ik2/ik2_model.cpp:22-25). Only the info JSON's "drafts" count reads caps.drafts
   (app/model_host/host_main.cpp:419 - nothing schedules on it), so the effect is a possibly-wrong advertised count.
   Suggest: declare where `drafter()` would actually return the DSpark wrapper.
3. Three new files lack a trailing newline: models/ik2/ik2_lookup.hpp, models/ik2/ik2_spark.hpp and
   models/ik2/tests/ik2_lookup_test.cpp (the repo fixed exactly this on a test file in 62d87f3ad1; no lint enforces
   it here).
4. REPORT-ik2-draft-144.md does not quote the QFN lookup precedent file:line as the plan's reference sentence asks
   ("models/nemochonk, models/glimmer, models/qfn - quote file:line in the report"): it quotes NemoChonk
   (REPORT:33-35), and the QFN precedent (models/qfn/qfn_lookup.hpp:16-19) is quoted in the code header
   (models/ik2/ik2_lookup.hpp:5-6) and followed, but the report itself could carry the citation.

### What was checked and holds (no correctness bug found)

Step 2 / step 3 are new since the previous review; checked here as far as a card-less worktree allows:

- Widths: both drafters cap at `kWindowMax - 1 = 7` (models/ik2/ik2_lookup.hpp:30, models/ik2/ik2_spark.hpp:29;
  kWindowMax = 8 = kBlockMax, src/ik2/ik2_host.hpp:75, src/ik2/ik2_main.cu:7738), the host takes the width from
  `drafter_->max_drafts()` (host_loop.cpp:174-176) and sets the step's logits window width to the step's own W
  (host_loop.cpp:1935), which is what run_window checks (models/ik2/ik2_model.cpp:130-132) - the previous review's
  cap note is covered, and a suffix drafter's max_match of 32 never reaches the width (it caps the proposals per
  row, models/ik2/ik2_lookup.hpp:44-46).
- The drafter's taps/context guards (src/ik2/ik2_main.cu:18150-18153): a row drafts only where the context owner and
  the engine's last taps-filling pass are its conversation's. The f_rnn row index `R.pos - 1 - g_hdraft_p0` stays
  inside the rows the last pass wrote: the host only drafts for a live row just before a step, the anchor is always
  at most one position past that conversation's last executed token (host_loop.cpp:1863-1877 assembles the request
  from `r.pending` and the store's view), and any pass since moves `g_hdraft_p0` (hosted_taps,
  src/ik2/ik2_main.cu:17994-18002) - so the index is at most the window width - 1 < g_taps_ld, and
  `ik2::draft::set_f_rnn` reads exactly that row (src/ik2/ik2_draft.cu:1016-1019). The bonus-token case lands on the
  window's last row exactly (pos' = pos + W, ctx = pos + W - the guards pass on equality).
- `ik2::draft::propose` always writes exactly `proposals` tokens (src/ik2/ik2_draft.cu:1134 copies h_out after the
  Markov head fills toks[1..proposals] unconditionally), so `c.n[r] = k` (src/ik2/ik2_main.cu:18158) is honest; a
  skipped row keeps n = 0 and the host clamps (host_loop.cpp:1889-1891).
- hosted_draft mirrors the CLI's own draft path (src/ik2/ik2_main.cu:17645-17647: embed_row + drafter_propose with
  the load's head, M.out_w.f16 where the CLI passes draft_head; nullptr-head Q8_0 case reads the drafter's own head,
  as at src/ik2/ik2_main.cu:9591). The block path's kernels write the records themselves whenever the pointers are
  set (src/ik2/ik2_kernels.cu:6996-7004), so hosted_window needs no g_rec, and the one-token path's conv_rec hook
  stays off (g_rec false everywhere in hosted mode - the single-token path never writes the records).
- Threads/locks: no new locks. `draft()` joins the existing single-mutex CallGate (src/ik2/ik2_hosted_call.hpp) and
  is called from the host loop thread between steps - no nested acquire (hosted_draft runs inside the gate and never
  re-enters it); the `static` anchor buffers (src/ik2/ik2_main.cu:18145-18146) are engine-thread-only. `g_hdraft` is
  written on the engine thread before the gate's ready (src/ik2/ik2_main.cu:18180 vs 18185;
  ik2_hosted_call.hpp:40-43) and read after bind()'s `loaded()` wait on the same mutex - a happens-before edge, no
  race; the g_hdraft_* globals are engine-thread-only. Nothing new prints (the INFO and NOTE lines are the engine's
  existing ones), so no new stdout interleaving.
- Feature OFF is unchanged: --draft defaults 0 (host_main.cpp:101) -> HostLoop never asks a drafter
  (host_loop.cpp:174) -> every step stays width 1 -> decode's width == 1 branch is the same run() call as before
  (models/ik2/ik2_model.cpp:113); with no mtp_pack the engine's argv is the old one (--drafting off, just inserted
  after --kv-streaming, src/ik2/ik2_main.cu:18212); every ik2_main.cu change is inside #ifdef SAGUARO_IK2_HOSTED, so
  the old program is untouched and builds (below). The state layout gains draft_rec / draft_meta for every
  conversation even when it never drafts - the plan requires the records as state parts, and the report books both.
- The store's identity covers the new parts (runtime/conv/src/store.cpp:189 hashes name/bytes_per_cell/fixed_bytes -
  the previous review's check), so a pre-change saved conversation is refused at load, not misread; draft_meta is
  zero-start (runtime/mem/src/part_memory_host.cpp's calloc), so no bogus rollback can fire before the first window.
- DraftKind::lookup is appended at the enum's end (include/saguaro/model/model.hpp:61) - existing values unchanged,
  and nothing switches on the kind anywhere (checked across runtime/, app/, serve/, models/, src/).
- Test changes are not weakenings: the "a part on another card is refused" check moved to draft_rec (pv[3]) because
  the layout grew and still expects refusal (models/ik2/tests/ik2_host_test.cpp:80-82); the span count 6 -> 14 adds
  the eight record spans; the store test adds the rec-piece and draft_meta park/save checks. The new
  ik2_lookup_test asserts real proposals over synthetic text (the earlier-occurrence continuation, the cap, the
  no-match, the grown and rebuilt texts, two conversations in one call, the LRU eviction and rebuild, the small
  buffers' refusals) and the wiring through factory()/drafter() - and fails without the wiring (above).
- Hygiene: serve/qfn_engine.py untouched (no generated file changed); no secrets; no out-of-repo paths in the code
  (the tests' temp-dir synthetic GGUFs follow the existing ik2_host_test / ik2_store_test pattern and are removed);
  the card commands' placeholders ([<T4 id>], <dspark drafter gguf>, @scratch/ik2-ids.txt) are host-specific inputs
  the manager supplies, marked as such in the report.

## Verification run here (builds and CPU tests only - no GPU used)

- CPU build (scratch/build-cpu, incremental at HEAD, -j6, nice -n 10): saguaro-model and the four ik2 test targets
  build clean.
- The plan's test modules, one at a time: ik2_host_test "311 checks, 0 failed"; ik2_store_test "29 checks,
  0 failed"; ik2_hosted_call_test "15 checks, 0 failed"; ik2_lookup_test "126 checks, 0 failed" - all match the
  report's numbers.
- Fail-without-change, re-run by me for step 2: models/ik2/ik2_model.cpp's `drafter()` stubbed to nullptr ->
  ik2_lookup_test "122 checks, 2 failed" (the two drafter-wiring checks); restored with git checkout, rebuilt ->
  "126 checks, 0 failed"; the tree is clean again (git status empty). Step 1's proof stands from the previous
  review's re-run (200 failed with the rec-extraction out).
- CUDA build of the changed targets (nvcc /usr/local/cuda-13.1/bin/nvcc, -DCMAKE_CUDA_ARCHITECTURES=75,
  SAGUARO_HOST_IK2=ON, -j6, nice -n 10, scratch/build-cuda): ik2_engine, ik2_model (IK2_MODEL_ENGINE=1, so
  run_window's engine branch and the stopped-path fix compile), saguaro-model and saguaro-ik2 (the old program -
  unchanged and still builds): all clean; ik2_main.cu and ik2_model.cpp recompiled at HEAD; only the pre-existing
  warnings (14099's unreachable loop, 7496's unused K, 255's Shards::num, 2162's g_apu, 4172's split_lane_asked -
  none at a line this branch changed).
- HIP: configured once with tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 (scratch/hip-ik2-review; the sweep was stopped once
  the configure was written - the integration runs the full 668-file sweep once), then cmake -DSAGUARO_HOST_IK2=ON
  in the configure dir so the ik2_engine entry carries SAGUARO_IK2_HOSTED=1. -fsyntax-only through the database's
  own commands on the one branch-changed GPU file, src/ik2/ik2_main.cu: the ik2_engine entry exit 0 (236 warning
  lines, all pre-existing; the one near the edited range is the merge base's own hosted_drop line, 17890 there, the
  branch only moved it), and the saguaro-ik2 entry (the old program's compile of the same file) exit 0 (232). The
  other changed files (models/ik2/*.hpp/.cpp, include/saguaro/model/model.hpp, src/ik2/ik2_host.hpp, the tests) are
  CPU C++ with no HIP part - they need no HIP check; the CPU build covers them.
- GPU tests left to the manager (none run here, per the no-GPU rule): see the section below.

## GPU tests left to the manager

The plan's card runs, now live (steps 2 / 3 landed) - the exact commands are REPORT-ik2-draft-144.md:106-162 and
were checked against the binaries' real CLIs: the sm_75 build (saguaro-model, saguaro-ik2, ik2_card_test,
ik2_kernels_test - all targets exist); ik2_card_test's greedy baseline with --chats 2 and --slots 4 (experts in
RAM); tools/ik2/t4_check.sh (exists); the model host's lookup run (draft 0 vs 7, the same greedy request, answers
byte-identical - a flip is a finding; two chats at once; a chat parked mid-answer by cancelling the client); the
DSpark run (mtp_pack named). What each run must show is written out in the report (the engine's INFO line's
dspark= / drafting= fields at src/ik2/ik2_main.cu:15756, the host's per-request draft line at
runtime/sched/src/host_loop.cpp:2325, the booked draft_rec / draft_meta landing as booked), and the plan's "Must
hold" (same tokens with drafts on and off greedy, two chats, a chat parked in mid-answer, experts in RAM) is what
those runs must demonstrate. The manager supplies the run's inputs: scratch/ik2-ids.txt, the T4 id, and the DSpark
drafter GGUF path (the report marks them as placeholders). Note for the DSpark run: nit 1's one-shot engine record
allocation (~14 MiB a card) lands on top of the family's per-chat draft_rec, and where the pack does not fit the
engine leaves the drafter out (a NOTE line) and the family serves the lookup - both are safe, the answers are the
same.

## BLOCKED

No BLOCKED.md: every plan item is done or verifiably the manager's GPU job (the plan and ref/RULES.md:4 put the card
runs outside this worktree, and the report says exactly what they must show), and nothing in the review or the code
needed a missing tool, file, access, model, or a scope decision - the CPU build, the four test modules, the CUDA
targets and the HIP syntax check all ran here.