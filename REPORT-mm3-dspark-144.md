# REPORT mm3-dspark-144: DSpark drafts on the model host (mm3 unit 5)

Branch `saguaro/q1-mm3-dspark-144`, base `f8fcaafb0d`. Design and unit list: `docs/design/MM3-ON-HOST.md` (unit 5).
Nothing ran on a card and no engine was started. `saguaro-mm3` stays the default engine and its DSpark loop
(`src/mm3/mm3_main.cpp`) is untouched - this is a port onto the shared code, the old loop neither called nor wrapped.
Two commits: `6e49caccee` (the engine's ring leaves its allocation for the host's state parts) and `3807803fd9`
(the family's declaration, the drafter seat, the null-ring guard and the tests).

## What is there (done)

- Unit 5 is written. `describe()` (`models/mm3/mm3_spec.hpp`) declares the draft's ring as one fixed state part per
  conversation (`dspark_ring`: `bytes_per_cell` 0, `fixed_bytes` the ring, on the head card) when the switch is on -
  `draft_switch`: `--draft` above 0 and the pack carries a DSpark draft - caps the family a dspark drafter, and books
  the draft's weights and taps on the head card's work; `layer_caches` leaves the ring out of the per-layer caches. A
  pack without the draft serves text only, the note saying so. The old `--draft` refusal drops; prompt lookup stays refused.
- `models/mm3/mm3_runtime.cpp`'s `Mm3Drafter` is the `spec::ModelDrafter` seat: `propose()` binds each conversation's
  ring (its state part) and runs the engine's `draft()` for it; a drafter error never ends an answer - one is said once
  to stderr, every request's count is zeroed, the step is made without drafts, and the drafter stays off until the next
  load (the engine's own context-feed failure, `draft_failed()`, turns it off the same way). `decode()` with the drafter
  on steps row by row through `forward()` - its context feed is what keeps the ring fed - each row's W tokens at its
  position, its W logits at its window cell, the draft-then-verify-per-step flow the old program's DSpark loop runs
  (`mm3_main.cpp`'s rounds) but without calling it. `settle()` orders the ring write behind a step. Widths, sampling and
  acceptance are the host's; nothing of the old draft loop is ported.
- The engine side landed in `6e49caccee`: `Draft` grows `external_ring` (it allocates no rows, `bind_ring()` repoints
  every draft layer's K and V runs into one conversation's part), and the ring's layout and the draft's device bytes are
  in one CPU-safe header both sides read (`src/mm3/mm3_draft_ring.hpp`). `3807803fd9` adds the guard: `Impl::context`
  (`src/mm3/mm3_dspark.cu`) refuses a feed with the ring unbound rather than writing through a null pointer.
- References followed, as the plan asks. Glimmer's DFlash drafter is the closest analogue (DSpark is DFlash-based):
  `models/glimmer/glm_model.cpp:361` (`GlimmerDrafter`), `:399` (`kind` = dflash), `:401` (`max_drafts` = block - 1),
  `:403` (`propose`), `:423-428` (the `drafter_kv` part's size and device check), `:3027` (`drafter()`); its fixed
  `drafter_kv` ring state part at `models/glimmer/glm_spec.hpp:276-279` (`fixed_bytes` = the ring) and `:228`
  (`caps.drafts`). NemoChonk's MTP drafter: `models/nemochonk/model/nc_model.cpp:145`, `:151` (`propose`), `:243`
  (`drafter()`). QFN's `drafter()` default and caps: `models/qfn/qfn_host.hpp:78`, `models/qfn/qfn_spec.hpp:306`.
  `Mm3Drafter::propose` follows Glimmer's structure line for line (the `none`/`off`/`turn_off` shape, the part check,
  `out.n[i] = w`); one deliberate difference: Glimmer's `width_by_cost()` is true, mm3's stays false (its widths are not
  measured on a card, so the host's fixed `--draft` stands, `app/model_host/host_main.cpp:1219`).

## Booked card memory (the plan's new figures; real pack `MiniMax-M3.1-Flash-Maya-S`, chunk 1024)

From the pack through the same CPU-safe functions the plan calls (`draft_ring_geometry`, `draft_plan_bytes`,
`draft_taps_bytes`; a scratch program, not committed):

- The ring state part `dspark_ring`, per conversation on the head card: `fixed_bytes` = 42,598,400 B = **40.62 MiB**
  (4160 rows = the 4096 window + 64 slack; 5 draft layers x a K run + a V run x 2 x 4160 x 1024 B). The planner books
  `fixed_bytes` x rows: 40.62 MiB for one chat, 81.25 MiB for two.
- The head card's `work_bytes` += the draft's weights and taps = 2,532,033,244 B = **2414.74 MiB** (`draft_plan_bytes`
  2294.74 MiB + `draft_taps_bytes` 120.00 MiB, the taps being 5 target layers x 1024 rows x 6144 dim x 4 B). With the
  switch off (no `--draft`, or a pack without the draft) neither is booked.
- The split is exact: `draft_plan_bytes` with `external_ring` false answers 42,598,400 B more than with it true - the
  ring, which the host books apart as the state part.

## Proven

- `mm3_spec_test` 187 checks, 0 failed (159 at the base; `test_dspark` adds 28): the ring's geometry against
  `draft_ring_fill`, the declared part's fields (`bytes_per_cell` 0, `fixed_bytes` = the ring, `tiers` vram, `blocks` 1,
  `layers` {0, n}, `dev` = the head), `caps.drafts` = {dspark}, the head card's booked bytes (the delta against a
  keyless placement == `draft_plan_bytes` + `draft_taps_bytes`), `layer_caches` leaving the ring out, and the keyless
  pack's note with no caps and no ring.
- The fail-without-change proof (the plan's requirement). With the ring declaration in `describe()` disabled (its
  `if (have_ring)` block), rebuilt and run: `mm3_spec_test` fails at `models/mm3/tests/mm3_spec_test.cpp:540`
  (`rp != nullptr`) and `:541` (the part's name), 165 checks, 2 failed, exit 1 (`test_dspark` stops at the missing
  part, so fewer of its checks run). Restored: 187 checks, 0 failed again.
- CUDA build, nvcc 13.1 sm_80 `-j 6`: `mm3_engine`, `mm3_model`, `mm3_spec_test` and `saguaro-model`
  (`SAGUARO_HOST_MM3=ON`, the registered family) all built clean - only the pre-existing `mm3_os.hpp` volatile warning.
- HIP `-fsyntax-only`, gfx1201, ROCm clang-20, through the check's own configure (the 668-file sweep stopped once the
  compile database was written): the four changed compile units with a HIP part are clean - `src/mm3/mm3_dspark.cu`,
  `src/mm3/mm3_model.cu`, `src/mm3/mm3_tp.cu` (device, `-x hip`) and `models/mm3/mm3_runtime.cpp` (host C++ against the
  hip-compat shim, which its target force-includes). The changed headers (`mm3_draft_ring.hpp`, `mm3_dspark.hpp`,
  `mm3_model.hpp`, `mm3_spec.hpp`) are covered transitively through them. `mm3_spec_test.cpp` is CPU-only (tests are off
  in the HIP configure) and has no HIP part.

## Not proven (needs a card)

- Any answer, speed or memory figure on a card; the booked bytes were never compared with a real load.
- The plan's must-hold invariants: same tokens with drafts on and off (greedy), one seed = one text, two chats, a chat
  parked in mid-answer. The design holds them - the host loop's acceptance is what makes drafts-on and drafts-off greedy
  runs identical, and `settle()` orders the ring write - but none was run.
- The drafter's error paths (`turn_off`, `draft_failed()`) against a real device fault, and the draft's acceptance rate
  and speedup.

## Known gaps

- **`rewind` = 0.** The ring is recurrent state (`ModelSpec::rewind`, `include/saguaro/model/model.hpp:356`): a
  checkpoint or a saved chat rolled back past the reply start rebuilds the draft state rather than reading it. The ring's
  64-token slack could serve a few positions back; left at 0 for a measured card.
- **Tap-copy ordering.** The draft's taps are written on the head card's stream: a tap layer off the head copies its
  output rows there (`copy_peer`, `src/mm3/mm3_model.cu:4850`), and the context feed (`:4936`) is enqueued after an
  all-device sync (`:4920-4923`), so within one forward the order holds and `settle()` is the host's sync point before
  the ring moves. A card run with concurrent rows must check a step's bind / feed does not interleave with a neighbour's
  decode on the head's stream (the old program was single-threaded) - the same class as unit 4's vision lender.

## The card test

mangonel, 4 x T4, cards held (hold file first), `P=/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`, 32K context, one
chat. These command lines were not run.

Drafts on (the host):

    SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin build-host/saguaro-model --family mm3 --pack $P \
      --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --draft 6 --serve

Reference A - the same host, drafts off (the on/off invariant):

    build-host/saguaro-model --family mm3 --pack $P --devices 0,1,2,3 --parallel 1 --max-context 32768 --chunk 1024 --serve

Reference B - the old program with DSpark (port fidelity):

    build-host/saguaro-mm3 --pack $P --gpus 0,1,2,3 --max-context 32768 --chunk 1024 --kv-streaming off --dspark on

Pass:
1. The load finishes, and each card's used memory is at most the plan's figure (`--plan`, same flags with `--draft 6`);
   the head card carries about 2414.74 MiB more work than the drafts-off plan, and the ring part is booked per chat.
2. The drafts-on answer reads correctly and its first 32 tokens match Reference A (greedy, one seed). This engine is not
   bit-repeatable, so run Reference A twice and compare against that spread.
3. The drafts-on tokens match Reference B (the old program, `--dspark on`) within that spread.
4. `--parallel 2` with two chats answers both correctly; one chat parked in mid-answer and brought back keeps its draft
   state (the ring is its state part, and `settle()` has ordered the write).
5. `saguaro-mm3` from this branch against its base commit: same start lines, same speed (the old program is untouched).

Start with one card and `--max-context 8192` if the four-card load fails.

## Next unit

Unit 6, several stages at once (`lanes()` / `begin()` / `finish()` over `pipe_tick`, and a read beside steps), after the
card test above.