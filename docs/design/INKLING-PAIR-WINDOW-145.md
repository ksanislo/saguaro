# inkling-pair-window-145 - the K/V window on a tensor-parallel pair (the short design)

PLAN-inkling-copies-145.md 4b, Ken's 12-30 evening note: "the 1M window (4b) becomes its own job,
inkling-pair-window-145: only a short design here".  This is that design - file, functions, tests.

## What is refused today, and why

The K/V window on ONE card works (ik2-kvstream-144, docs/design/IK2-ON-HOST.md unit 5): the host's Store keeps the
newest cells of the family's kv_global part on the card and the older ones in its pinned host tier
(Tier::both, runtime/conv's store.hpp window rule), a call's VisitState carries the split (ik2_host.hpp's hk / hv /
split), and the engine reads the host rows through its own staging pair (ik2_main.cu's stage_visit).  The engine's
own --kv-streaming ring is never used on the hosted load (it is passed "off").

A pair runs tensor parallel, where the old engine refuses --tp with --kv-streaming on (ik2_main.cu:12486), so today
the family keeps kv_global Tier::vram under tp2 (models/ik2/ik2_spec.hpp's window_cells note), the hosted load
refuses a window with a pair (src/ik2/ik2_host.hpp's load), and the translation refuses --kv-streaming on with
--tp 2 (serve/families/ik2.py:233).  The plan's word for the fix: "each half needs its own window and staging
pair" - the two halves of the pair are separate cards with separate K/V (KD = KV / tp a card), and the copies are
separate engines that never stream in lockstep (inkling-copies-145).

## How QFN and Glimmer's pair do it (what is ported)

- QFN (one process, rows in groups): the Store's window - a per-cell Tier::both part keeps at most window_cells
  positions in its VRAM region, the oldest move to its host region, which grows in steps by doubling
  (engines/qfn's kv_host_growth.hpp: start + doubling; generate.cpp's plan_demand + kv_window_step: a slide keeps
  [need - window / 2, need) on the card, and a round that gives does not also grow).
- Glimmer's pair (models/glimmer/glm_kv_tier.hpp): every member part carries its OWN dev and its own window
  (GlmTierPart.dev, GlmKvTier per part), chunk_cells the spill's granularity - the shape of "each half its own
  window".

## Files and functions

1. **models/ik2/ik2_spec.hpp** - window_cells(): the window is allowed under tp2 (the refusal lives in the hosted
   load, not here); the family's describe/placement makes kv_global Tier::both per member - each member's part is
   its own card's window of that card's half (bytes_per_cell already halves with tp through KD); plan()'s booking
   (and runtime/mem's planner) books rows x window cells a card in VRAM plus the pinned host tier's bytes for the
   rest (rows x (ctx - window) x KV_BYTES[kv] / 2 a card); work_bytes()'s staging pair (the `window > 0` term) is
   booked per member - it already scales with KD, so tp2 halves it per card, one staging pair each.
2. **src/ik2/ik2_host.hpp** - Config::kv_window: a pair may carry it (the "one card's" note and the load's refusal
   go); VisitState already carries hk / hv / split per member - under tp2 every member's VisitState holds its own
   card's host rows and split (cap = split + the window's cells, as on one card).
3. **src/ik2/ik2_main.cu** (the engine's hosted path) - stage_visit per member reads that member's host rows
   through that member's staging pair; the slide follows the Store's rule (the newest window_cells on the card);
   the engine's own --kv-streaming ring stays off (ik2_main.cu:12486's refusal is for the engine's flag, not the
   hosted window, which arrives through VisitState).
4. **serve/families/ik2.py** - to_host(): --kv-streaming on with --tp 2 / copies becomes a window instead of a
   refusal: the config's kv_window rides into every copy's config (copy_configs carries every key); an odd count
   keeps its refusal.
5. **families/ik2.py** (the setup) - pair_context(): with the window the reservation is rows x window a card, so
   1M (Ken's rule) becomes reachable on a 16 GB pair; the setup offers the window where the whole context does not
   fit, as host_main.cpp's resolve_window already does for one card.

## Tests

- serve/test_ik2_host.py: --kv-streaming on with --tp 2 and copies translates to a kv_window every copy carries;
  the odd count and the three old shapes keep their pinned outcomes.
- tests/ik2_plan_test.cpp (+ tests/mem_planner_test.cpp's booking fixture): a tp2 plan with the window books rows x
  window cells a card in VRAM and the rest in the pinned host tier, the staging pair per member; fake devices, no
  card.
- tools/test_setup_ik2.py: the setup's copies config with 1M carries the window; the golden files updated.
- The card run is the manager's: the plan's card test's "1M once 4b is in" item, on mangonel's four cards as two
  pairs.