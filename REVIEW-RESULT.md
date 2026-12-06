# REVIEW-RESULT - bl21-ds4-elastic-exl3 (DeepSeek elastic K/V with EXL3 packs)

**Verdict: MERGE-WITH-NITS** - no blocking finding. The diff `22172e69d..HEAD` (steps 2 `fa72c36ca`, 3 `cdc12c32a`,
4 `f905489d0`, the report `f27bdffbc`) audited file by file against PLAN-bl21 and REPORT-bl21: the decision is a
pure, unit-tested function wired into the three gates the plan names; the EXL3 take branch reuses the `DS4_EXL3_LEND`
copy-back mechanism as the plan asked (`hh` is the RAM copy, no copy tier, no file readahead); the recent-slot
bookkeeping is drained before a granule is given, skipped after, and restored on give-back; and the feature-OFF
paths (the existing MXFP4 elastic take, TP lenders, `DS4_ELASTIC_TAKE=0`, `DS4_RECENT`) are unchanged. Two nits:
the landing path has no given-slot guard (unreachable at defaults - see 1), and the two new files lack the tree's
trailing newline (2). Re-run here, CPU only, one at a time: `ds4_take_fmt_test`, `exl3_mma_rows_test`,
`exl3_hip_scalar_policy_test` all pass, `ds4_cpu_flow_test --cases 16 --iters 16` gives "parity: 0 of 16 windows
differ" (the report's figure), `tools/test_settings_doc.py` 5 OK; `saguaro-ds4` relinks clean at HEAD
(scratch/bl21-build, ninja confirms the objects current). No GPU run - the card batch is listed at the end.

## Findings by severity

### Nit 1 - `land_dst` has no given-slot guard, unlike the fill pick (correctness, narrow reach)

`src/ds4/ds4_model.cu:18763-18787` - the landing slot scan (`for (int i = 0; i < l.rc_n; ++i)`, :18769) skips a
slot held by a fill or another landing (`rc_fill[i] >= 0 || rc_land[i] >= 0`) but never asks
`el_slot_given(l, i)`, while the fill pick it mirrors does (`:14118-14126`, the PLAN-bl21 guard). A taken EXL3
recent slot looks empty to the scan - the take clears its `rc_exp`/`rc_fill`/`rc_land` (`:11302-11307`) and its
VRAM granule is unmapped (`elastic::Pool::tail_give`, `src/ds4/ds4_elastic.hpp:298-305`) - so an empty given slot
is the scan's first pick (`old < 0 -> v = i`, :18776-18778). A window then pulls the streamed expert's bytes to
`rc_pin[v]`, an unmapped device VA: a GPU fault (or, at best, a failed pull the tick skips at :14031, the token
going without the expert), and `DS4_CHECK_SWAPS` would print a false MISMATCH reading the unmapped slot (:14044).
Reach only with `DS4_LAND=1` on a multi-GPU EXL3 lend pack: `ln_land` defaults to `one` (`:10062`), `one` needs
`devs.size() == 1` (`:10038`), and `exl3_lend_on()` needs `devs.size() > 1` (`:3098`) - so the plan's 2-GPU card
step at defaults does not hit it, and the report's recent-slot race open question covers fills and give-back but
not landings. Fix: the one-line `!el_slot_given(l, i)` in the scan beside :18770, or a line saying DS4_LAND is not
for an EXL3 lender. Not blocking: a non-default knob combination, in the pre-existing one-GPU lane machinery.

### Nit 2 - the two new files lack the tree-wide trailing newline (hygiene)

`src/ds4/ds4_take_fmt.hpp` (ends `}`, no `\n`) and `tests/ds4_take_fmt_test.cpp` (ends `}`, no `\n`); the files
they follow (`src/ds4/ds4_ep.hpp`, `tests/ds4_ep_test.cpp`, `src/ds4/ds4_elastic.hpp`) all end `\n` - the same nit
the bl15/bl16 reviews raised and `4b60f8084` fixed. No content change.

## Observations (verified, not findings)

1. **Feature-OFF is byte-identical for the existing MXFP4 elastic take.** `el_take_fmt_ok(kFmtMXFP4, *)` is `true`
   for either CPU-lane answer (`src/ds4/ds4_take_fmt.hpp:20`), the old `lay.fmt == gg::kFmtMXFP4` test, and the
   `static_assert` at `src/ds4/ds4_model.cu:1875` pins `kElFmtMXFP4 == gg::kFmtMXFP4 == 2`
   (`src/ds4/ds4_gguf.cuh:27`). The `can_take` gate (`:5546`) reads the same for a non-x3 chunk
   (`!(tp_lend && !x3_lend)` == `!tp_lend` when `x3_lend` is false; a chunk cannot carry both - `tp_ok` needs every
   layer MXFP4-TP at `:6298`, `x3` needs a non-MXFP4 layer at `:6345`). The new `rc_drain(true)` (`:11253`) is
   unreachable for a pure MXFP4 pack: `recent_n > 0` refuses the take before `el_take` (`:10996`), and `recent_n == 0`
   skips the drain. `el_give_back`'s host clear is unchanged for MXFP4 records (`:14429`), and the fill guard is inert
   with `recent_n == 0` or the take off (`:11007-11011`). Step 2 even skips non-MXFP4 layers in `el_take` until step
   3 adds the branch (`fa72c36ca`), so each commit is sound alone.
2. **The EXL3 take's premise holds: every expert in an x3_lend tail slot has its RAM copy `hh`.** At load only the
   main slots `[0, n_vram)` are placed (`:9130`) and recent slots start empty; they fill only from CPU-lane experts,
   whose `hh` is allocated at load (`:9228-9229`) and rotated through swaps (`:14443-14445`); swaps never evict or
   fill a recent slot (`:14486` excludes them, and on a lender the spare is a main slot - `:9122-9125` - with the
   load refusing a lender whose tail is not the cache's slots, `:9135-9141`); `stream_expert` reads EXL3 bytes from
   `hh` (`:6813`, `:6829`), and the CPU lane's `part` lambda reads the same `hh` (`:13559-13568`), so a taken expert
   computes from the copy the take left in place - exactly `DS4_EXL3_LEND`'s copy-back (`:23239-23252`). The
   `tail_give`-failure path leaves the expert on the CPU lane with the granule still mapped and returns its slot on a
   later give-back (`whole()`, `:11405`) - the same "harmless" handling as MXFP4 (`:11341-11343`).
3. **`el_slot_given`'s arithmetic matches the take's.** `:11014-11017` (unit/align256/base/`tail_step`, overlap
   `off < t.top && off + u > t.lo`) is the take's granule/slot overlap test (`:11284-11285`) over the current
   `[lo, top)`; a slot straddling a granule boundary counts as given on both sides - conservative, and the give-back
   restores a straddling expert only once its whole slot is back (`:11405`, `:11414`).
4. **Threads and locks.** `el_take -> rc_drain(true)` (`:11253`) holds no lock - `rc_drain` waits on the
   `rc_pending` atomic and sleeps (`:13954-13977`), `rc_mu` is taken only briefly in `tick_flush` (`:14191`) - so no
   nested acquire of a non-reentrant lock; `el_quiet -> cache_drain` (`:11045`, `:14369-14381`) lands every in-flight
   swap before the take, so no taken expert is mid-swap, and `cache_queue`/the RAM swap skip `el_taken` experts
   (`:14478`, `:14536`, `:14541`). The fill pick (the new `el_slot_given` reader) and `el_take`/`el_give_back` run on
   the same thread - cache_tick's note, `:16953-16957` - so the new reads of `elt[di].lo/top` race nothing new; the
   cross-thread writer of `rc_*` (`land_dst`, the service thread) is the pre-existing pattern (nit 1 is its logic
   gap, not a race). The only new stderr line is the once-at-load NOTE (`:1901-1902`); the take/give-back lines are
   the existing ones - no new stdout interleaving. The report's `DS4_CHECK_SWAPS` residual is in practice moot: the
   D2H compare runs when a fill/landing is mapped (`:14040-14050`, `:14074-14096`), which `rc_drain(true)` does
   before any granule is given.
5. **Refusal-wording changes are cosmetic and disclosed.** "a tensor-parallel lender" (`:10995`, was "...or EXL3
   lender"), "is not a one-GPU takeable layer" (`:11001`, was "...GGUF layer") and the whole-context NOTE dropping
   "or EXL3" (`:5549-5551`) surface only in the load-time `el_report` line (`:11625-11630`); the new wording is the
   truthful one now that an EXL3 lender takes, and the report discloses the NOTE change.
6. **The report's commit against the plan's "never commit REPORT/PLAN"** is the demonstrated house way - force-added
   past the shared `info/exclude`, disclosed in the commit message, precedent in the bl12/bl13/bl2-glm reviews.
7. **bl20 absent from the tree** - the report's open question stands as written: the branch points at the same base
   and no bl20 commit exists here, so step 3's "the same take as bl20's" is implemented against this tree's
   `el_take`, which is what the plan's base carries. EXL3 TP groups (`nm > 1`) stay refused by the one-GPU layer
   clause (`:10999-11001`), out of scope as the report says.
8. **Tests exercise the change as the plan asked.** `ds4_take_fmt_test` covers the new decision (both formats x the
   CPU lane, `tests/ds4_take_fmt_test.cpp:20-34`) - the plan's "host-only unit test for any new decision function";
   the EXL3 CPU tests the plan names (`ds4_cpu_flow_test` - flow against steps bit for bit, the scalar-tier claim;
   `exl3_mma_rows_test`; `exl3_hip_scalar_policy_test`) build and run on CPU and pass. The engine-internal take
   branch and the recent-slot bookkeeping have no CPU test - that is the card step's job, below.

## Re-run here (CPU only, one at a time; no GPU)

In `scratch/bl21-build` (ninja: "no work to do" - the objects are current with HEAD; `saguaro-ds4` relinks clean,
rc 0):

- `ds4_take_fmt_test`: all checks passed (rc 0).
- `exl3_mma_rows_test`: all passed (rc 0).
- `exl3_hip_scalar_policy_test`: passed (rc 0).
- `ds4_cpu_flow_test --cases 16 --iters 16`: "parity: 0 of 16 windows differ (flow against steps, bit for bit)"
  (rc 0) - the report's figure; the default 200/200 was not run here (the report's AVX1 timing note stands).
- `tools/test_settings_doc.py`: 5 tests OK (rc 0) - the SETTINGS.md edit is well-formed.

## GPU items left to the manager (none run here)

- `exl3_test` (`tests/exl3_test.cu`, incl. `--exllamav3` against `data/exl3-exllamav3`) and `mm3_exl3_test`
  (`tests/mm3_exl3_test.cu`): need a CUDA / HIP device.
- The plan's card step: an EXL3 DeepSeek pack on a 2-GPU NVIDIA box with `DS4_CHECK_ELASTIC=1`, memory at 262K vs
  1M equal, 2 chats, a 60K read - the runtime check of the `x3_lend` elastic take and its recent-slot bookkeeping
  (the check the report's races OQ says is reasoned, not run).
- A runtime A/B of `DS4_EXL3_LEND=1` with the elastic take on vs off (granules given and given back across turns,
  the recent slots refilled after), `DS4_CHECK_SWAPS=1` beside it.
- If nit 1 is not fixed first, one run with `DS4_LAND=1` on the 2-GPU EXL3 pack beside a short conversation would
  confirm the landing hole (a fault or a failed pull); at defaults it is not exercised.