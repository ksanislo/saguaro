# REPORT - S3: saguaro top CONTEXT row "parked ×-" when nothing is parked

## What changed

The CONTEXT row's parked slot in `tools/saguaro_top/view.py` (`_sec_memory`) rendered
`"     - parked ×- "` when `/metrics` carried no parked conversations: `compact(None)` put a lone
`-` in the token slot and the `×{count}` tail fell back to `-`. It was already the same width as
the populated slot (`2.22M parked ×9 `), just ugly and ambiguous.

The slot is now one named variable that picks the string as a whole: with anything parked
(`conversations` or `tokens` non-zero) it renders exactly as before, and when nothing is parked it
renders the clean fixed-width `0 parked` padded to the same 16 cells, so VRAM/RAM/free columns
never move (the docstring's fixed-slot / `-`-for-not-applicable rule). The `show_free` gate and the
context bar are untouched. No golden changed: the mangonel fixture has 9 parked conversations, so
the populated path — and all 36 goldens — render identically; `SAGUARO_TOP_GOLDENS_UPDATE=1` was
not needed.

Rendered before/after (120x40, none/ascii):

    353k RAM     - parked ×- 7.88M free   (reported)      →  the fixture:
    1.32M RAM 2.22M parked ×9  4.56M free   (unchanged)
    1.32M RAM 0 parked         4.56M free   (was: "    - parked ×- ")

## Files

- `tools/saguaro_top/view.py` - the parked slot in `_sec_memory` (4 lines replaced by 5).
- `tools/saguaro_top/test_view.py` - new `Parked` class: the mangonel fixture with the context's
  parked figures set to none/zero (`{}`, nulls, zeros), at 120x40 and 200x60, asserting the row
  carries `0 parked`, never `×-` or `- parked`, and keeps the base row's width and the column of
  ` free`.
- `scratch/parked_repro.py` - untracked scratch repro of the bug (not committed).

## Tests

- `python -m unittest discover -s tools/saguaro_top -t .` (the plan's command, via
  `/opt/llm/saguaro/.venv/bin/python`): 77 tests OK before the change, 78 tests OK after
  (the new `Parked.test_no_parked_conversations_get_a_clean_slot`).
- Only tools/saguaro_top's tests were run; nothing else in the repo was touched, no servers, no
  GPUs.

## Commit

- `456d062d3` on `saguaro/q1-s3-top-parked-nit`: view fix + render test.
- this report, committed separately.

## Open questions

- The plan offered `parked –` (en dash) as the alternative wording; `view.py`'s docstring says
  `-` sits in the slot when a value does not apply, so the ASCII-hyphen-friendly `0 parked` was
  chosen - truthful for tokens=0/none and consistent with the docstring's `-` rather than `–`.
- The payload shape that produced the report (parked conversations absent) is not pinned by a
  checked-in fixture; the new test builds it by mutating `metrics-mangonel.json` in-test, like
  `mutate()` does. A second golden set for that payload would triple the golden count (36 more
  files) to pin one phrase in one row, so it was left out.
- A contradictory payload (parked `tokens` > 0 with `conversations` 0/none) still shows
  `2.22M parked ×- ` by design; the gate is `tokens or conversations`, so no token count is ever
  hidden behind `0 parked`.
