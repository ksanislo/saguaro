# FIX-REPORT - addressing REVIEW-RESULT.md (S7, MiniMax parks/restores off the serve thread)

The one FIX-FIRST finding (H1) is fixed and pinned by a test; the two cheap nits (L1, L2) are fixed in
the report; M2 is environment-bound (no GPU, no ROCm on this box) and is recorded rather than fixed.
Each fix is its own commit, on top of the review's baseline `b72741b83`.

Commits (newest first):

| commit | finding | file(s) |
|--------|---------|---------|
| `f1fa4998d` | M1 / M2 (record) | `REPORT-s7-mm3-park-offthread.md` |
| `f02c58e0f` | L2 | `REPORT-s7-mm3-park-offthread.md` |
| `afe77b751` | L1 | `REPORT-s7-mm3-park-offthread.md` |
| `01d1ab7d7` | M1 | `src/mm3/mm3_meta.hpp` (new), `src/mm3/mm3_main.cpp`, `tests/mm3_park_test.cpp`, `CMakeLists.txt` |
| `4291addb6` | H1 | `src/mm3/mm3_main.cpp` |

## H1 (HIGH) - `Park::toks_off` was 8 bytes too far - FIXED

`src/mm3/mm3_main.cpp` now sets `p->toks_off = img + fmt.toks_off()`, and `MetaFmt::toks_off()` is
`24 + ident.size()` - the `.meta`'s tokens begin after `magic(8) | il(8) | ident | nt(8)`, exactly as
the review derived and as its `scratch/meta_check.cpp` showed. The first two tokens are no longer
skipped and the trailing `kMagic` is no longer read as the last two, so `commit()` stores the parked
conversation's real tokens, `save()`'s duplicate-park check and `load()`'s wait-for-a-parking-conversation
match against them, and a later `load()` measures the shared prefix correctly and reads the right number
of rows of the (always byte-correct) `.bin`.

The fix is not a lone literal: the layout moved to `src/mm3/mm3_meta.hpp` (`mm3::MetaFmt`, see M1), so
the offset the park reads its tokens from and the bytes the worker writes are the same definition - the
arithmetic that drifted at the call site is gone.

## M1 (MEDIUM) - the meta / token offset was unpinned by any test - FIXED

A SlotStore-level test is not buildable without a `Model` (hence a GPU), so the host-only half of
SlotStore's `.meta` handling moved into `src/mm3/mm3_meta.hpp` (the same shape as the other testable
mm3 headers: `mm3_slots.hpp`, `mm3_kv_host_growth.hpp`, `mm3_lane_plan.hpp`) and `SlotStore` calls it:

- `MetaFmt::bytes(n)` = `32 + ident + n*4` (was `SlotStore::meta_bytes`),
- `MetaFmt::image(at, toks)` - the bytes staged behind a park's state image (was `meta_image`),
- `MetaFmt::read(istream|path, toks)` - the folder's reader at start-up (was `meta_read`),
- `MetaFmt::toks_off()` = `24 + ident` - new, and what `Park::toks_off` is built from.

The inline save's own six `f.write` calls were the same layout spelled a second time; they are the same
`image()` now, so the format has one definition and the OFF path still writes the same bytes (same
fields, same order, one `write` instead of six).

`tests/mm3_park_test.cpp` grew `meta_rules()` (host-only, no GPU, no files): the bytes as the folder has
always held them (two magics, `il`, `ident`, `nt`, the tokens), `bytes(n)`, every token read back from
`block + img + toks_off()` first-to-last with nothing of the trailing magic among them, the round trip
through the reader, and a foreign identity or a file cut short refused. Verified red/green: with
`toks_off()` temporarily set back to `32 + ident` the test fails; at `24 + ident` it passes
(`scratch/build-red.log`, `scratch/build-green.log`).

## L1 (LOW / NIT) - "no allocation per park on the hot path" overstated - FIXED (report)

`REPORT-s7-mm3-park-offthread.md` step 3 now says what is gone (the conversation's own bytes: arena,
block slots, job `plans`, the grown-once `ic_scratch` / `tag_scratch`, all opened or reserved once) and
what a park still makes - the `Park` and its `SlotStore::parks` node (`mm3_main.cpp:665`, `:632`), one
`shared_ptr<Entry>` and two `std::function`s in the queue (`mm3_park.hpp:194-195`, `:212`). No code
change: those are bytes of bookkeeping beside the gigabytes the old path allocated, and pooling them
(a free list of `Park`s, a small-vector job queue) would add state for no measurable gain - the copy
itself allocates nothing.

## L2 (LOW / NIT) - a background park's NOTE lands on a later request - FIXED (report), behaviour kept

The behaviour is deliberate and stays: the worker prints nothing, so the serve thread prints the NOTE
when it reaps, and every request passes `await_cache` (`mm3_main.cpp:552-556`) - which is also what
returns the finished park's pool block promptly. Printing it from the worker would put another thread on
the protocol stream, which the plan forbids. The report's step-4 bullet now states plainly that the
`saved a conversation ...` line lands on the next request through `await_cache` rather than the one that
triggered the save (wording, arguments and the one-thread stream unchanged), so the manager's card test
knows what to expect. The stale `reap():562-578` citation in the same bullet was refreshed to `:535-548`.

## M2 (MEDIUM) - the CUDA park path and HIP unexercised here - NOT FIXABLE IN THIS WORKTREE

No GPU and no ROCm on this box, so `mm3_model.cu`'s `park_*` / gate / `park_done` waits and the HIP
build cannot be run here; `mm3_lane_test` SIGILLs (AVX2-less CPU, sources untouched). What was re-done
after the fixes: `ninja maya-mm3` for sm_75 in `scratch/b-sm75` (clean, no warnings - `mm3_main.cpp` +
the new `mm3_meta.hpp`), and `tools/check_hip_compat.py` still passes; `tools/hip_syntax_check.py` needs
a ROCm install (`SAGUARO_HIP_SYNTAX_ROCM` unset here), so that stays the ROCm box's job, as the report's
open question 1 says. The fix round touched no `.cu` file, so nothing about the gate or the waits changed.

## Tests run (the plan's modules, one at a time, `ctest --test-dir scratch/b-sm75 -R '^<name>$'`)

`mm3_park_test` Passed (now with `meta_rules()`), `mm3_slots_test` Passed, `mm3_lane_plan_test` Passed,
`mm3_kv_host_growth_test` Passed, `mm3_sampler_test` Passed (42.5 s). `mm3_lane_test` not run (AVX2
SIGILL, sources untouched); GPU tests not run (no GPU). `serve/` was untouched, so `serve/qfn_engine.py`
owes no re-extract. Everything stayed inside the worktree; logs and the red/green probes are under
`scratch/`.
