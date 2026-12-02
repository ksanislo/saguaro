# I3 - Inkling 2 Mini: a multi-conversation read keeps its prompt (Saguaro 1.2.7)

Plan: `PLAN-i3-ik2-multi-keep.md`, working from the a2 parity re-audit's §4 (Inkling 2 Mini gaps).
The a2 report itself lives in an off-limits worktree, so step 1 re-extracted it from this repo's git
history (commit `ea56ad97d`, the a2 branch's own commit of it) into `ref/REPORT-a2-parity-127.md` -
the same move the a2 report itself describes for a1.

Both §4 code gaps are closed:

1. **M** - "a multi read still keeps nothing of its prompt - the multi READY says `pause` with no
   `keepread` on purpose (ik2_main.cu ~13972-13976): give multi a keep like DS4's."
2. **S** - "no `new_read=` / `read_ms=` fields (same as Hy4)."

(The third §4 item, the unmeasured 1M-class row, is a card/bench item - left to the manager.)

## What changed

### Step 2 - the multi read keep + the READY word (`62ec6a5e0`)

`src/ik2/ik2_main.cu`:

- New `keep_read_on()` beside `draft_snap_on()` (~:10548): `SAGUARO_IK2_KEEP_READ`, default **on**,
  the DS4-style switch (`SAGUARO_DS4_KEEP_READ`, `src/ds4/ds4_main.cpp:787-790`) - =0 drops both the
  keep and the word.
- The act loop's stopped-reader branch (:14406): the keep it ran for `PAUSE <rid>` alone (G9) now arms
  on a plain `STOP <rid>` too - `if (it->p0 > 0 && (it->pause || keep_read))` - the same one mechanism:
  the slot's device state stands at `r.p0` (every pass up to it ran whole, none half-run), hist/sig
  take the first `p0` ids, one snapshot is saved there, and the same prompt admitted again matches that
  end exactly and reads only the rest (`admit()` computes `cached` from the slot's kept prefix, the
  snapshot covers the case where the slot ran something between). The log line names the word
  ("stopped rid N in the read at ..." / "paused ..."). `slot_reset` (nothing kept) stays for
  `p0 == 0`, for a PAUSE before the first pass, and for a STOP with the switch off.
- Multi READY (:13985) prints `"READY %d stop pause multi=%d%s\n"` with `" keepread"` when the keep is
  on - the pair saguaro-ds4's multi line says. Solo is untouched (its `keep_n > 0 && (!drafter ||
  draft_snap_on())` gate is its own, and multi has no drafter and no `SAGUARO_IK2_KEEP=0` shape).

`serve/server.py` needed **no behavior change**: the `keepread` word already sets
`keeps_stopped_read` (:1738-1740), the multi line already got the flag from the `pause` rule (:1727),
and `Service._sliced` cuts multi reads with PAUSE via `can_pause + multi` (:6627-6643) - the word now
just says the truth for both cut words, including the user-cancel STOP path. Its two stale comment
blocks (which quoted the act loop's "nothing of its prompt is kept") were updated to the new shapes;
the P125l name-rule fallback for binaries predating both words still stands as written.

### Step 3 - `new_read=` / `read_ms=` on the PP lines (`5640c63db`)

`src/ik2/ik2_main.cu`, all three serve PP printfs (solo layer-major :14866, solo chunk :14890,
`--parallel` :14456) append QFN's key=value pair behind the positional fields, exactly as DS4
(`ds4_main.cpp:1792,1904`) and MM3 (`mm3_main.cpp:936,1685`) print them - `serve/server.py`'s
`_pp_read_fields` takes them off the tail on both the solo (:2418) and the rid-tagged multi (:2668)
path; an old server reads the positional fields exactly as before.

- `new_read=` = the read's own tokens from where it started (`p0+n-L` solo, `r.p0-r.cached` multi -
  the reused base never counts).
- `read_ms=` = the read's own running time: solo accumulates each pass in a local `read_ms` (nothing
  interleaves there, so it tracks `ms`); under `--parallel` a new `Req::read_ms` brackets each prompt
  pass, leaving out the waits between passes and the other conversations' decode steps (DS4's meaning:
  its `P.read_ms` across the feed runs).

### Step 4 - docs + the manager's card test (`5e208936e`)

- `docs/INKLING2.md`: the serving paragraph told the old pre-G9 shape ("`--parallel` says
  `READY <ctx> stop multi=N` and no word, since a stopped reader's slot is reset and its prompt
  dropped"); it now says `stop pause multi=N keepread` with the switch's meaning (it had also missed
  G9's `pause` word).
- `scratch/card-test-ik2-multi-keep.sh` (new, `-f` like the other scratch card tests): engine-direct,
  one resident-path card, `--parallel 2`. ON phase: READY must say `keepread`; a `GEN rid=1` of a
  ~20K-token prompt is STOPped once a PP passes CUT; the log must say "stopped rid 1 in the read at";
  the same GEN again (rid=2) must report the kept tokens as reused on its FIRST PP (field 7, within a
  chunk of the cut) and on its DONE, with `new_read=` / `read_ms=` on the lines. OFF phase:
  `SAGUARO_IK2_KEEP_READ=0` - no word, and the re-send starts from 0. `bash -n` clean; **never run
  here** (it loads a GPU model).

`CHANGELOG.md` gained both 1.2.7-draft entries.

## Files

| File | Change |
|---|---|
| `ref/REPORT-a2-parity-127.md` | new: the a2 re-audit, re-extracted from git history (`-f`) |
| `src/ik2/ik2_main.cu` | `keep_read_on()`, multi STOP keep, multi READY `keepread`, `new_read=`/`read_ms=` on all three PP printfs, `Req::read_ms`, comments |
| `serve/server.py` | comments only (the keepread-word block, the ik2 fallback block) - no behavior change |
| `serve/test_priority.py` | docstrings to the new shape; `test_the_three_engines_print_the_word_the_driver_reads` -> `..._words_and_fields_...`: pins the new multi READY format, the `keep_read_on()` gate strings, and both PP format strings |
| `serve/test_server.py` | `MayaOwnReadFields` docstring: Inkling joined the field family |
| `docs/INKLING2.md` | serving paragraph: the multi READY words as they are now |
| `scratch/card-test-ik2-multi-keep.sh` | new card test for the manager (`-f`) |
| `CHANGELOG.md` | two 1.2.7-draft entries |

## Tests run (all CPU; one module at a time; `python -m unittest`)

| Module | Result |
|---|---|
| `serve.test_priority` | 101 tests **OK** (run twice: after step 2 and after step 3) |
| `serve.test_server` | 216 tests **OK** (incl. `MayaOwnReadFields`: the fields' driver paths + the no-field fallback) |
| `serve.test_new_engines_ui` | **OK** (the ik2 INFO/READY pin family) |
| `serve.test_lost_read` | 3 tests **OK** |
| `serve.test_multi` | **OK** (the rid protocol, PP fields absent -> fallback intact) |
| `serve.test_fair` | 14 tests **OK** (defines the PausingEngine the priority tests ride on) |
| `tools.test_changed` | 11 tests **OK** (changed-paths -> engines map) |
| `tools.test_setup_ik2` | 58 tests **OK** (reads ik2_main.cu: flags/env it writes) |
| `tools.test_docs_new_engines` | 7 tests **OK** |
| `tests/ik2_cpu_test.cpp` | built with g++, run: **all passed** |
| `tests/ik2_tier_test.cpp` | built with g++, run: **ok** |
| `tests/ik2_plan_test.cpp` | built with g++, run: **ok** |

Nothing GPU was built or run: this container has no nvcc/hipcc, so **`saguaro-ik2` was not compiled
here** - the `.cu` edit was reviewed line by line and brace-balanced against HEAD (final depth 0,
same lexer profile). The serve-suite runs exercise `serve/server.py` as changed. The scratch card
test was only `bash -n` checked.

## Left to the manager (GPU)

- Build `saguaro-ik2` (CUDA and HIP) - it has not been compiled with this change anywhere yet.
- `scratch/card-test-ik2-multi-keep.sh` (BIN=..., MODEL=..., resident-path card): the whole
  multi-keep + PP-fields story on a card, on and off.
- The serve-level check with the real engine: a low multi-ik2 read cut by a normal request should log
  "the low prompt read continued: N of M tokens reused" with N the resumed PP's reuse field (not 0),
  and the Monitor's read-rate row should now take the engine's `new_read`/`read_ms` pair
  (`serve/test_priority`'s fake engines already pin that driver side).
- `scratch/card-test-lost-read.sh` (already in the tree) if the P124b read-continue shape is wanted on
  this engine as well as QFN.
- A T1 run (`tools/ci/check.sh`) on the ik2 multi config to catch anything the missing compile would
  have.
- The untouched §4 item: a 1M-class measured row (docs/SPEEDS.md, bench).

## Open questions

1. **A STOPped reader's DONE line**: IK2 reports the reuse the request got at admission in its cancel
   DONE (`done_line`'s `cached`, like solo's cancelled DONE), where DS4 reports the kept position
   (`DONE ... cancel 0 0 <keep> 0 0`). The continuation log reads the resumed read's PP reuse either
   way, so only the metrics row differs: as kept, a cancelled read that kept p0 counts `total - 0`
   tokens read even though p0 stand saved. Deliberately left at IK2's existing shape (minimal change,
   consistent with its solo side) - say the word and the multi `done_line` will report the keep like
   DS4 does.
2. **Switch coverage**: `SAGUARO_IK2_KEEP_READ` gates the multi keep and word only; solo keeps its
   own `SAGUARO_IK2_KEEP`/drafter gate (the DS4 switch spans both because DS4 is one path). Intended
   split, but a `=0` today does not silence solo's `keepread` word (it could not - the solo word has
   always been the solo keep's).
3. **DONE clocks**: DS4's DONE carries the read's own `read_ms`; IK2's DONE still shows the wall time
   from admission (solo `(now()-t0)`, multi `done_line`'s gen/ms). The new `read_ms` is only on the PP
   lines. Wanted for full parity?
4. The STOP keep shares the one `snaps` ring with the p_ms/finished-read snapshots, so a busy engine
   can recycle a kept cut's snapshot slot (a resumed read then lands on the slot's kept prefix from
   `S.hist` and, if the slot ran something between, re-reads from the deepest surviving snapshot).
   This is exactly the PAUSE keep's exposure since G9 - the STOP merely joins it.
