# Mac card (FIX-FIRST, `8bfc37841`, plus its FINAL update `54d62399a`) — the findings, worked one per commit

Branch `saguaro/q1-mp5-metal-yarn`. The card's opening instruction — merge dev first — is `11013ddb3`
(`saguaro/saguaro/qfn-first` in; dev's Apple libc++ fix for `engines/qfn/src/core/expert_source.cpp:262`
(the `std::atomic_ref<uint64_t>(const_cast<uint64_t&>(...))` form) arrives with it, which is also the first
hunk of the Mac's `MAC-FIXES.patch` — taken from dev, exactly as the update says). The merge's only test
failure was dev's own `MacContextG13` gate asserting the CLOSED menu that MP5 had already opened:
`ddc359508` restates it in the opened state (the menu reaches `QF.CONTEXT_MAX`, the trained row stands, the
elastic-stays-off rule holds). No GPU was run here: everything below is built-C++ or CPU-test; the GPU/Mac
runs are listed at the end for the manager.

## Finding 1 — `./saguaro.sh --parallel 2` on a QFN config died at start: "unknown argument: --parallel" — FIXED (`3269fb89e`)

What changed (`saguaro.py`):

- the start path no longer writes `--parallel` into a QFN config's engine args at all. New
  `apply_start_parallel(cfg, parallel)`: `cfg["parallel"] = N` (popped at 1 — `serve/qfn_engine.py`'s
  `parallel_args` then gives the engine no `--batch` and it answers one at a time), and a `--parallel` the
  args still carry — written there by the start path before this fix, which is exactly how the Mac's config
  got poisoned — is dropped, even at a start that gives no `--parallel`. The file is rewritten only when
  something actually changed.
- Not Metal-only, as the card says: the condition applies to every `is_qfn_config(cfg)`, and the pre-mp4 form
  (`and cfg.get("backend") != "metal"`) shows the CUDA / HIP start read the same broken line. `maya-metal`
  (GLM) keeps MP2's warn-and-refuse; glm / ds4 / mm3 keep `--parallel` in args — it is their engine's own flag.

The Mac's `MAC-FIXES.patch` reference for item 1 has the same semantics (pop the flag, set/pop the key); this
form adds the stale-args cleanup on a plain start and the rewrite-only-on-change, and tests it.

Tested (`tools/test_setup_qfn.py`, class `StartParallel`, 6 tests): the QFN start on **metal AND hip/cuda**
keeps the number, never the flag (`--batch` never appears either); `--parallel 1` pops the key; a config
poisoned by the old path is cleaned by a plain start, and the next `--parallel 2` lands clean; a plain start
keeps a written key; maya-metal still refuses while a GLM CUDA config keeps the flag. Driven through the
real `server_command` on a written config (build / calibration steps stepped around like `SetupFlow`'s).

## Finding 2 — `--parallel 2` at 262144 SEGFAULTED on the first two requests — FIXED (`07dede253`)

(a) `engines/qfn/src/program/generate.cpp`, the adaptive tier's `adapt` lambda: it now returns like its other
nothing-to-do cases when `host_res` is empty — no cache slots, no residency table, nothing to swap. That alone
stops the read past `host_res.data() + l * n_expert` no matter how the cache came to be 0.

(b) the fit must not starve the cache: new header `engines/qfn/include/strata/program/slot_fit.hpp` — a slot
session is carved only when, after its bytes, the card keeps the reserve floor (the 300 MiB `kSmallReserveMib`
of #496, pinned equal by the test) AND a working expert cache (the #496 minimum: the 256-token chunk's buffers
plus the 128 loan-kept slots, 1 otherwise). `generate.cpp` calls it **on Metal only** before each slot's
`cudaMalloc`: refused like a failed malloc — fewer slots, and at fit < 2 the existing "not two slot sessions
fit" line turns `--batch` off. Off Metal the loop is byte-identical (the clamp is `#if SAGUARO_GPU_METAL`; the
whole non-Metal diff is the guard line and one include).

The card's alternative ("on Metal the per-slot carve must not be the CUDA one — the window's own state sets are
~122 MB with the lazy K/V") is written into the header as the follow-up: making the Mac's slot sessions lean
means changing `session_bytes` / `session_init` carve semantics through code nothing in this worktree can
compile; the clamp is the half that is unit-testable here, and it keeps the 32768 layout the card PASSED.

Unit test of the fit arithmetic (the card asked for it): `engines/qfn/tests/program/qfn_slot_fit_test.cpp`,
registered in `engines/qfn/CMakeLists.txt` beside `qfn_metal_yarn_table_test`; 13 checks — Ken's own numbers
(slot 1 fits at 262K, slot 2 refuses, 0.36 GiB carves nothing), the lean slot refusing too, the 32K pair of
slots and a third still fitting, the `>=` boundary, `min_slots` 0 = one slot, unreadable sizes refuse, the
300 MiB pairing. Ran here: `scratch/qfn_slot_fit_test`, `-Wall -Wextra -Werror`, 0 failures.

## Finding 3 — YaRN 1M fails to start on the 32 GB Mac — FIXED via the card's second remedy (`bd24998bf`)

Chosen remedy: **the setup menu offers only contexts whose carve fits** (the card's alternative — making the
carve grow with the conversation — is engine work on the same uncompilable surface as finding 2's lean carve;
it stays open, said here rather than silent). What changed (`saguaro.py`):

- `QFN_METAL_CARVE_GIB_AT_256K = 6.56` + `qfn_metal_carve_gib(ctx)`: the measured line at 262144, linear in
  the ceiling (x2 = 13.0 measured, x4 = ~26 — over the ~26 GiB Metal share of 32 GB, hence
  "session state allocation failed"). `qfn_metal_context_fits(ctx, ram)`: at or below the trained 262144 always
  true (the pre-MP5 menu, unchanged), past it only where the carve fits the Mac's share less a 6 GiB keep.
- the menu offers only fitting sizes (a 32 GB Mac tops at 512K — the size the Mac session measured loads AND
  answers: the FINAL update's 300K needle at 512K PASSED, `FOUND` at 299,013 prompt tokens); `--context` past
  262144 is refused too — after the existing 64K-step guard — with the measured carve line, the engine's own
  stop quoted, and the top the Mac carries; the chosen size gets a carve line in the setup's output.
- `docs/METAL.md`: the intro and the MP5 section stop selling a flat 1M ("as far as the memory carries"); the
  "the 1M ceiling costs nothing at load" bullet is replaced by what is actually lazy (K/V, the rotation and
  M-RoPE tables — MP5 part 1 stands) versus what is not (the session carve); Ken's step is now 262144 /
  512K / both refusals on the 32 GB Mac, with the 1M variant said for 64 GB and up.

Tests (`tools/test_setup_qfn.py`): `MacContextMP5.test_the_card_fitting_a_32gb_mac_tops_at_512k_and_refuses_the_1m`
(fits 512K at 32 GB, 1M only at 128 GB; the 32 GB menu has no 1M row; the refusal names the engine's stop and
`--context 524288`; 512K still writes factor 2); the 1M-writes-the-triple test moved to the 128 GB Mac;
`MacContextG13`'s opened-gate test reads the fitting menu (32 GB: …512K; 128 GB: the 1M row).

## Finding 4 — METAL.md's BADM / BT "proof" is not in the engine log — FIXED, docs (`bb8b7fa5a`)

BADM / BT are the engine's `printf` control lines (read by `engines/qfn/serve/server.py`'s drain): neither the
engine log nor `./saguaro.sh --report` holds them, as the card found. The proof block now names the three
visible lines — `INFO ... batch_slots=2`, `strata metal: 2 batch slots answer from their own state sets`
(`window.cpp:882`, stderr), `saguaro batch: N windows, avg R rows` (`generate.cpp:15733`, stderr) — plus the
two streams advancing, and says plainly that BADM / BT run on the engine→server pipe and are the server's to read.

## Nits (the MP5 review's four, in `c5642ed0a` — fixed where cheap, said where not)

- **mscale `%.6g` / `%.6f` drift — FIXED** (`ee3ad1edd`): the Metal window's load line now prints mscale as
  `%.6f`, matching the engine's shared line (`generate.cpp:4355`, byte-identical still). One conversion
  character in the line MP5 added; still uncompiled here (no Metal-C++ headers).
- **prep-n_tok invariant** — said, not touched: it is an invariant *statement* about call order in the
  uncompilable `window.cpp`; there is no code change that provably enforces it from here, and a comment edit
  into that file buys nothing Ken's build cannot check.
- **`--rope-freq-base` under none** — left as the review filed it ("pre-existing"): the note at
  `generate.cpp:4302` names the knobs that are inert under none and the base genuinely survives there
  (`:4298-4300` — it is the rotation, not a scaling knob); widening that CUDA-visible sentence is not a fix
  round's business.
- **elastic refuse under none** — left: the Metal line at `generate.cpp:4323` prints the same honest sentence
  whether the resolved scaling is yarn ("stays in force") or none ("stays in force" = the plain table); a
  none-specific variant would fork a message MP5's review itself accepted.

## What was run here (CPU only, one module at a time — no GPU, no engine, no Mac)

- `tools.test_setup_qfn`: **172 OK (skipped=1)** — the module the card names (its `StartParallel` 6 + the
  fitting tests + the opened G13 gate). Then the other setup modules that touch the changed code paths, each
  once: `tools.test_setup_ds4` OK, `tools.test_setup_mm3` OK, `tools.test_setup_hy4` OK,
  `tools.test_setup_ik2` OK, `tools.test_setup_dash` OK (skipped=38), `tools.test_setup_tui` OK (skipped=14).
- `scratch/qfn_slot_fit_test` (new, `-Wall -Wextra -Werror`): 13/13 OK. `scratch/qfn_metal_yarn_table_test`
  rebuilt and rerun: 0 failures.
- `generate.cpp` `-fsyntax-only` through `metal_compat` (`-DSAGUARO_GPU_METAL=1 -Wall -Wextra`): the same two
  pre-existing warnings (the `w`, the shim's 704 case), none new. NOT compiled here: any `.metal` file,
  `window.cpp` (the nit is a format character only), and the Metal arms in `generate.cpp` — Ken's first Metal
  build gates them, as every MP round. `py_compile` clean (`saguaro.py`, `engines/qfn/serve/server.py`);
  `serve/qfn_engine.py` untouched (no `server.py` change → no re-extract).

## Left to the manager (GPU / Mac runs — none possible in this worktree)

1. Rebuild the Metal engine; `./saguaro.sh --parallel 2` at `--max-context 32768`: starts (no
   "unknown argument"), config carries `"parallel": 2` and NO `--parallel` in args, both streams advance, the
   three visible proof lines (finding 4) — and Ken's poisoned config self-cleans at its first start.
2. `--parallel 2` at 262144 on the 32 GB Mac: the engine says "slot 1's session would leave the expert cache
   no room to work" (or the fewer-slots line), then `--batch is off`, and answers one at a time — no segfault
   at any context. `--parallel 2` at 32768 still runs both slots.
3. `--setup --context 1048576` on the 32 GB Mac: refused before the build with the carve line and
   `--context 524288`; `--context 999999` still refused by the step guard; `--setup --context 524288` writes
   the triple (factor 2) and starts; the needle bench (`tools/needle_bench.py --lengths 300k --depths 90`)
   reproduces the PASSED result.
4. On a 64 GB+ Mac: the menu's 1M row offered, `--context 1048576` accepted, 1M loads (carve ~26 GiB fits).
5. CUDA / HIP QFN: `./saguaro.sh --parallel 2` (and `--parallel 1`) against a CUDA config — same rule, now
   tested on CPU only here.
6. Ken's first Metal build + `ctest --test-dir build-metal` (it compiles the findings 2 / nit edits;
   `qfn_slot_fit_test` and `qfn_metal_yarn_table_test` ride the same CMake block).
