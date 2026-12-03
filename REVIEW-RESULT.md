# REVIEW-RESULT - X9 DeepSeek drafter (c13dfb56..HEAD: 771013edc, 02e726cab, cdb2111f9)

Verdict: **MERGE-WITH-NITS**

No correctness bug found. Nothing here blocks the merge; the nits are hardening and wording.
The two code steps match the plan and the report; the manager's GPU list is complete and matches the
plan's card-test split; no GPU was touched by the branch or by this review.

## What was checked and passed

- **OFF = today, byte for byte** (`DS4_STREAM_SHARED` unset): the cost-model candidate block and the
  `if (k.ok() && !off && ln_force.empty())` gate moved *verbatim* under `else` (ds4_model.cu:18068-18078,
  18102); the new members `ln_win_shared` (getenv only) and `wsh` (trivially constructed) have no
  observable effect off; the `lane_alloc` INFO is guarded by `ln_win_shared > 0` (ds4_model.cu:17749).
  Step-3 `ds4_alt_drafter()` returns None unset and `set_up_ds4`'s `(ds4_alt_drafter() or
  ds4_quant_drafter(quant))` (saguaro.py:7617) is then exactly the old call: path for path unchanged.
- **The ON rule** matches plan and report: tokens per expert with twice-through-once (ds4_win_shared.hpp:29-44,
  against the pick encoding `{e, t * kPicks + i}` written at ds4_model.cu:17471), most-shared first
  (ds4_win_shared.hpp:43), threshold prefix capped at `min(D.slots, ln_win_max)` — the same cap the
  cost model uses (ds4_model.cu:18094 vs 18104) — single-use below the threshold never stream, the
  picks themselves are untouched, and no stream when `!k.ok()`, `DS4_STREAM_FORCE` or the whole-step
  turn (`tok_ab.verdict < 0 && !ln_zc`, ds4_model.cu:18093). `ln_win_shared` clamps 1->2 and N->kWin
  (ds4_model.cu:2167-2172). Constants agree: `kWinSharedPicks = 8` == `kPicks`, `kWinSharedMaxTok = 16`
  == `kWin` (ds4_kernels.cuh:22-23); all pick indices < `kPullEnt = 16*8` (ds4_pcie.cuh:18), so `went[]`
  stays in range as before. `went`/`land_dst`/publish bookkeeping (ds4_model.cu:18112-18145) is shared
  code, unchanged.
- **Locks, threads, line interleaving:** `wsh` is touched only inside `lane_take_win` (ds4_model.cu:18095-18100),
  reached only from the single service thread (`service = std::thread(... serve_lane())`, ds4_model.cu:5747-5749;
  the only call site is ds4_model.cu:17517) — no data race, no new lock, and no nesting: the nearby
  `sk_auto.mu` guard (ds4_model.cu:17492) is closed before the call. Both new log lines are whole-line
  single `fprintf`s to stderr, the file's existing style (cf. ds4_model.cu:18045).
- **Generated file:** the diff touches no `serve/`, no `engines/`, not `serve/qfn_engine.py` — the extractor
  owes nothing; nothing was hand-edited.
- **Tests exercise the change:** `ds4_win_shared_test.cpp` really checks the header the engine uses
  (grouping incl. twice-through-once, threshold prefix, cap incl. 0/1 slots, histogram incl. the last
  bucket and the capped counter), registered in the CPU `MAYA_BUILD_TESTS` block (CMakeLists.txt:375-378).
- **Setup step 3:** the alt branch mirrors the existing own-drafter branch shape exactly
  (saguaro.py:6786-6793 vs 6794-6801); a complete local pair is taken as it is, nothing downloads by
  itself (only `offer_download` on an incomplete set), an unknown name `fail`s instead of quietly using
  the 8 GB one (saguaro.py:6771-6773); the pack's `mtp.*` source switches with `dj` (saguaro.py:7616-7619);
  no download happened in the run. The manifest addition is additive (`maya / drafters`); every consumer
  reads named keys only (saguaro.py:6540, 6562-6568, 6749-6750), nothing iterates `maya`'s keys.
- **Paths / secrets:** nothing outside the repo; the manifest's sha256 pins are public integrity hashes,
  not secrets; commit messages carry no Co-Authored-By / Claude-Session / Assisted-by lines (checked);
  commits are per step (step 1 legitimately has none — nothing to change, explained in the report).
- **GPU:** none used here. The report's manager list (CUDA sm_61/P40 + HIP builds, off-identity serving
  check, the STREAM_SHARED card rows, the xs2 acceptance/speed at DRAFT_COST=1) covers exactly the plan's
  card-test half, including P40-first-class.

## Tests re-run by this review (CPU only, one at a time, per the plan's named modules)

| Module | Result |
|---|---|
| `tests/ds4_win_shared_test.cpp` (g++ -std=c++17 -O2 -Wall -Wextra, scratch/) | OK, no warnings |
| `ds4_mx_rows_test` (g++ harness: its .cpp + src/ds4/ds4_gguf_cpu.cpp + src/kernels/cpu/portable.cpp) | OK — "74392 values compared, 0 differ (18117 NaN = NaN)", exactly the report's line; step 1's "already on dev" claim verified on this AVX1 box |
| `tools/test_setup_ds4.py` | OK — 84 |
| `tools/test_settings_doc.py` | OK — 5 |
| `tools/test_maya_own_quants.py` | OK — 36 (1 skip) |
| `tools/test_setup_download.py` | OK — 2 |
| `tools/check_hip_compat.py` | OK (the tool's own `<string>:1` SyntaxWarning from its eval at check_hip_compat.py:156 predates this diff — the tool is untouched) |
| `python -m py_compile saguaro.py` | OK |

## Findings by severity

Low (hardening / wording — none blocks merge):

1. **Untied duplicated constants** — `kWinSharedPicks = 8` / `kWinSharedMaxTok = 16` in
   src/ds4/ds4_win_shared.hpp:21-22 must track `kPicks`/`kWin` (src/ds4/ds4_kernels.cuh:22-23), but
   nothing enforces it: the header is standalone (its test cannot include the CUDA header), and
   `win_shared_experts` would silently misgroup tokens if routing's pick count changed. Add
   `static_assert(kPicks == kWinSharedPicks && kWin == kWinSharedMaxTok);` in ds4_model.cu next to
   ds4_model.cu:2165, where both spellings are in scope.
2. **Untested env parsing** — `win_shared_n()` (src/ds4/ds4_model.cu:2167-2172): the 1->N=2 mapping, the
   kWin clamp and `atoi` junk -> off live in the engine and no test covers them. They are pure logic;
   moving the parse into ds4_win_shared.hpp would let ds4_win_shared_test cover them.
3. **`text()` buffer headroom** — `char b[96]` (src/ds4/ds4_win_shared.hpp:80): with four 13+-digit
   int64 counters (years of windows at high rate) the first snprintf truncates — safe (snprintf never
   overflows) but the histogram would fall off the INFO line. Bump the buffer or format counters into
   the string incrementally.
4. **INFO before the lane guard** — src/ds4/ds4_model.cu:17749-17752 prints the switch whenever
   `ln_win_shared > 0 && pk.gguf`, even when `DS4_STREAM=0` / `!moe_token_path` / `sync_decode` turn the
   whole lane off two lines below: the log can name a switch that never applies. Harmless as INFO (the
   in-code note admits it), but placing it after `lane_alloc`'s guard would be truer.
5. **xs2 override is broader than documented** — `ds4_quant_drafter` guards `quant not in DS4_MAYA`
   (saguaro.py:6747-6748); `ds4_alt_drafter()` (saguaro.py:6760-6778) has no quant guard, so
   `SAGUARO_DS4_DRAFTER=xs2` also replaces the drafter for non-maya DS4 GGUF setups (unsloth/orcarouter),
   while docs/SETTINGS.md ("for any Maya quant") and the plan say maya. Almost certainly harmless
   (drafter of the same model family), but either widen the doc row or add the guard.
6. **CHANGELOG wording** — the entry's "the split's A/B checks ... stay as they are" can be misread:
   with the switch ON the split's `lane_ab` verdict no longer gates the window (by design,
   ds4_model.cu:18087-18093). The interaction is stated correctly in REPORT (interactions, open question 3)
   and SETTINGS; a clause in the CHANGELOG line would close the gap.

Informational:

7. The ON-interaction (ignore the split's A/B verdict, respect `tok_ab`/`DS4_STREAM_FORCE`/slots) is a
   disclosed design choice (REPORT open question 3) and self-consistent with the OFF gate's shape; fine
   to merge as-is, cheap to change if the manager's card rows ask.
8. `docs/PERF-LEDGER.md` / `logs/strata/` are absent from this worktree, so the plan's "read the ledger"
   step could not be checked here — the report already flags it; X9's ledger rows belong there once the
   cards speak.
9. Step 1 (AVX1 MXFP4 rows) genuinely predates the branch (c647cb8d1, ancestor of the base) and re-runs
   bit-identical on this box (table above); the report's float-`mx_cpu_rows` reading question stands but
   does not affect the engine's lane either way.
