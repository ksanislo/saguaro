# FIX-REPORT-port-df2-suffix — responses to REVIEW-RESULT.md (Strata #9326 (a)+(b) port, verdict FIX-FIRST)

Unattended run. Input: `REVIEW-RESULT.md` (read, uncommitted per the house convention) against
`PLAN-port-df2-suffix.md` / `REPORT-port-df2-suffix.md` at `d08a2c6026`. The review's one FIX-FIRST finding
(F1) is fixed, plus the two cheap nits (N1, N3); N2/N4/N5 are disclosed with reasons (output cannot move on
any of them — verify is exact for any draft), N6 is the review's own observation, already disclosed. Three
fix commits, named paths, one per fix, no attribution lines:

| commit | finding | change |
| --- | --- | --- |
| `7d069a5c57` | **F1** (High) | `engines/qfn/src/core/dflash2.cpp:673` — `cudaGraphUpload(slot, cs_)` |
| `9bd692744e` | **N1** | `engines/qfn/src/core/dflash2.cpp:485` — the band-on log gated on `head_row_bytes_ > 0` |
| `6d35a41392` | **N3** | `engines/qfn/src/program/generate.cpp:29916` — `(S_mtp > 1 \|\| S > 1)` on the copy-ahead skip |

The diff over the reviewed tip is +6/-4 in two files. No header, kernel, test, doc or generated file changed;
`serve/qfn_engine.py` untouched. Nothing outside the worktree was read, listed or written; temp output is
under `scratch/port-df2-suffix/`.

## F1 (High) — FIXED: `capture()` uploaded `exec_[n]` but instantiated `slot`

**The fix (commit `7d069a5c57`):** `engines/qfn/src/core/dflash2.cpp:673` now reads
`cudaGraphUpload(slot, cs_)` — the review's one word. `capture()` selects `slot = use_band ? exec_[n] :
exec_full_[n]` (:642) and instantiates into `slot` (:667); it now uploads the handle it instantiated, which
is valid on every path that reaches the line (the instantiate succeeded, or the function returned at :670).

**What it restores, arm by arm (the review's three cases):**

- **Switch OFF (the default, the shipped state):** every capture goes to `exec_full_` (`prep_full` at :688,
  the `use_band` predicate false at :641), so `exec_[n]` is always null. The port was issuing a failed
  `cudaGraphUpload(nullptr)` per capture, swallowed at :673, whose sticky last-error state the next
  capture's first `check` (`df2_rope_table`, dflash2.cu:851-853) could pick up — failing `record_context`,
  `prepare()`, and `use_df2 = false` behind a misleading "dflash2 kernel rope_table" line (generate.cpp's
  :29502-29512): with the switch off, `--draft dflash2` would have stopped enabling DFlash2 at all on a real
  card. Each captured graph is now pre-uploaded with its valid handle, the base's call sequence
  (instantiate → upload → sync) restored for the OFF arm.
- **Switch ON, band active, mid-vocab fallback round:** the round captures `exec_full_[n]` and now uploads
  `exec_full_[n]` — the graph it is about to launch (`draft()`'s pick at :720) is pre-uploaded; no wasted
  upload of a band graph, no first-launch latency on the fallback graph.
- **Switch ON, band inactive via `head_row_bytes_ == 0` / static vocab file:** same as the OFF arm — the
  captures go to `exec_full_` and upload valid handles (the null-handle failure is gone).

**Verification here:** host syntax `g++ -std=c++20 -O0 -fsyntax-only -DSAGUARO_HAVE_DFLASH2=1` over the
Metal-stub shim → rc 0. The review's note stands: no check on this host can catch a CUDA-call-sequence
defect (no toolkit), so the first real exercise is the manager's — the OFF-arm DFlash2 enable check and the
bit-identity arms, listed below.

## N1 — FIXED: the band-on log claimed a mode the round does not use

**The fix (commit `9bd692744e`):** `engines/qfn/src/core/dflash2.cpp:485` — the review's first option:
`if (vocab_band_.active() && head_row_bytes_ > 0)`. The band's run predicate everywhere else
(`record_block` :604, `capture` :641, `draft` :719) requires `head_row_bytes_ > 0`, and `bind_raw` sets it
to 0 for a head type `native_mmvq_weight_bytes` cannot stride (:371-377); the log now fires exactly when
the band can run. The static-vocab-file case needs no gate: `Df2VocabBand::from_env_str` returns an
inactive band when `has_static_vocab_file` (dflash2_vocab_band.hpp:75), so `active()` is false there and
the line never fired. Edge-case only, as the review says (the Qwen4 pack's head types all stride); the
normal bind log (:495-497) is unchanged, so a refused band is still visible through the head's row count.

**Verification here:** host syntax (as F1) → rc 0. On-card: the §7.3 bind-log arm is unaffected for Qwen4
(the gate is true there); a hypothetical non-stridable head would now log no band line — correct.

## N2 — NOT FIXED (disclosed): the double `sfx.propose` advances the re-lock `cursor_` twice

`SAGUARO_BURST_EDIT=1` + `SAGUARO_DF2_FASTDRAFT=1`: `sfx.propose` runs at the skip check (generate.cpp
:29918 post-fix) and again at the resolution (:30022 post-fix) on the same history, and `cursor_ =
best_end` (suffix_drafter.cpp:104) advances on each — the second propose's re-lock bonus is scored against
the first's lock, so the draft-source selection can differ slightly from the single-propose flow.

**Why not fixed:**

- **No output impact** — the review classes it as draft-source selection (speed/acceptance) only; verify is
  exact for any draft. It is an optional rider (the review's N1-N5 framing).
- **Both candidate fixes change more than the nit.** (a) A cursor-preserving peek API on `SuffixDrafter`
  adds a method whose re-lock scoring semantics the unit tests pin (`suffix_drafter_test.cpp`'s burst
  cases) — a new public surface for a speed nuance. (b) Reusing the skip check's `(k, sfx_match)` at the
  resolution is wrong: the resolution must re-propose because `policy.burst_active()` can flip between the
  two calls (`policy.observe` runs in between) — that flip is precisely report §6.12's one live case for
  the `!take_copy` undo path, and the second propose's bonus scoring reflects the updated burst state by
  design. Caching would silently narrow §6.12.
- **The configuration needs two non-default switches** (`SAGUARO_BURST_EDIT=1` and
  `SAGUARO_DF2_FASTDRAFT=1`), and the extra cost is one hash-lookup propose per skipped round — negligible
  beside the DFlash2 forward pass the skip saves.

Left as the review left it: an observation with no output impact; the §7 greedy-identity arm for the
configuration is listed below for the manager.

## N3 — FIXED (with a refined guard): the skip is pure wasted work under a degenerate `--spec 1`

**The fix (commit `6d35a41392`):** the skip condition at `engines/qfn/src/program/generate.cpp:29916`
gains `(S_mtp > 1 || S > 1)` — the review's `S_mtp > 1` guard, refined by one disjunct. Why the refinement:

- The review's case is exact when `S == 1` (plain `--spec 1`, no `SAGUARO_BURST_WIDE`): `S_mtp = 1`, the
  copy branch computes `t = min(S_mtp, k+1) = 1` and `t > 1` fails (suffix_copy.hpp:55-56), and the
  policy branch cannot fire either — `policy.choose` is built on `S` (:29815) with `max_t_ = 1`, so its
  width loop runs to `cap - 1 = 0` and `t_full = 1` never exceeds `p.t = 1` (draft_policy.cpp:212-245).
  The resolution can never take a copy → the skip is pure wasted work (two proposes + the draft it deferred,
  instead of one propose + the draft).
- But when the wide-window cap `S > 1` and `S_mtp == 1`, the policy branch **can** take a copy
  (`policy_lookup && policy_t > 1`, suffix_copy.hpp:51-52, widths up to `max_t_ = S`). The review's literal
  `S_mtp > 1` would suppress the skip there too — losing a legitimate saving in a (doubly degenerate)
  configuration the finding does not name. `(S_mtp > 1 || S > 1)` suppresses the skip exactly when no copy
  can ever widen the window (`S == 1 && S_mtp == 1`), and changes nothing else.

**Impact:** the OFF path is untouched (`df2_fastdraft` false short-circuits). Output is identical in every
case — the guard only decides *whether the skip fires*, and the verify window decides the tokens either way
(the review's "no correctness impact"). Under the named configuration the round now drafts through the
normal DFlash2 path with one propose instead of two.

**Verification here:** host syntax, both arms — `generate.cpp` with and without `-DSAGUARO_HAVE_DFLASH2=1`
→ rc 0 ×2 (the guard sits inside the `SAGUARO_HAVE_DFLASH2` block). The pure gate helpers are untouched;
`suffix_copy_test.cpp` covers no generate.cpp wiring. On-card: the `--spec 1` + suffix + FASTDRAFT arm is
listed below, re-framed for the guard.

## N4 — NOT FIXED (disclosed): the `!take_copy` undo path prices the window from stale probabilities

generate.cpp:30047 post-fix (`!take_copy` branch): the undo refreshes `dprob` from `df2.draft()` after `T`
was already computed (:30006-30010 post-fix, the `--draft-conf`/`--spec-min-p` cut) from the previous
generation's probabilities; the normal flow would price the deferred draft's own probabilities.

**Why not fixed:**

- **The review itself calls the path effectively unreachable** — report §6.12: `!take_copy` fires only when
  `SAGUARO_BURST_EDIT`'s re-lock flips the proposal between the skip check and the resolution; under the
  single-key design the skip's gate and the resolution's re-check pass on the same proposal otherwise.
- **The fix is a restructuring, not a rider.** Pricing the deferred draft's probabilities means re-running
  the `T` derivation (the `draft_conf` chain, the `spec_min_p` cut, `chain_rows`, the policy) after :30047
  — duplicating or factoring the :29985-30010 block on a path that never fires under default settings.
- **No output impact** — acceptance/speed nuance only; `T` sets the window's width, verify decides the
  tokens.

Disclosed here; if the manager's §8.7 burst A/B ever exercises the undo path on a card and the window
pricing shows, the follow-up is to move the `T` derivation behind the resolution (one shared helper).

## N5 — NOT FIXED as code; the interaction is spelled out here (the review's own remedy)

The review's finding is a disclosure gap, not a defect — "Output identical either way" — and its remedy is
to spell out the `spec_min_p`/`draft_conf` interaction. Spelled out:

- The `take_copy` resolution (generate.cpp:30034 post-fix) sets `T = scd.window_t` — the policy's width
  when `policy.choose` picked a lookup window, else `min(S_mtp, k+1)` (suffix_copy.hpp:47-58) — without
  consulting `o.draft_conf`, `o.spec_min_p`, `chain_rows` or `t_cycle`. Report §1 discloses the
  "no DraftPolicy veto" half; this is the other half.
- **Why the copy window bypasses the width cuts is structural, not an oversight:** `draft_conf` /
  `spec_min_p` cut `T` by multiplying the selector's draft probabilities (`dprob`, generate.cpp:30006-30010)
  — a copied continuation has no draft probabilities (it is history, not a neural draft), so there is no
  chain to cut by. Honoring the cuts would mean either re-drafting (defeating the saved pass) or inventing
  probabilities the copy path does not have. Letting the policy veto the copy window is exactly what the
  mechanism is built not to do (suffix_copy.hpp:42-46: "without letting DraftPolicy veto the saved
  DFlash2 pass"). `t_cycle`'s override has the same "the copy takes the window" semantics.
- **Output is identical either way** (verify is exact; `T` only sets the window's width), so a code change
  here would be a pure speed/acceptance bet on a draft-side-only mechanism — not worth the risk under a
  review that grades the port's fidelity. Disclosed instead.

## N6 — no action (the review's observation, already disclosed)

With the switch OFF the graphs live in `exec_full_` instead of `exec_` (dflash2.cpp:642): same kernels, same
order, report §1 states it; the destructor frees both tables (:52-55); `exec_` stays empty when the band is
off (harmless). The review's only behavioural delta on the OFF path was F1's failed/swallowed upload —
fixed above, so the OFF path is today's call sequence again.

## Tests run here (the plan's off-card list, CPU only — nothing GPU was run)

- `tools/test_settings_doc.py` → **5/5 OK** (`/opt/llm/saguaro/.venv/bin/python`).
- `tools/test_repeatable_switches.py` → **5/5 OK** (same interpreter).
- **Host syntax** (`g++ -std=c++20 -O0 -fsyntax-only` over the Metal-stub shim
  `engines/qfn/metal/include/metal_compat`, the report §5 methodology): `core/dflash2.cpp`
  (`-DSAGUARO_HAVE_DFLASH2=1`) **rc 0**; `generate.cpp` with **and without** `-DSAGUARO_HAVE_DFLASH2=1`
  **rc 0** ×2 (the no-DFLASH2 arm re-proves the guard keeps the Metal/SYCL shape compiling; the defines the
  compile database supplies — `STRATA_VERSION`, `CUDART_VERSION` — are passed as the build would).
- **The two unit tests are unaffected by these fixes** — their sources and the code they cover
  (`suffix_copy.hpp`, `dflash2_vocab_band.hpp`) are untouched by the diff (+6/-4 in two `.cpp` files); per
  the run rule ("run ONLY the test modules the plan names") they were neither rebuilt nor run; their first
  run stays the manager's (report §7.2).
- **Not run, by the host's shape** (the report §5/§7.1 stand): no nvcc / hipcc / ROCm here, so the CUDA
  (sm_75 / sm_61) and HIP (gfx1201) builds and `tools/hip_syntax_check.py` are the manager's; the review's
  note that F1 is exactly what the no-GPU gap hides is why the OFF-arm enable check below is first.

## GPU tests left to the manager (nothing GPU was run here)

The report's §7 batch stands in full (build sm_75/sm_61/gfx1201, the two unit tests' first run, the Qwen4
run, greedy identity, speed A/B, copy-ahead workload, band fallback, Flash-Next regression, VRAM), plus the
review's three, re-framed for these fixes:

1. **OFF-arm DFlash2 enable (the F1 regression, first):** `SAGUARO_DF2_QWEN4=1` with
   `SAGUARO_DF2_FASTDRAFT` unset, `--draft dflash2` — the "DFlash2 drafter on" line (generate.cpp:29512)
   must appear and no "dflash2 kernel rope_table" error; then the §7.8/§8 bit-identity arms (OFF output vs
   the base build) to prove the OFF path is byte-identical again.
2. **ON-arm graph tables:** with the band on, a mid-vocab stretch (§7.7) must launch `exec_full_` graphs
   without error and without recapturing; the bind log's band line (§7.3) must appear — with N1's gate it
   still appears for the Qwen4 pack (every head type there strides).
3. **The N2/N3 configurations if exercised:** `SAGUARO_BURST_EDIT=1` + FASTDRAFT on (greedy-identity arm —
   the double propose remains, disclosed above); `--spec 1` + `--suffix-draft` + FASTDRAFT: with the N3
   guard the skip never fires in that configuration — no error, output identical to the `--spec 1` arm
   without FASTDRAFT (and no skip's worth of work saved, by design).

## Run-rule compliance

No GPU runs (no CUDA/HIP test binaries, no engine, no `nvidia-smi` — the cards serve other work). Relative
paths only; nothing outside the worktree read, listed or written (the one absolute path is the sanctioned
`/opt/llm/saguaro/.venv/bin/python` for the two test modules). No `cd` / `git stash` / `pkill -f` /
`pgrep -f`; no sub-agents; one request at a time. The plan-named test modules ran one at a time. Commits:
named paths only, one per fix, no Co-Authored-By / Claude-Session / Assisted-by lines; this FIX-REPORT is
force-added past the shared `info/exclude` that names it (the house way, as `REPORT-port-df2-suffix.md`
was); `REVIEW-RESULT.md` left uncommitted beside the PLAN. `serve/qfn_engine.py` untouched (no generator
engagement — the fixes are C++-internal).