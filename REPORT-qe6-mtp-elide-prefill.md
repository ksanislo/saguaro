# REPORT-qe6-mtp-elide-prefill

Task: `PLAN-qe6-mtp-elide-prefill.md` — the k5 QEngine survey's idea 3: MTP draft-layer elision in prefill
batches (MTPB_KV + MTP_1ROW). Base `saguaro/dev`; the survey was copied in as `SURVEY.md` (step 1).

## Verdict

**The idea's premise does not hold: QFN's prefill already elides the MTP draft layer.** The survey asked for the
premise to be verified before porting and said outright: *"the idea dies if `draft_kv` already elides"*
(SURVEY.md, idea 3 / open question 2). It does. There is no elision left to add, so there is no new behaviour to
put behind a `SAGUARO_*` setting, no `SETTINGS.md` row, and no GPU A/B to run. What this task lands instead is the
elision **stated as pure code and pinned by a CPU unit test**, so the row window it relies on cannot drift.

## The verification (the survey's "first hour": read `draft_kv`'s body)

QEngine's idea 3 (SURVEY.md:140-163): a prefill batch that does not end the prompt fills only the draft layer's
attention cache instead of running the whole draft layer (MTPB_KV), and the batch that ends the prompt runs the
rest of the draft layer only for the last row (MTP_1ROW); QEngine tags both bit-identical. QFN already does all
three things:

**1. A prefill batch runs the draft layer's front (its K/V) only — never the rest (MTPB_KV).**
- `Prefill::draft_kv` (`engines/qfn/src/prefill/prefill.cpp:2037`, the E-9 batched pass, on by default —
  `SAGUARO_MTP_BATCH` only turns it *off*) computes the embedding, the `fc_embedding`/`fc_hidden` projections, the
  attention hyper-connection read, then the `k_proj`/`v_proj` K and V, the K-norm, RoPE and the optional fwht
  rotation, appends them to the drafter's cache (`prefill.cpp:2202`, `:2205`) and returns (`prefill.cpp:2219`).
  It never runs the Q projection, the self-attention, the MLP or the draft head — it stops at the K/V append.
- The drafter's own pass, `MtpDrafter::prefill` (`mtp.cpp:1582`, the fallback when E-9 declines — a ring KV, HIP,
  a layer split without `SAGUARO_SPLIT_MTP_BATCH`), captures `record_forward(T, -1, ...)` — commented *"K/V only,
  rows [0, T)"* (`mtp.cpp:1405`, `:1413`).
- `record_forward` (`mtp.cpp:1014`) is where the elision lives: `step_row0 >= 0` is the full layer
  (`record_front` + `record_rest`), `step_row0 < 0` is K/V only (`record_front` alone —
  `mtp.cpp:1019`: `return !full || record_rest(...)`, so the K/V-only mode never reaches `record_rest`). Prefill
  uses the K/V-only mode; `record_rest` — the attention, the MLP, the final mixer, the head, the draft — is the
  part QEngine's MTPB_KV leaves out, and QFN already leaves it out of every prefill batch.

**2. The rest of the layer, when it runs at all, runs one row at a time (MTP_1ROW).**
- `record_forward` refuses a full-layer call with `T != 1`: *"the full layer runs one row at a time (its attention
  scratch is sized for one)"* (`mtp.cpp:1017`; the scratch is sized for one row at `mtp.cpp:530`).
- `MtpDrafter::capture_round` — the verify window's catch-up — **is** QEngine's MTPB_KV + MTP_1ROW in one place:
  *"the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only"*
  (`mtp.cpp:1431`). It runs `record_front(T, 0, ...)` for the whole window (`mtp.cpp:1450`) and then
  `record_rest(ra, ...)` for the last row alone (`mtp.cpp:1458`, `ra = 2*max_t_ - 1`).
- The decode draft chain, `capture_step`, runs `record_forward(1, row, ...)` — the full layer, one row
  (`mtp.cpp:1492`).

**3. A batch fills K/V only for the rows the drafter's window can still reach.**
- `first_needed` is the first cell a round can still read: `prompt_len - window - 64`, or 0 when the window is
  unbounded or the prompt length is not yet known (`mtp.hpp:187`, `mtp.cpp:1592`).
- `Prefill::draft_kv` clamps its row range with it: `r0 = kv_first_row(first_needed, cell0)`, and a chunk that
  lies entirely before the window fills nothing — `if (r0 >= n) return true` (`prefill.cpp:2082-2083`).
- `MtpDrafter::prefill` skips any group whose cells are all before it (`mtp.cpp:1638`, `:1664`:
  `if (cell0 + c + T <= first_needed) continue`).

**Bit-identity (QEngine's own tag), by construction.** `record_forward`'s two modes share `record_front` — the
front, K/V included — and differ only in whether `record_rest` runs (`mtp.cpp:1017-1019`). Leaving the rest out
changes no K/V: the K/V a K/V-only batch writes is the state a full-layer batch would write. That is exactly
QEngine's tag for the elision (*"the draft layer's output for the non-last rows is unused; the K/V fill is the
same state"*, SURVEY.md:159-160). (Separately, E-9's `draft_kv` computes its K/V through the prompt path's
Q8_1 x Q8_0 MMQ rather than the drafter's own `mmvq`, so its K/V stay *close to* — not bit-identical to — what the
drafter computes itself; that is a pre-existing, accepted trade of E-9's, "drafts can differ a little; the
target's tokens are decided by the verify window and do not" (`draft_kv_plan.hpp:5-7`), and it is not what idea 3
is about.)

The speedup QEngine's elision bought (~3% TTFT on a compute-bound 3090) is already banked on QFN's side too: the
draft layer's prompt pass was made batched-and-K/V-only in E-9, *"0.9 s -> 0.07 s of a 32K prompt, the same draft
acceptance"* (commit `a402eefdd`).

## Why there is no `SAGUARO_*` setting and no `SETTINGS.md` row

The plan asks for new behaviour behind a setting, on where it measures to win. There is no new behaviour: the
elision is unconditional and already the default (E-9 `draft_kv` is on unless `SAGUARO_MTP_BATCH=0`; the K/V-only
capture is structural in `record_forward`). A switch to enable an elision that is always on would be dead code,
and there would be nothing for the manager's GPU A/B to compare. So no setting, no `SETTINGS.md` row —
`tools/test_settings_doc.py` passes unchanged (5 tests, exit 0), which is the check that would otherwise owe a row.

## What landed instead: the elision as pure, tested code

So the row window the elision depends on is explicit and cannot drift, the plan is now stated in one pure header
and the engine calls it:

- **`engines/qfn/include/strata/core/mtp_prefill_elision.hpp`** (new) — the elision plan, pure (no GPU, no
  environment read): `first_needed(window, prompt_len)`, `kv_first_row(first_needed, cell0)`, and the invariants
  `kPrefillRunsKvOnly`, `kFullLayerRows = 1`, `kWindowMargin = 64`, each tied to the code site that enforces it.
- **`MtpDrafter::first_needed()`** (`mtp.hpp:187`) now calls `mtp_elision::first_needed(window_, prompt_len_)`.
- **`MtpDrafter::prefill`'s duplicate** of that expression (`mtp.cpp:1592`) now calls the same function — the two
  had been computing it inline, twice.
- **`Prefill::draft_kv`'s row clamp** (`prefill.cpp:2082`) now calls `core::mtp_elision::kv_first_row(...)`.
- **`engines/qfn/src/core/mtp_prefill_elision_test.cpp`** (new) + CMake registration beside `draft_kv_plan_test`
  (`engines/qfn/CMakeLists.txt:1620-1624`, in the `SAGUARO_BUILD_TESTS` block).

Each engine edit is a behaviour-identical substitution of the same arithmetic (`(window_ > 0 && prompt_len_ > 0)
? prompt_len_ - window_ - 64 : 0`, and `std::max<int64_t>(0, first_needed - cell0)`); no GPU code path changes, no
answer changes. No QEngine code was copied — the plan is re-stated — so no MIT notice travels.

## Files changed

| file | change |
| --- | --- |
| `SURVEY.md` | new (step 1): the k5 survey, read from this repo's history (commit `f49d72f37`) because the plan's source path is outside the worktree |
| `engines/qfn/include/strata/core/mtp_prefill_elision.hpp` | new: the elision plan, pure |
| `engines/qfn/src/core/mtp_prefill_elision_test.cpp` | new: CPU unit test (22 checks) |
| `engines/qfn/include/strata/core/mtp.hpp` | include the header; `first_needed()` delegates to it |
| `engines/qfn/src/core/mtp.cpp` | include the header; `MtpDrafter::prefill`'s `first_needed` delegates to it |
| `engines/qfn/src/prefill/prefill.cpp` | include the header; `draft_kv`'s `r0` delegates to `kv_first_row` |
| `engines/qfn/CMakeLists.txt` | register `mtp_prefill_elision_test` |

Commits: step 1 `b0ca7b46e` (SURVEY.md), step 2 `0f687fd51` (the elision as pure code + the test). This report is
the final commit.

## Tests run and their results

All CPU-only; no GPU was run (per the plan and the run rules).

- **`mtp_prefill_elision_test`** (new): `g++ -std=c++20 -Wall -Wextra -Werror` clean; run OK — 22 checks, all ok.
  Also built and run through CMake/ctest: `ctest -R mtp_prefill_elision_test` → **Passed** (test #131). It pins the
  window math (unbounded/negative window, unknown prompt length, the `- 64` margin, the negative clamp), the chunk
  row range over a 4K prompt's chunks (a chunk entirely before the window fills nothing; the chunk reaching it
  fills exactly the window's rows), and the two invariants.
- **`tools/check_pre75.py`**: exit 0 — 176 CUDA sources of the Pascal-tier engines, every sm_70+ intrinsic in a
  guard the sm_61 pass does not compile. (The change adds no device intrinsic; this re-confirms the tree.)
- **`tools/check_hip_compat.py`**: exit 0 — every CUDA name/header the HIP build compiles has a mapping.
- **`tools/test_settings_doc.py`**: 5 tests, **OK** (exit 0) — confirms no `SETTINGS.md` row is owed (no new
  setting was added).
- **CUDA sm_75 build** (CUDA 13.1 at `/usr/local/cuda`; configured `engines/qfn` standalone with
  `-DSAGUARO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_BUILD_TESTS=ON`, `SAGUARO_NATIVE_EXPERTS`
  default ON so ggml/llama.cpp were fetched into the build's `_deps`; compiled at `nice -n 19`, no GPU run):
  - `mtp.cpp.o` (`strata_engine`): **built, exit 0**.
  - `prefill.cpp.o` (`strata_prefill`): **built, exit 0**.
  - Both edited translation units compile under the sm_75 CUDA configuration. No device code is affected: no
    `.cu`/`.cuh` includes `core/mtp*` (grep over `engines/qfn`), so the sm_75 device codegen is untouched by these
    host-side edits.

Not run here (left to the manager, below): the full `saguaro-qfn` engine build and every GPU/parity test.

## GPU tests left to the manager

The plan reserves the card work for the manager: *"the GPU A/B is a card batch run later on mortar/Paul, NOT by
you."* Because nothing about behaviour changes, **the survey's idea-3 A/B has nothing to compare** — its two arms
(QEngine-style elision vs. full-layer-per-chunk) are both QFN-as-is. For the record, the survey's idea-3 GPU tests
(SURVEY.md:162-163) were:

1. T4 TTFT A/B on 4K warm appends and a 32K cold read — **moot** (no switch to flip; the elision is the default).
2. The KL harness `tools/qfn/kl.py` on the 8-pack prompt set — **not owed** (no computed value changes; the engine
   edits are arithmetic-identical substitutions).

If the manager simply wants to see the elision is live, the engine already reports it, no new code needed:
`SAGUARO_DRAFT_TIMING=1` prints the draft K/V pass per chunk (`saguaro draft kv: <cells> cells from <cell0> (first
needed <fn>) ...`, `prefill.cpp:2215-2217`), and `SAGUARO_SNAPSHOT_VERIFY` prints `DRAFT_PREFILL path=batched|token`
(`generate.cpp:12354`). Neither is required.

## Open questions

1. **Idea 3 is verified dead; idea 11's premise is still open.** The survey flagged two unverified premises
   (SURVEY.md:485-486): idea 3 (this task — now resolved: QFN already elides) and idea 11 (PLE row-build on a
   helper thread). Idea 11 is out of scope here and remains unverified.
2. **E-9's K/V is close to, not bit-identical to, the drafter's own.** `draft_kv` runs the drafter's Q8_0 matrices
   through Q8_1 x Q8_0 MMQ, so its K/V differ from the drafter's own `mmvq` in rounding ("drafts can differ a
   little; the target's tokens ... do not", `draft_kv_plan.hpp:5-7`). This is E-9's pre-existing design, not idea
   3's subject, and the verify window makes it output-neutral — but if bit-identical draft K/V between the two
   paths is ever wanted, that is a separate question for the manager.
3. **Whether the first draft should be pipelined into prefill.** QEngine ran the rest of the layer for the last
   prefill row to produce the first draft during prefill; QFN defers the rest out of prefill entirely (the
   `capture_round` catch-up and the decode chain produce it). This does not affect TTFT (the first token comes from
   the target, not the draft), so it is not a lever idea 3 names — noting it only so the difference is on record.