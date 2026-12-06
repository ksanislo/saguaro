# REPORT — p100-sm60 continuation (unattended, CPU-only), 12-06

Branch `saguaro/q1-p100-sm60` in worktree `/data/llm/saguaro-q1-p100-sm60`.
Plan: `PLAN-p100-sm60.md` (HANDOFF of 12-05). No GPU run, no engine run, no nvidia-smi; everything
inside this worktree; relative paths only (the one allowed exception, `/opt/llm/saguaro/.venv/bin/python`,
was used as the plan directs). Nothing pushed. Temp files under `scratch/` (two file lists used to
compute the merge's conflict surface).

## State at start (the discrepancy found and how it was resolved)

The plan's first line says: CONTINUE the existing branch named in the HANDOFF — `saguaro/p100-sm60` —
do not start fresh. That branch's work (ed45aa199 → b7facf8ac: MIN_CC 60, the sm_60 HFMA2 kernels,
gemm_h16_parity, docs/P100-TESTING.md, p100_kl.py) was **not** in this worktree: this branch was cut
from dev's head (22a0c5500, 12-06), whose merge-base with `saguaro/p100-sm60` is 787351163 (12-05).
`saguaro/p100-sm60` is checked out in another worktree (`/data/llm/saguaro-p100`, off limits here), so
it could not be checked out. Verified absent here before acting: `tools/qfn_fit.py` MIN_CC 61, no
sm_60 pass in `tools/check_pre75.py`, no `hgemm_sm60` / `SAGUARO_SELECT_SM60` anywhere, no
`gemm_h16_parity.cu`, no `docs/P100-TESTING.md`, no `tools/card_tests/p100_kl.py`. Local and remote
`saguaro/saguaro/p100-sm60` both at b7facf8ac (in sync).

Decision (unattended, no question asked): **merge the existing branch in rather than redo it** —
`git merge saguaro/p100-sm60` into `saguaro/q1-p100-sm60`. This continues the HANDOFF's work on this
branch, keeps dev's 305 commits of progress, and follows the house pattern (the HANDOFF's own
724e8930e merged dev into the feature branch the same way). The alternative — resetting this branch to
b7facf8ac — would have dropped dev's progress from the branch.

## What changed

### Step 1 — the merge (commit 25d961f47)

18 files came in from b7facf8ac (676 insertions): the sm_60 HFMA2 prompt GEMM (`SAGUARO_HGEMM_SM60`,
gemm.cu + gemm.hpp + prefill.cpp's all-cc-6.0 MMQ skip), the HFMA2 block-score scorer
(`SAGUARO_SELECT_SM60`, qsa_select.cu + qsa_select_bench.cpp's `QSA_BENCH_FAST_BAR`),
`gemm_h16_parity.cu` + its CMakeLists target, setup's MIN_CC 61→60 + `UNTESTED_CC` (qfn_fit.py),
saguaro.py's loud "UNTESTED CARD" warning (saguaro.py:2412, fires for family qfn/qwen4 on cc 6.0),
check_pre75's `__CUDA_ARCH__` 600 second pass flagging raw `__dp4a`, the three test modules,
docs/P100-TESTING.md, tools/card_tests/p100_kl.py, and the SETTINGS / SETUP / MODELS rows.

Three conflicts, resolved (all keep both sides; none drops a hunk):

1. `docs/MODELS.md` — dev added a Qwen4-35B-A3B row that the p100 branch never saw; p100 edited the
   Qwen3.8-Flash-Next row's NVIDIA cell. Kept dev's two rows and applied p100's cell
   ("a Tesla P100 builds and gets its own FP16 kernels, unmeasured - P100-TESTING.md") to the
   Flash-Next row, after verifying the two versions of that row differed in nothing else.
2. `engines/qfn/include/strata/prefill/gemm.hpp` — dev's stall-132 members (`retired_`, `reserved_`,
   `late_grows_`, `grow_tc`) and p100's (`h16_part_`, `h16_part_elems_`, `hgemm_sm60`) both kept.
3. `engines/qfn/src/prefill/gemm.cu` — destructor keeps both `release_retired()` (dev) and the
   `h16_part_` free (p100). **One semantic adaptation, forced by the merge:** dev's stall-132 turned
   the file-local `grow()` into a four-argument form that *retires* the old buffer instead of
   `cudaFree`'ing it (the three-argument freeing form p100's code was written against no longer
   exists), so `hgemm_sm60`'s buffer growth now calls `grow(h16_part_, h16_part_elems_, nch * N *
   rows, retired_)`. p100's `cudaStreamSynchronize` on the grow path was kept (dev's own dense_f32
   route keeps its sync with the same rationale). Retire-instead-of-free makes the old buffer safe
   for in-flight readers either way. All bare `grow(` calls in the merged file verified four-arg.

Everything else auto-merged; the p100 additions were then re-read in their new context (the f16 hook
at gemm.cu:1342 sits before the SAGUARO_DENSE_F32 route as intended; `f16` keeps its default args so
gemm_h16_parity.cu's six-argument calls still compile; prefill.cpp's `sm60_f16` block and the
CMakeLists parity targets intact; qsa_select.cu / qsa_select_bench.cpp were untouched by dev, so they
came in whole).

### Step 2 — the plan's CPU tests (no code changes needed; nothing further to commit)

Run one at a time, per the plan:

| Check | Command | Result |
|---|---|---|
| test_check_pre75 | `python3 tools/test_check_pre75.py` | **OK** — 10 tests |
| test_qfn_fit | `python3 tools/test_qfn_fit.py` | **OK** — 54 tests |
| test_setup_qfn | `python3 tools/test_setup_qfn.py` | 3 errors — `ModuleNotFoundError: jinja2` (serve.frontend via serve.server), exactly the pre-existing system-python gap the plan names |
| test_setup_qfn (venv) | `/opt/llm/saguaro/.venv/bin/python tools/test_setup_qfn.py` | **OK** — 211 tests, 1 skipped |
| check_pre75 | `python3 tools/check_pre75.py` | **clean** — "176 CUDA source(s) ... the sm_60 pass of engines/qfn and saguaro-ik2 calls no raw __dp4a", exit 0 |

### Step 3 — optional item 4 (nv_defaults): decided, skipped

The plan itself says the sm_60 switches self-enable on cc 6.0 inside the kernels' dispatch, so putting
them in `nv_default_env` "is not required". Confirmed in the merged tree: `nv_default_env` already
has an sm_60 table (`SAGUARO_SM60_PERF`, measured on a Tesla P100, +17.8%), and its house rule is
measured entries only (every row carries a drop-one measurement). Adding the unmeasured
`SAGUARO_HGEMM_SM60` / `SAGUARO_SELECT_SM60` to the defaults table before any card result exists
would be premature and redundant. Its test (`engines/qfn/src/core/nv_defaults_test.cpp`) is a C++
target that needs an engine build — not runnable here anyway. Skipped with this rationale; revisit
after the card batch if the switches earn their place.

### Steps 4 / 5 of the HANDOFF's "Left" list

Item 5 (no README Tested-on row until a real P100 report) — nothing to do, owner rule respected.
Items 1–3 below are GPU / card-machine work and stay with the manager.

## Left for the manager (GPU / card work — none of it run here)

1. **Re-run the compile smoke on the merged tree** (Paul, CUDA 12.0 `/usr/bin/nvcc`, `-DSAGUARO_ENABLE_CUDA=ON
   -DCMAKE_CUDA_ARCHITECTURES=60 -DSAGUARO_BUILD_TESTS=ON -DSAGUARO_GEO_QWEN4=ON`, `-j2`, only while Paul's
   qwen4 is unloaded): the 12-05 smoke passed at b7facf8ac, but the merge changed `gemm.cu` / `gemm.hpp` /
   `prefill.cpp` (the stall-132 `grow` adaptation above), so the sm_60 build of `strata_prefill`,
   `gemm_h16_parity`, `qsa_select_bench` (and the full `strata` target, HANDOFF item 3) should be rebuilt
   from this branch before trusting the old smoke.
2. **HANDOFF item 1 — the card batch on Paul** (GPU 1 = P40, `CUDA_DEVICE_ORDER=PCI_BUS_ID
   CUDA_VISIBLE_DEVICES=1`, only when Paul is idle): `gemm_h16_parity --bench`, then
   `SAGUARO_SELECT_SM60=force QSA_BENCH_FAST_BAR=1e-3 qsa_select_bench --parity` and the `=0` reference.
   Note: `paul-batch.sh` is **not in this worktree** (it was untracked in `/data/llm/saguaro-p100` and is
   not on any branch — `git ls-tree` confirms); the manager still has it there. Expect FP16 on a P40 to be
   slow (1/64 rate): correctness only.
3. **HANDOFF item 3 — full engine sm_60 build + KL**: target `strata` on Paul, then the KL per
   docs/P100-TESTING.md step 3 (`SAGUARO_HGEMM_SM60=force SAGUARO_SELECT_SM60=force` vs `=0`, Qwen4 Q4
   model+pack, 8192 random tokens, 4096 if it runs over ~10 min), `tools/card_tests/p100_kl.py` PASS/CHECK.
4. **HANDOFF item 2 — after the results**: the result lines into docs/P100-TESTING.md and the
   docs/SETTINGS.md rows (now at docs/SETTINGS.md:2360-2361 after the merge), the WIP commit 2afa208f7's
   message reword ("qfn/p100: HFMA2 prompt GEMM + selection scorer"), push to `saguaro/p100-sm60`.
   (Done on that branch / that worktree, not here; nothing was pushed from this run.)

## Open questions

1. **docs/MODELS.md's Qwen4-35B-A3B row** keeps dev's NVIDIA cell ("Pascal (2x Tesla P40 measured...)")
   without the P100 note the Flash-Next row now carries — the p100 branch predates that row. Both models
   run on the same QFN engine and the same sm_60 kernels, so the owner may want the same note there.
   Left as the faithful merge; one-line edit if wanted.
2. **The brief and survey are outside this worktree** (`../pk3-p100-enable/PLAN.md`,
   `../p100k-survey/REPORT-p100k.md`) and were not read, per the stay-inside rule. The plan + HANDOFF
   proved self-contained for everything above; if either file carries constraints the plan did not fold
   in, the manager should check them.
3. **The merge exists only locally** on `saguaro/q1-p100-sm60` (commit 25d961f47, not pushed). Whether
   this branch or `saguaro/p100-sm60` becomes the line of record is the manager's call; the HANDOFF's
   push target is `saguaro/p100-sm60`, which this run did not touch.
4. `gemm_h16_parity`'s gate (rel RMS <= 4 * rel FP32-accumulate + 4e-3, gemm_h16_parity.cu) has never
   run on a card — the 12-05 batch aborted before it. First real signal comes from manager step 2.