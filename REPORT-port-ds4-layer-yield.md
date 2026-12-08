# REPORT-port-ds4-layer-yield

Port of upstream PR #1390 (the survey's top-10 item 1, `#1390 DS4_LAYER_YIELD`) - **concurrent-serving TTFT:
a long prompt's read pauses between a chunk's layers for the running answers' round** - onto saguaro/dev as
`SAGUARO_DS4_LAYER_YIELD` / `SAGUARO_DS4_LAYER_YIELD_MS`, **default OFF**. No GPU runs, no engine run, no
nvidia-smi; the card work is the manager's (scratch/port-ds4-layer-yield/run.sh, §5).

## 0. The cited report, and the applicability gate

The plan's source (`/data/llm/saguaro-q1-up-maya-1207/REPORT-up-maya-1207.md`, and the upstream clone under
`/data/llm/ref/`) is outside this worktree and off-limits under the run brief - neither read, listed or
written. Both inputs were reconstructed from the worktree's own git history:

- the report: `REPORT-up-maya-1207.md` at `9a17e3fae` (the post-fix tip of the survey branch
  `saguaro/q1-up-maya-1207`), copied to `scratch/port-ds4-layer-yield/REPORT-up-maya-1207.md`;
- the port source: upstream commit `ce1a0d426` ("DeepSeek, one GPU: MAYA_DS4_LAYER_YIELD (opt-in) ..."),
  present in the worktree's git objects on branch `pr-1390` / `origin/pr/1390` - the survey's "#1390,
  1 commit" - diffed to `scratch/port-ds4-layer-yield/pr1390.diff` plus base/new file extractions.

**Applicability:** the report grades #1390 T10-1, **PORT** (not "evaluate", not conditional): "a long prompt's
read pauses between layers for running answers: ttft_median 4.62→0.47 s (-90%), p90 -26%, output +8.5% beside
answers (7900 XTX, --parallel 3); our fit: DS4 --parallel + dspark on 4x T4 and 9070 XT; exact? yes (bits
kept; read takes longer); effort S-M; risk low-med". It applies - DeepSeek-V4.1-Flash is served from this
tree's `src/ds4`, the survey's own fit column says so, and nothing in the tree discharges it (no
`DS4_LAYER_YIELD` / `set_between` / `--yield-check` anywhere at the base: verified by grep). The port went
ahead; no stop.

## 1. What changed

Four named-path commits on `saguaro/q1-port-ds4-layer-yield` (base `ec20e9978`, saguaro/dev), +622/-15 over
five files. The PR is based on a v1.1.84-era tree and our `src/ds4` has diverged (DS4_READER, beat_poll,
DS4_READ_HELP, DS4_PREFETCH's XpEdit, ...), so this is a manual port hunk-by-hunk, not a merge.

- **`c9ada38fb` step 1 - the model side** (`src/ds4/ds4_model.hpp` +5, `src/ds4/ds4_model.cu` +137/-14):
  - `Model::set_between(wants, run)` declared beside `set_yield` (hpp) and wired (cu): the Impl's
    `between_wants`/`between_run` + the `layer_yield`/`layer_yield_ms` env reads (`saguaro_env`, so
    `SAGUARO_DS4_LAYER_YIELD` / `SAGUARO_DS4_LAYER_YIELD_MS`, default 0/0.0), the park machinery
    (`ly_run/ly_req/ly_parked/ly_mu/ly_cv/ly_between/ly_last/ly_said/ly_eg`), and `layer_pause(stream, il,
    err)` - the device's thread, after layer `il` of a chunk: sync the stream, wait the run's Engram reader
    (`ly_eg`), park until the main thread releases it.
  - `cache_tick` returns early under `ly_between` (a round moves nothing in the expert cache; the swaps wait
    for the tick after the run).
  - `layer_chunk`'s **flow** branch returns `layer_pause(...)`'s result (the non-flow branches keep returning
    true - the run is the flow only, as upstream's refusal list says).
  - the chunk worker sets `ly_eg = &eg_next` under a `LyEg` scope guard (every way out unsets it) - a pause
    waits for the in-flight Engram reader first, since the round's `bind()` parks the reading conversation.
  - `lend_hold` split exactly as the PR: `lend_holdable()` (the GGUF-layers-only check) + `hold_lent(when)`
    (the hold itself - stream syncs, the experts under the buffers to the CPU lane, the table written only
    for experts not held yet - the `fresh` mark), with `held_seq/held_at/held_k/held_per/lend_kept` left in
    the `lend_hold` wrapper so a round's hold cannot clobber the between-parts plan. Our tree's `XpEdit`
    (DS4_PREFETCH) line inside the hold loop is kept. `lend_hold`'s behaviour and message shape unchanged.
  - `forward_chunks`: the `ly_run` setup behind the PR's four refusals (one GPU only; the flow only; a chunk
    on borrowed expert slots the CPU lane cannot take - an EXL3 pack's; with the Engram prefetch running),
    said once ("not used for this run: <why>"), and the main thread's pause block in the wait loop: ask
    `ly_req`, wait the park (or the run's end via the workers' idle), `hold_lent("for a round between
    layers")` under DS4_BORROW, `between_run()` (the round; `n_logits` kept across it), `lend_unhold()`,
    the release asked and waited for, `continue`.
  - `forward_par` runs `run_dev(0, ...)` on the calling thread under `ly_between` (the device's thread waits
    in this one; the threads form would otherwise queue the round behind its own parked task). The serial
    form needs no patch - it already runs on the calling thread.
- **`4eaed4e49` step 2 - the serve wiring and the test** (`src/ds4/ds4_main.cpp` +137/-1): `between_round`
  declared beside `read_turn`, set to `round_turn` after it; `read_turn` arms `set_between` for the piece's
  run (wants: any act neither reading nor done; run: `between_round()` then the reading conversation bound
  again) and clears it after `prompt_piece`, as the PR does beside its `set_yield`. `check_yield` - the
  PR's `--yield-check` test, verbatim (the read alone vs the read beside stepped answers: the read's logits
  bit for bit, the answers' rows compared while their tokens agree, rounds > 0 required) - plus the flag,
  its parse, the PR's validation (`--parallel 2..8`, `--ids` and DS4_LAYER_YIELD) and the dispatch, beside
  `--parts-check`.
- **`3ceed3bf6` step 3 - the docs** (`docs/SETTINGS.md` +13): the "Between a chunk's layers" bullet in
  DeepSeek-V4.1-Flash's several-requests section (beside the pieces bullet, before Several GPUs) and the two
  rows (`SAGUARO_DS4_LAYER_YIELD` off (0), `SAGUARO_DS4_LAYER_YIELD_MS` 0) in the MULTI_ATTN table - the
  PR's text with the SAGUARO_ names; its dead anchor to upstream's "an expert's bits wherever it sits"
  section (no counterpart here) dropped, the sentence standing on its own. `SAGUARO_DS4_BORROW`'s
  on-by-default-on-one-GPU verified in this tree (`one_gpu_or`, ds4_model.cu:3160).
- **`3a5e72541` - the manager's card script** `scratch/port-ds4-layer-yield/run.sh` (§5).

**The PR's round_turn hunk is already subsumed:** upstream's `if (a.reading) continue;` →
`if (a.reading || a.done) continue;` - this tree's token loop already skips `a.reading || a.done ||
a.el_wait || a.inflight` (ds4_main.cpp:3317). No change made; noted here so the merge does not look for it.

## 2. The switch decision (the plan's rule)

**Default OFF** (`SAGUARO_DS4_LAYER_YIELD=0`, as upstream ships it): the numerics change - under
DS4_BORROW (on by default on one GPU) the experts under a chunk's buffers go to the CPU lane for a round, so
the answers beside a read can take different last bits there (upstream's own commit message and docs say
so; `--yield-check` counts those rows and lets the tokens decide). The plan's rule - "behind a switch
default OFF if numerics change" - therefore puts it OFF, and the read's logits (the bit-identity claim) are
proven by the repo's exact test, `--yield-check`, which is a GPU test and goes to the manager (§5). With one
request running it never pauses; off, every hunk is gated and the tree behaves as the base (the
`lend_hold`→`hold_lent` split keeps the between-parts path's operations identical - the `fresh` mark only
skips redundant 0→0 table writes on a repeat hold, and `held_*` bookkeeping stays in the wrapper).

## 3. Adaptations to this tree (disclosed)

1. **`!bgr` on the pause block** (ds4_model.cu, the main thread's wait loop): this tree's DS4_READER runs a
   prompt's device part on a reader thread (`bgr`); a between-layers round must not run on that thread (it
   touches the serve loop's `acts`/`read_line`). The yield's own line already carries `!bgr`; the pause block
   now does too. Upstream's tree predates DS4_READER. Effect: with DS4_READER on, a background read's pauses
   are its pieces' and the port adds nothing to them (the card script warns when a config turns DS4_READER
   on); every other run is unaffected.
2. **The "not used" note names our switches**: `saguaro_env`'s SAGUARO_ prefix (house rename layer), and
   "the flow only (SAGUARO_DS4_FLOW)" - upstream's `DS4_FLOW_COPY_DMA` has no counterpart here (our flow is
   `SAGUARO_DS4_FLOW`, on by default; the refusal fires when a pack's layers are not flow-capable).
3. **The docs bullet's dead anchor dropped** (upstream section absent here); `SAGUARO_DS4_BORROW`'s default
   verified rather than assumed.
4. `rename_upstream.py --check` over the four changed files: CHECK OK (no renameable upstream name left).

## 4. Tests run (CPU-only, one at a time) and their results

No nvcc/hipcc on this box (`command -v` empty), so no real toolkit build was possible here - the house's
off-toolkit shape (the ple-disk-stalls precedent): stub-TU syntax checks + the repo's source-reading gates.
All under `nice -n 19`, `CUDA_VISIBLE_DEVICES=` for the Python ones, venv python
(`/opt/llm/saguaro/.venv/bin/python`):

| gate | result |
| --- | --- |
| `tools/test_settings_doc.py` (the docs I touched) | Ran 5 - **OK** |
| `tools/test_engine_env_names.py` (the new env reads in `src/`) | Ran 8 - **OK** |
| `tools/test_hip_compat` (unittest) / `tools/check_hip_compat.py` | Ran 5 - **OK** / rc 0 |
| `tools/test_check_pre75` (unittest) / `tools/check_pre75.py` | Ran 9 - **OK** / rc 0 (181 sources - the port adds no sm_70+ intrinsic) |
| `tools/saguaro/rename_upstream.py --check` (the four changed files) | **CHECK OK** |
| `g++ -fsyntax-only -std=c++20 -Wall -Wextra`, `src/ds4/ds4_main.cpp` (real file) | rc 0; warnings **identical** to base `ec20e9978` (18 pre-existing lines, same text) |
| `g++ -fsyntax-only ...`, `ds4_model.cu` via a scratch copy with the two `<<<>>>` launches in `ds4_pcie.cuh` rewritten to plain calls (g++ cannot parse `<<<`; the rewrite touches nothing else - the copy's `ds4_model.cu` is byte-identical to the committed one) | rc 0; warnings **identical** to base (56 lines, same text) - **no new warning from the port** |
| `scratch/port-ds4-layer-yield/run.sh` | `bash -n` clean; dry mode prints the 2 expected check engine commands + the 2 expected agent_bench commands (synthetic config) and writes nothing; the config-arg filter, the DS4_READER warning, the ENVS pass-through and the PARALLEL/LY_MS/usage/error paths exercised |

`tools/test_repeatable_switches.py` does not apply: it scans `engines/qfn/src` only (its SRC), and both new
reads are in `src/ds4/ds4_model.cu` - outside its scope; `test_engine_env_names` (which does scan `src/`)
passes. The stub-TU checks are host-pass syntax checks, not a compile of the device code: **the first real
CUDA/HIP build of the changed TUs is the manager's** (run.sh build).

## 5. The manager's card batch (nothing GPU-side was run here)

`scratch/port-ds4-layer-yield/run.sh` (committed, mode 644) - one build serves both arms (the switch is an
env; OFF is base by construction). Per the plan's 12-07 rule, **host classes**:

- **T4 sm_75 (CUDA): APPLIES.** `run.sh build` (BACKEND=cuda ARCH=75), then `check` + `ab` on one T4
  (`GPUS=0` - the port refuses several GPUs, "one GPU only", and says so once).
- **RX 9070 XT gfx1201 (HIP): APPLIES** - the same .cu sources compile for HIP; the port adds no CUDA-only
  name (check_hip_compat rc 0). `run.sh build` (BACKEND=hip), then `check` + `ab`.
- **P40 sm_61 (CUDA): APPLIES** to a single-P40 DS4 build (ARCH=61; no sm_70+ intrinsic - check_pre75 rc 0).
  The survey owes no P40 row for this item; run it if a single-P40 DS4 config exists.
- **Mac Metal: NOT APPLICABLE** - DeepSeek-V4.1-Flash has no Metal path (the change is CUDA/HIP source only;
  src/metal serves the other engines). Nothing to grade here.

The script prints per class, for grading into `plans/q1/PORT-RESULTS.md`:

- **exactness** (`check`): the ON arm's `--yield-check` (the read's logits "the same bit for bit", the
  answers' "tokens the same: yes", rounds > 0, exit 0) + the OFF arm's default-off sanity (exit 1 with the
  "(none:" line). With borrowed slots the answers' LAST bits can follow the CPU lane during a round - the
  check counts the rows and the tokens decide; a "(none:" ON arm means the run never armed (the engine says
  which refusal once: one GPU / the flow / the Engram prefetch / an EXL3 pack's borrowed slots).
- **speed on vs off** (`ab`): `tools/ds4/agent_bench.py` off vs on (`SAGUARO_DS4_LAYER_YIELD=1`,
  `_MS=100`), each arm's first-token mean/p50/p95 (the ttft median the port exists for: upstream 4.62 →
  0.47 s, --parallel 3, one 7900 XTX) and the turn-done figures beside them; the read itself runs 7-17%
  longer at _MS=100 (upstream's trade).

Also owed to the manager (beyond the script): the full CUDA + HIP builds of the `maya-ds4` target (the first
real compile - §4), and `--parts-check` on a card once (the `lend_hold` refactor touches the between-parts
path; the check is the repo's exact test for it).

## 6. Open questions

1. **DS4_READER + LAYER_YIELD together:** the `!bgr` gate makes the port a no-op for a background read's
   device part (DS4_READER's pieces already yield between them). Should the engine warn once when both are
   on (the card script warns from the config's env), or is the quiet no-op the right answer? Left as the
   quiet no-op + the script's warning.
2. **The `fresh` table-write skip** on a repeat hold (upstream's): analysed identical-state (a held expert's
   entry is 0 from the first hold and nothing rewrites it between an unhold and the next hold), but it rides
   the between-parts path - the card `--parts-check` (§5) is its proof.
3. **The read-cost trade** (7-17% longer reads at _MS=100; four times slower without _MS - upstream's
   numbers): `_MS` is the per-machine tuning knob; whether our deployments want it on beside agent traffic
   is the manager's call after the ab.
4. **CHANGELOG at merge:** no line at port time (the house's: the merge adds it - the 1.3.5 precedent);
   the plan's "target 1.3.6" note rides here.
5. **Upstream state:** #1390 is an OPEN PR upstream (the commit sits on `origin/pr/1390`, not main); it was
   ported under the house procedure for unmerged PRs (the survey's §2), citing "(upstream ce1a0d426,
   ported)". If upstream merges a rebased version, re-diff.

## 7. Compliance

No GPU run of any kind: no CUDA/HIP binary, no engine run, no nvidia-smi. Relative paths only; nothing
outside the worktree read, listed or written (the plan's `/data/llm/...` inputs reconstructed from the
worktree's own git, §0). Temp files, the stub headers, the build copy, the report extraction and the diffs
stay uncommitted under `scratch/port-ds4-layer-yield/`. `serve/qfn_engine.py` untouched and no `serve/` or
`saguaro.py` change - the generated-file rule is not engaged (the extractor is not owed a regeneration).
Named-path commits (four, plus this report force-added past the shared `info/exclude` that names
`REPORT-*.md` - the house way; `PLAN-port-ds4-layer-yield.md` left uncommitted per the plan and the
precedent), no Co-Authored-By / Claude-Session / Assisted-by lines, no sub-agents.