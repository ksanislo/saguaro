# Review result - B2 (qwen4 batch cap), diff c8e183ca..HEAD (162536f85)

**Verdict: FIX-FIRST** - one stale test fails on HEAD (the branch's own suite is red); the production code is sound.
The fix is a one-line test update (finding 1). Everything else checked out: the feature-OFF path is unchanged, the
generated file is in sync, the build is current, the CPU checks pass, and the report's claims match the code.

## Findings

### 1. Blocker (test-only): `serve/test_new_engines_ui.py:242-243` fails - a test pinning the old cap was missed

`QfnSettings.test_the_other_families_settings_are_refused` asserts `M.apply(self.cfg, {"parallel": 9})` raises
"Answers at once" for the qfn family. `serve/models.py:789` now allows 1..256 for qfn, so no error is raised.
Run on HEAD: `Ran 46 tests ... FAILED (failures=1)` - this is the only failure (passes on the base, so it is this
branch's). Its sibling in `serve/test_models.py:449` was updated (9 -> 257) and `serve/test_models.py:453` added the
256 acceptance; this second spot was not. Fix: change `{"parallel": 9}` to `{"parallel": 257}` there (optionally add
an acceptance check for 12/256 as in test_models.py). No production change needed.

### 2. Nit (latent, not a bug today): plain-window graph key is only injective while `T - G < 16`

`engines/qfn/src/qwen35/q36_engine.cu:4999`: key `G * 16 + (T - G)`. Every plain window today comes from `step_rows`
(q36_engine.cu:5015-5019), whose groups all have `n = 1`, so `T == G` and the key is `G * 16` - injective and disjoint
from the verify/commit/mtp namespaces (`1 << 20` .. `1 << 23`, q36_engine.cu:4999/5048/5102/5180). But a future plain
window with `n = 2` groups could collide across G (e.g. G=1,T-G=16 and G=2,T-G=0 both give 32) and replay a wrong
graph. An `assert(T - G < 16)` or a comment at the call would make the invariant explicit.

### 3. Observation (pre-existing, bench-only, not from this diff): a lane can be launched with 0 rows

`engines/qfn/src/qwen35/q36_engine.cu:8541-8548`: with `L = min(pipe_lanes, nb)` and `per = ceil(nb / L)`, the last
lane can get `k = 0` rows (nb=4, L=3 -> per=2, lane 2 covers [4,4)); `launch_lane(ln, .., 0, ..)` then runs a 0-row
window (grid-0 launches). Identical on the base commit (the old fixed `rr[kVerify]` had the same k computation), only
reachable via `SAGUARO_Q36_PIPE=3` in the bench, so not held against this branch - noted for the record.

## What was checked and passed

* **Feature OFF (batch <= 8) unchanged.** Every new guard reduces to the old condition when `rows_mode` implies
  `T <= 8`: `T > kGemmT && !rows_mode` (q36_engine.cu:3277/3281 prep/apply, 3915/3929 attention, 4033 mmq_rows),
  `T <= kGemmT || rows_mode` (3274 f32mm, 4005 dense FFN); `batch_rows = max(n_sess, kVerify)` = 8 (2944), so logits/
  picks/argmax/row tables/xmain4/head-split buffers keep today's sizes (2987, 3070-3072, 3119, 3213-3219, 4226-4236);
  `hrow_stride` = 8 keeps every staging offset identical (`k * stride` with stride 8 == the old fixed offsets);
  `tmax = max(tmax_, kVerify, n_sess)` (2943) is unchanged for n_sess <= 8; `window_plain` (7062-7104) runs one chunk
  (K = 8 >= n_sess) with the same order and one flush; the server adds no line for `parallel <= 8`
  (`8 < n` gate, serve/qfn_engine.py:3694, engines/qfn/serve/server.py:4191). Graph keys changed numerically
  (G*10+(T-G) -> G*16+(T-G)) but they are internal map keys only - no behaviour difference. The 8-session config keeps
  today's cost, as the plan requires.
* **Lanes / windows of at most K (step 3).** `window_max` = `batch_rows`, capped by `hybrid_t` on hybrid-experts cards
  (5875, 6173) and by the tightest card in a split (6250); `window_plain` chunks actives into back-to-back windows of
  K (7062-7066, rows built once per step so each session's fed token is this step's input - correct across chunks);
  `window_pipe` caps a lane at K (6988) and leftover actives are picked up by the next `window()` call (they are not
  `in_lane`, 6985); `--bench-batch` clamps to K and says so (8507-8510). `PipeOut.out/lg` sized
  `lane_rows = ceil(n_sess / lanes)` (4858, 4876-4877) >= any lane's rows (per <= ceil(n_active/L) <= lane_rows).
  `per`'s old un-capped `ceil(n_active / L)` could exceed 8 rows (a latent 9+-row window on the base); the new cap
  fixes that.
* **Buffers/tables sized from `batch_rows`, graphs keyed per row count (step 2).** Six row tables + `hrow`
  (8 blocks of `hrow_stride`) + `rows_pick` (vector) + `step_rows`' groups (vector) + `PipeOut` + head-split buffers +
  `xmain4` all sized from `batch_rows` (2987, 3070-3072, 3119, 3213-3220, 4226-4236, 4865, 4876-4877); `tmax` covers a
  window so the chunk-sized activations, `hmain`, `xbuf` and the hand-off staging cover it (2943, 2451-2452); the
  verify/drafting tables stay `kVerify = 8` (3109-3112, 3222-3226, 5077-5078) and every drafting path keeps T <= 8
  (`plan_drafts` dmax = (kVerify - S) / n_cap, 6722; `window_mtp` act < 8 guard, 6954; `spec_batch_max <= 4`, 8475).
  Split per-part graphs still cover only T <= kVerify (`sg` guard, 4155) - larger windows run eagerly, correct, as the
  report's open question 2 says.
* **Server + setup (step 4).** `PARALLEL_MAX = 256` (server.py:4167, qfn_engine.py:3675); above 8 the cost line is
  said plainly and only for 8 < n <= 256 (server.py:4191-4197); above 256 the "at most 256" line stands and the value
  is passed on (recommend-never-force), the engine clamps and says so (q36_engine.cu:2937-2940); `--batch-mtp` /
  `SAGUARO_BATCH_MTP` suppress the cap line (3691). `serve/models.py:789` qfn range 1..256, other families keep 1..8
  (726, 771, 822, 859, 894 - their engines are unchanged); the setup's default stays the config's. `INFO batch_slots=`
  prints the clamped `n_sess` (7982).
* **Generated file in sync.** Replicated `tools/saguaro/extract_qfn_engine.py`'s logic into `scratch/check_extract.py`
  (the tool writes in place; I did not run it on the tree): the regenerated text matches `serve/qfn_engine.py` exactly
  (only my repro's skipped HEAD preamble differed, and the committed HEAD matches the tool's). The two changed blocks
  ([strata] -> [saguaro] substitution aside) are identical to `engines/qfn/serve/server.py`. `serve/qfn_engine.py`
  was not hand-edited.
* **Build current (CPU-only).** `ninja -C build-t4-b2 strata-q36`: "no work to do" - the binary post-dates the last
  engine change (8c008ce06), so HEAD compiles and links as the report says. Nothing was run on a GPU.
* **Plan's CPU checks.** `tools/check_hip_compat.py .`: OK (its `<string>:1` SyntaxWarning also occurs on the base tree
  - checked via `git archive` of c8e183ca into `scratch/base_tree/` - pre-existing, not from this branch).
  `tools/check_pre75.py .`: OK, 168 Pascal-tier sources.
* **Tests run here.** `serve/test_models.py`: 65 OK (257 refused, 256 written back). `scratch/check_parallel_args.py`
  (the coder's standalone exec-check of `parallel_args`): all OK (4/1/absent/args-win/non-int as before; 12 and 256 run
  with the cost line; 260 says "at most 256"; --batch-mtp / env suppress it; 8 < n <= 256 never says "at most").
  `serve/test_multi.py`: OK. `serve/test_new_engines_ui.py`: 45/46 - the one failure is finding 1.
* **Locks / threads / stdout.** No new locks; `Serve` stays single-threaded around windows (the reader thread only
  queues control lines, 8030-8049); `BT`/`BDONE` lines are printed whole and flushed per chunk (7094, 7103) - no
  interleaving; the per-chunk flush is strictly more frequent than the old single flush, same line atomicity. No
  nested acquire of a non-reentrant lock anywhere in the changed paths.
* **No paths outside the repo, no secrets.** The diff adds no absolute paths and no credentials; the new stderr/stdout
  lines are messages only.
* **Commits.** 6 commits, one per plan step plus two polish commits; messages describe the change; no Co-Authored-By /
  Claude-Session / Assisted-by lines; worktree clean (review temp files are under gitignored `scratch/`).
* **Plan coverage.** Steps 1-5 all addressed as the plan asks; the REPORT states what bounded it (kVerify = 8 sizing +
  `n_sess` cap), the VRAM per extra row (~2.4 MB: logits row ~0.95 + head-split halves ~0.95 last / ~0.5 helper +
  xmain4 32 KB + row tables 24 B + hrow 8 KB per 256 rows; linear), and the manager's card commands. The numbers
  check out against the code (V = 248320: V*4 ~ 0.95 MiB; hs_hi (V-v1)*4 + hs_lo_t v1*4 ~ 0.95 MiB; hs_lo v1*4
  ~ 0.47 MiB at v1 ~ half the vocab).

## GPU tests left to the manager (not run here, per the brief)

* `strata-q36 --model <Qwen4 UD-Q4_K_XL shard 1> --max-context 8192 --split-gpus 4 --batch N --bench-batch N
  --bench-pp 256 --bench-tg 128` for N in 8 12 16 32 (64 / 128 / 256 if VRAM allows) - the >8-row "text identical"
  check and the session-0-vs-alone canary are card-side only (the report's open question 1: the equality is argued
  from kernel row/column bit-invariance, not yet run). N = 8 is the regression floor (same buffers, windows, text).
* `tools/qwen4/served_smoke.py --parallel 16` and `--parallel 32`.
* `engines/qfn/serve/test_parallel.py` and `engines/qfn/serve/test_q36_config.py` - updated by the branch but
  unimportable in the worktree (`serve.turbo_live` and `strata_cli` are deployment-only; pre-existing gap, the report
  says so). Run them on the card box.

## Notes on the report's open questions (acknowledged, honestly stated)

1. >8-row text equality: card confirmation pending (bench above).
2. Split per-part graphs cover T <= 8 only; 64+ conversations run each part's window eagerly (correct, more launches) -
   measured launch overhead is the manager's to read.
3. Drafting stays at the verify tables' width (spec_batch_max <= 4, S + drafts <= 8); above 4 active conversations
   windows are plain - deliberate, stated.
4. VMM-off (HIP / carve-once) boxes: `alloc_session` reserves (ctx + 2*kVerify) cells per session (2799-2802); a big
   --batch can fail to carve at load there - measure on the 5090 box before quoting a big N.
5. Load time grows with N (N sessions x per-layer allocations + VMM reservations) - measure at 64/256.
6. The server's ~2.5 MB/row assumes V = 248320; the engine's load log prints the real totals - quote those on the cards.