# Review: PR1369-ling (8ef6252c..078e299) — upstream #1369 + #1370 onto the Ling branch

**Verdict: MERGE-WITH-NITS** — the landing is faithful (independently re-verified byte-for-byte against
the upstream refs, deviations exactly the documented ones), the feature-OFF paths are preserved, the
rename gate and every named test pass, and the generated file is intact. The two HIGH findings are
upstream defects that rode in with the byte-exact text; they must be resolved upstream (or with a
recorded deviation) before L0 un-gates the offer.

Independently reproduced exactness claims (scratch/ artifacts):
- `4f670cdd4` +/- lines byte-identical to upstream `572b04c92` (scratch/u1369.diff vs m1369.diff).
- `d89f550cf`/`b20cfa216`/`fefa546e3` byte-identical to `5aad26c0b`/`1f114f3b8`/`d908b67f4`
  (scratch/cmp_*.diff empty); `6e29814af` vs `2c0f0a2a8` differs only in the CMake line, the usage-line
  merge and the l0/l1 merge (scratch/cmp_6e29814af.diff).
- Final `src/ling/ling_model.cu` vs `pr-1370` tip (scratch/model_vs_up.diff): only (a) `maya-ling:` →
  `saguaro ling:` renames on the tree's existing logprefix strings, (b) the #1369 layer-split
  validation branch + diagnostic. Exactly the report's stated deviations; nothing else drifted.
- CMake hunk: `CMakeLists.txt:1147` adds `src/hy4/hy4_tp.cpp` to `add_executable(saguaro-ling
  EXCLUDE_FROM_ALL ...)` — target name and EXCLUDE_FROM_ALL untouched; `hy4_tp.cpp` already in
  `saguaro-hy4` (`CMakeLists.txt:833`). cmake configure rc 0 (scratch/review-cfg); default plan builds
  ZERO saguaro-ling targets (CUDA default OFF) — matches the report's gate condition.
- Commits: 9 as the report table says; upstream authorship kept (cobra91 on the five engine commits);
  no Co-Authored-By / Claude / Assisted-by trailers; `1409cc87e` touches only `tools/saguaro/rename_rules.py`
  and the quoted header path at `serve/test_read_rate_true.py:666` is real
  (engines/qfn/include/strata/program/read_progress.hpp exists) — the EXC_TEXT entry
  (tools/saguaro/rename_rules.py:246-248) is legitimate.

## HIGH — upstream defects landed verbatim (fix upstream before L0; not a landing-accuracy issue)

1. **`--tp` + restore points: out-of-bounds device read AND write, other GPUs' KDA state never saved.**
   `Model::save_kda_snapshot`/`restore_kda_snapshot` size the KDA state by the full model
   (`st_elems = c.n_head * kda_head * kda_head`, src/ling/ling_model.cu:5726, 5766), but under `--tp`
   each GPU's `l.state` is allocated at `gp.tp_h` heads (src/ling/ling_model.cu:485-486), and both
   functions only touch GPU 0's copy (`layer_at(0, il)`, src/ling/ling_model.cu:5740, 5788). With
   `--tp --serve --restore-dir` (ling_main.cu:978/1090, not tp-gated): save D2H-copies
   `(H - tp_h) * kda_head^2 * 4` bytes past the allocation; restore H2D-writes the same overrun back
   (device-heap corruption of the adjacent `conv_bak`/`state_tmp`/`w_kda_buf` allocs,
   src/ling/ling_model.cu:5745, 5792); and GPUs 1..N keep stale KDA state after a restore. Byte-identical
   to upstream (pr-1370) — flag upstream.
2. **Suspected double-counted expert contributions, `--tp` decode with a pinned RAM tier.** In
   `ffn_moe_decode`, GPU 0's (master's) non-lane path resolves with `tp_slave ? 0 : -1`
   (src/ling/ling_model.cu:2587; windowed twin at :4940): `-1` lists **every** routed pick that is not
   in GPU 0's VRAM slots for host fetch + on-GPU compute, and GPU 0's host blob arena holds *all*
   experts of the layer (the RAM-pack loop fills `host_blobs[e]` for every e, src/ling/ling_model.cu:1523-1527,
   planned once for dev_idx==0 at :1458). The owning slave also computes its slot-resident pick
   (who=0 hit), and the TP allreduce sums the per-GPU partials — a pick owned by GPU g>0 lands twice.
    The asymmetry is the tell: the lane-entries path gates by ownership (`tp_own_[...] < 0`,
   src/ling/ling_model.cu:2653, 5004) and prefill gates its miss list the same way (:3370, :3718), but
   the master's fetch path never consults `tp_own_`. Reachable with the default offload (auto→kGpu) +
   a partial VRAM plan; the mix-mode lane fetch (`k_gpu > 0`, :2616-2620) can do the same. Cannot be
   confirmed on this box (no GPU); report upstream.

## MEDIUM

3. **`--ep` EP-prefill relay is not tp-gated: double-gathered helper partials + cross-call races on
   shared scratch.** `use_ep` (src/ling/ling_model.cu:3578) has no `!o_.tp`; under `--tp --ep`, GPU 0's
   copy relays its (unowned-miss) list to helper GPUs and section 10 gathers `mbufs[hj].moe` into
   `mbufs[0].moe` (src/ling/ling_model.cu:3760-3773), while the TP prefill reduce tile *also* reads
   `mbufs[hj].moe` for the cross-GPU sum — double count; and the relay stages batches
   (`stage_batch_on`, :3619) through helper GPU j's `pf_stage`/`part`/`moe` and re-writes its
   `mb.cur/ids/w` (:3624-3630) while helper j's own concurrent `ffn_moe_prefill_macro` call uses the
   same buffers on the same stream (enqueue order nondeterministic). Both features are opt-in
   individually; the combination is broken. Upstream verbatim.

## LOW / nits

4. **`--tp` auto head split can hand a GPU zero heads** when `n_head < 2*ngpu`: `base = (n_head/ngpu) & ~1`
   with the remainder handed out 2-at-a-time (src/ling/ling_model.cu:778-785) — no `>= 2` check on the
   auto path (the explicit `--tp H0,H1` path validates it, :766-776). Edge case (n_head=64 vs ngpu<=32).
5. **`--tp` silently ignores `--layer-split`, and an invalid `--layer-split` is never validated in that
   case** — the validation lives in the `else if` branch (src/ling/ling_model.cu:739-765), skipped when
   `tp && ngpu > 1`; likewise `--tp H0,H1` with a single GPU skips the head-list validation entirely
   (everything tp is `tp && ngpu > 1`-gated, the parse is not, src/ling/ling_main.cu:1550-1556).
   Documented "tp wins" behavior; a warning or validation would be kinder.
6. **`last_h_nextn()` not tp-adapted**: `ling_model.hpp:148` still returns `gpus_.back().hn` while every
   other gl-reference became `o_.tp ? gpus_[0]`. The `LING_MTP_CHECK` debug path
   (src/ling/ling_main.cu:1780) D2D-copies hn from the wrong device under `--tp`. Upstream verbatim.
7. **`Summer::go` solo extension rides in `d89f550cf` and touches saguaro-hy4**: the added
   `mode_ == 0 && n <= 16384` clause (src/hy4/hy4_tp.cpp:404) applies wherever `windows_solo(true)` is
   on — in hy4 that is the AMD TP+CPU-lane config only (src/hy4/hy4_model.cu:3306-3312, `#if
   MAYA_USE_HIP`). The sums' element-wise accumulation order is thread-split invariant, so results are
   bit-identical; threading/perf only. A behaviour delta vs base outside the ling feature surface —
   worth one line in the report (it is not mentioned there).
8. **Direct-mode error path can wedge**: the tp signal kernels spin with no escape
   (`tp_wait_u32`, src/ling/ling_kernels.cu:2850-2856 — no timeout, no abort flag). If one GPU's step lambda
   throws before enqueueing its side of a paired signal (e.g. `emb_rows` failing on GPU 0 only,
   src/ling/ling_model.cu:2836), the peer GPU's wait kernel spins forever and `tp_crew_->wait()`
   hangs the process. Error-path-only; also `tp_seq_`/flags are plain `<`-compared `uint32`
   (wrap after ~4e9 sequences — impractical, noted for completeness).
9. **Tests do not exercise the change** (brief item, stated honestly): every named module passes
   (see below) but none of them touch `--tp`/`--layer-split` — `tests/ling_unit_test.cpp` is a CPU test
   of slot-order/restore/NUMA/direct-read, unchanged by this PR, and the Python suites are setup/server.
   The changed C++ cannot compile on this box (no nvcc, `ds4` gaps, EXCLUDE_FROM_ALL) — the report's
   open question 1 already owes the engine-compile gate twice over.

## Confirmed clean (brief checklist)

- **Feature OFF byte-identical behavior:** the `dev_mat_slice` refactor's full-shape branch reproduces
  old `dev_mat`/`dev_q8`/`dev_copy` including `note_dense_converted` ordering
  (src/ling/ling_model.cu:351-432); `total_experts`'s new initial value equals the old per-GPU
  accumulation; `kda_per_layer`, `output_dev/output_stream`, every `gl = gpus_[0]` switch, `tp_own_`,
  `warm_vram_cache`/promotion/cache-warm disables and the `kv_reuse` plan change all reduce to the old
  values/calls when `tp` is off (`Gpu.tp_*` defaults to the full model, :808-816). Two benign OFF
  diffs: `kStepInts` is now 8 on CUDA (d_step allocated from `kStepInts`, :1121, so `set_step_win`'s
  now-unconditional counts write at [4..7] is in bounds) and `mla_decode_win` takes AMD's per-row
  fallback when the wmma kernel refuses a shape instead of throwing — reachable only where the old CUDA
  build hard-failed.
- **Locks:** no nested acquire of a non-reentrant lock. `Crew::start`/`wait` run back-to-back from one
  host thread per phase; crew workers never call Crew/Summer (hy4/hy4_tp.cpp:39-104); `Summer::sum` is
  main-thread-only; per-phase `std::mutex emu` is a fresh local destroyed only after `wait()`; the CPU
  lane pool is separate. `tp_crew_`/`tp_summer_` are destroyed before GPU teardown (:1912-1913).
- **Threads/stdout:** crew workers never print; diagnostics and the `LING_TP_TRACE` trace come from the
  calling thread; worker exceptions are collected under the mutex and rethrown on the main thread; the
  "direct mapped-PCIe signaling enabled" line prints once at init.
- **Direct allreduce protocol:** seq numbers monotone across `step`/`step_window`
  (`tp_seq_ += 1 + 2*n_layers` covers `seq_base+1 … seq_base+2*n_layers+1`); part/sum buffers are
  stream-ordered past their readers before the next write (slave reads sum for seq S before it can
  publish part S+2; master reads parts before publishing flag0 S). `stride = kMaxWin*E` and
  `n = W*E ≤ kMaxWin*E` fit the `ngpu*kMaxWin*E` mapped arena.
- **Generated file:** `serve/qfn_engine.py` untouched by the diff; re-running
  `tools/saguaro/extract_qfn_engine.py` reproduces it byte-identically, `git status` stays clean.
- **Rename layer:** `rename_upstream.py --check` exits 0 at HEAD (renames applied by the tool in
  `3703cd069`/`cf39e06eb`; 6 `+` lines each). New knobs `LING_TP_DIRECT_OFF`, `LING_TP_TRACE`,
  `HY4_CREW_SPIN_MS` are LING_/HY4_ names outside the MAYA_/STRATA_ rule — consistent with the tree's
  existing `LING_*` family; `HY4_CREW_SPIN_MS` is read by the pre-existing `hy4::Crew` too.
- **No paths outside the repo, no secrets in the diff.**
- **Tests run (one module at a time, as the plan names):** ling_unit_test via the CI compile line
  (tests.yml:50) — ALL PASSED; `tools.test_maya_quants` 26 OK (1 skip); `tools.test_setup_ling` 33 OK
  (1 skip); `tools.test_maya_refresh_targets` 3 OK; `serve.test_server` 197 OK;
  `tools.test_docs_new_engines` 7 OK; `tools.test_ling_fit` 12 OK — all match the report's counts.

## Bottom line

Land it (the port is exact and the OFF paths are intact), but before L0: file upstream issues for the
restore-point OOB under `--tp` (finding 1), the suspected decode double-count with a RAM tier
(finding 2) and the `--tp --ep` prefill relay clash (finding 3); the engine compile gate stays owed.
