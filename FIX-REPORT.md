# FIX-REPORT - merge-142c fix pass

Review: ./REVIEW-RESULT.md (commit 291a426332, "Review merge-142c: FIX-FIRST - relief-reader-fence-142 eligible (MERGE-WITH-NITS) but skipped"). CPU/compile only: no GPU test binary, engine, or nvidia-smi was run; no sub-agents were used. Logs and build dirs under scratch/.

## Findings

1. **High / FIX-FIRST - H1. Eligible branch skipped on a false premise**
   (`saguaro/q1-relief-reader-fence-142`, tip `8a4b163a5e`). REPORT-merge-142c.md claimed
   "No `REVIEW-RESULT.md` at the tip"; verified false: the tip's `REVIEW-RESULT.md` says
   `MERGE-WITH-NITS`, and `git merge-base --is-ancestor` against HEAD was false, so the
   reader fence (the fix for the silent-wrong-weights / process-kill fault in
   `FileExpertSource::relieve_ram_floor`) was absent from HEAD.

   **What changed:** merged with `git merge --no-ff` (52fd149d19). Only conflict was
   `REVIEW-RESULT.md` add/add, resolved by keeping the incoming review (the pattern of
   the six earlier merges); `CMakeLists.txt` and `engines/qfn/src/program/generate.cpp`
   auto-merged cleanly, so both intents are kept. Build/test of what it touches (below)
   all pass, and `REPORT-merge-142c.md` was updated with a per-branch line, the
   re-run counts, and the branch's card checks added to the single manager list
   (6eb128b540). The merged branch's root `REPORT-`/`REVIEW-`/`FIX-REPORT.md` files were
   then removed in one cleanup commit, per plan step 4.

   **Checks run (CPU only, one module at a time):**
   - `relief_fence_test` (scratch/build-cpu, gpu::fake): PASS 0.66 s, including the
     `copy_blob` storm.
   - `granule_arena_test` and `granule_arena_lock_test`: PASS.
   - `tools.test_repeatable_switches` 5 OK; `serve.test_legacy_env_warn` 18 OK;
     `tools.test_check_env_ban` 13 OK; `names_check.py --check` OK;
     `check_env_ban.py` OK (3167 reads, all allowlisted).
   - HIP: configured once via `tools/hip_syntax_check.py`'s `prepare`/`run_configure`
     (--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
     /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201), then `-fsyntax-only`
     through `compile_commands.json` only for the branch's changed files with an entry:
     `engines/qfn/src/core/expert_source.cpp`, `peer_experts.cpp`,
     `remote_experts.cpp`, `remote_expert_opt.cu`, `engines/qfn/src/prefill/prefill.cpp`,
     `engines/qfn/src/program/generate.cpp`, `src/mm3/mm3_model.cu`,
     `src/core/glm_model.cu`, `src/hy4/hy4_model.cu` - all rc 0. No HIP part: no entry
     for the CPU test, and `reader_fence.hpp` is covered through the TUs above. Full
     668-file sweep not run (integration runs it once).
   - CUDA compile-only (nvcc 13.1, `-j 6`, no binary run): `maya-mm3` rc 0;
     `saguaro-qfn` (qfn standalone) rc 0, including the branch's `expert_source.cpp`,
     `peer_experts.cpp`, `remote_experts.cpp`, `remote_expert_opt.cu`, `prefill.cpp`
     and `generate.cpp` objects.
   - Full step-4 re-run after the merge: CPU ctest 245/245 (244 before, +1
     `relief_fence_test`); `tools/run_tests.py` 5269 tests, 5170 ok, 94 skipped,
     5 failed - the same totals and set as before the merge (`test_setup_preview` 2,
     `test_repo_tidy` 1, `test_rename_upstream` 2; no relief-reader-fence file in the
     rename failure output). The serve/ 6-part count (2923, 15 failed all in
     `serve.test_stop`) predates this merge, which touched only
     `serve/env_switches.py` (one removed switch line); its named module
     `serve.test_legacy_env_warn` was re-run after the merge.

2. **Low / nit - N1. REPORT-merge-142c.md discussed unlisted `saguaro/q1-shared-openings-142`.**
   **What changed:** the bullet was removed from the Skipped section (6eb128b540); the
   plan-named `saguaro/q1-shared-openings-gl-142` entry is unchanged.

3. **Low / nit - N2. No nested non-reentrant lock, no generator/D-069/secret issues.**
   **Not changed - nothing to fix:** confirmed by inspection of the merged diff (the
   `std::lock_guard<std::mutex> g(emu)` sites in `nc_model.cpp` guard short sections,
   not nested); `serve/qfn_engine.py` was not touched by this branch or the fix merge.
   Recorded here for completeness only.

No default was changed by the fix merge: `SAGUARO_KV_RELIEF_GRACE_MS` was removed by the
branch itself (replaced by the reader-driven wait); `--root-doc`, `NEMOCHONK_LANE_SPLIT`
and `SAGUARO_METAL_UNIFIED_DRAIN` remain as the earlier merges left them.

## Card checks still owed (manager, not run here)

All checks from REPORT-merge-142c.md's single list stand, now including
relief-reader-fence-142's: give-way under decode + prefill + card reads with the new
holders (`expert_hit_run` and K/V evict/refill fills in flight) - relief returns bytes,
trimmed experts read from the files, take-back restores, no zeroed/wrong weights, no
`PROT_NONE` death; fence hot-path cost and give-up behaviour past the 250 ms cap,
including the per-fill event create/record/destroy in `expert_hit_run`; faults 2/3
unreachable by construction - confirm only that the honest figures do not misreport;
plus the five async latch sites the branch inventory omits, fenced only by serve-thread
serialisation (`generate.cpp` `cp_src` batches / `fill_slot_queued`,
`evict_experts.cpp` `cudaMemcpyAsync`, `remote_expert_opt.cu` fill+sync). No GPU work
was deferred into this run that could be done CPU-side: TSan for `relief_fence_test`
was run by the branch's own reviewer (PASS), not re-run here.
