# REVIEW-RESULT: lp1 recurrent-depth loop adapter (plan step 1 port, steps 1a–1i)

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff ec20e9978deed217b5602e1de33542f3ea129880..c3461bdff` (10 commits: 1a–1i + the report;
24 files, +3019/−169) against PLAN-lp1-loop-adapter.md and REPORT-lp1-loop-adapter.md. No correctness bug
found; the feature-OFF paths are byte-identical by construction and by test; no locks/threads/stdout
hazard; the generated file is untouched; the tests genuinely exercise the change. The nits below are
documentation, cosmetics and debug-only edges — none blocks the merge, but nit 1 matters for the
manager's first GPU battery item.

## What was checked (and the result)

1. **Feature OFF unchanged (byte-identical paths).** Verified structurally in every touched file:
   - `build_loop_schedule` returns the dense stock plan when unloaded (`loop_adapter.cu:1105`), with the
     same base GDN/QSA ordinals as the code it replaced (`is_qsa_layer`'s `l % I == I - 1` rule,
     `geometry.hpp:124`); `Verifier::run`'s `l = run_plan[k/G].layer` == old `lb_ + k/G`
     (`verify.cpp:3666-3711`), `record_window`/`capture_commit` likewise (`verify.cpp:1459, 3127`).
   - Every new hook is gated on `loop_on`/`loaded()` (`verify.cpp:1351`, `prefill.cpp:3614-3617`);
     `loop_tap_pass` returns true unloaded/bypass (`loop_adapter.hpp:230-234`); `fuse_head_gr` gains
     `!loop_on` (`verify.cpp:2445`); `shared_expert_multi`'s new params default to -1
     (`shared_expert.hpp:83`), and the fused-SwiGLU step-aside needs a down-LoRA (`shared_expert.cu:262`).
   - Session carve: `loop_extra_{gdn,qsa}_slots` are 0 unloaded (`loop_adapter.cu:1067-1087`), so
     `session_bytes`/`session_init` counts and the `qsa_states` array size are the stock ones
     (`session.cpp:64-75, 108-127, 147-153`); `conversation_session_sizes` validation identical
     (`conversation_state.cpp:160-168`).
   - Session file: the 16-byte LOOPKEY1 trailer is written only when `loop_key != 0`
     (`conversation_file.cpp:708-723`); stock files byte-identical; a pre-loop reader refuses a trailed
     file via its existing leftover-bytes check (`conversation_file.cpp:1397` — confirmed in the base
     revision). Cache: all new `loop_key` params default to 0, so every existing caller behaves as before
     (`conversation_cache.hpp:377-380, 399-403, 454-461, 612-615, 635-639, 665-669`).
   - `bytes_needed_impl`/`carve` order matches with the loop buffers counted only when loaded
     (`prefill.cpp:2913-2925`, `prefill.cpp:1837-1847`).
   - INFO line: `loop_info_s` empty when unloaded → byte-identical output (`generate.cpp:14199-14204,
     14212-14215, 14254-14258`); serve's INFO parse is generic key=value (`serve/qfn_engine.py:1011-1015`),
     so the new `loop_passes=`/`loop_cd_omega=`/`loop_cd_thinking=` fields ride along with no serve change
     (the report's claim holds).
2. **Generated file.** `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` are NOT in the diff.
   The per-request HTTP JSON fields are correctly scoped to plan step 2 (report disclosure 3); the engine
   keeps the native request-line keys only.
3. **Locks / threads / stdout.** No new mutexes; the loop-adapter globals (`g_pub`, `g_stores`) are written
   only at start-up load (`generate.cpp:5444-5465`, before any thread runs) and read-only afterwards.
   `set_loop_request` waits for the pending commit before swapping graph banks (`verify.cpp:1330-1342`).
   Both graph banks are destroyed in the destructor and in `drop_host_graphs`
   (`verify.cpp:729-741, 3360-3384`). New stdout writes are single `printf`s (the ERR lines follow the
   existing `logit_bias` error pattern, `generate.cpp:22131-22146`); the load message goes to stderr.
   No interleaving hazard.
4. **Tests exercise the change.** `loop_adapter_test` (344 checks, re-run here: 0 failed) covers the
   think-gating omega semantics incl. chunked-prefill boundary equivalence and speculative rollback, the
   cache-key derivation (incl. -0.0 == +0.0, omega-0 no-op, key >= 2), and RAM-cache/session-file mode
   isolation. `conversation_cache_test` (+mode-isolation block) and `conversation_file_test` (+trailer
   round trip through both write branches, +16-byte size, corrupted-magic rejection, stock unaffected)
   are real. ctest selection `conversation|session_dir|turn_save|loop_adapter`: **8/8 green, re-run in
   this review** (scratch/build-lp1-cpu).
5. **Port fidelity.** `loop_adapter.hpp`, `cuda/loop_adapter.cu`, `loop_adapter_stub.cpp` are
   byte-identical to the upstream copies kept in `scratch/upstream/` (diffed). `loop_adapter_test.cpp`
   differs from upstream only as the report discloses (spill tier dropped, `best`/`drop_superseded`/
   fixture adaptations) — the diff matches the disclosure line for line.
6. **Compile/link (no GPU run).** `ninja -C scratch/build-lp1-cuda` completed 190/190 with zero errors
   (the log's "error" hits are file names / `cudaError_t` in a pre-existing test); `saguaro-qfn` links and
   is newer than every source and object; a second dry-run says "no work to do". The engine binary was
   NOT run. The CPU test build is up to date.
7. **Refusals & reachability (code-checked).** `--loop-adapter` with any `--layer-split` (incl. same-GPU,
   `split_devs` non-empty) or `--batch > 0` → exit 2 (`generate.cpp:5444-5453`); the two-card pipelined
   read needs a layer split (`--pipeline-windows` doc, `generate.cpp:952-956, 1201`) hence is unreachable
   with the adapter, matching the report's claim that `read_windows_pl` needs no loop wiring; MTP is not
   refused anywhere (no refusal found in generate.cpp — the report's correction of the 1f commit message
   is accurate).
8. **Paths / secrets.** No absolute paths outside the repo, no secrets/keys in the diff (grepped).
   `scratch/` (incl. the upstream copies and this review's diffs/logs) is git-ignored; commit authors are
   single (Ken Sanislo), no Co-Authored-By/Claude-Session/Assisted-by trailers in any of the 10 commits.
9. **Deep checks that could have been bugs and are not:** cuBLAS Sgemm operand layouts in
   `loop_workspace_entry`/`loop_cross_pass_mixer`/`loop_lora_add` (column-major aliasing, lda/ldc) work
   out (`loop_adapter.cu:1308-1326, 1354-1360, 1389-1393`); the loop router path still falls through to
   `resident_plan`/doorbell/route-prior after the branch (`verify.cpp:2274-2293, 2345+`);
   `flag_sets_` 2·64·2 → 2·160·2 covers the T=8 step count (max flat step 320 < 640, modulo never wraps,
   `verify.hpp:836`, `verify.cpp:4007`); the schedule marking loop's ascending-order dependencies are
   sound (`loop_adapter.cu:1163-1173`); extra GDN/QSA ordinals from `build_loop_schedule`
   (`next_extra_{gdn,qsa}` = `layer_hi - layer_hi/I` etc.) land inside the session carve
   (`session.cpp:108-127`); the LOOPKEY1 corruption test's offset is right (file = header + payload +
   16-byte file trailer, so the magic sits at size−32).

## Findings

### Medium

None.

### Nits

1. **REPORT's P125j expectation does not match the code** (REPORT-lp1-loop-adapter.md:63: "P125j layer
   pause with a looped core active → refusal message"). The code silently disarms the pause —
   `lp_on` gains `!(loaded() && !loop_bypass_)` with no message anywhere (`prefill.cpp:3262-3269`); the
   1f commit message says "refused" in the same loose sense. The behaviour is safe (a resumed chunk
   cannot name a step, so the pause is simply not taken; bypass keeps it exactly stock), but the manager
   will look for a refusal message that never prints. Fix the report line (or add the message) before
   running battery item 1.
2. **"Zero overhead when unloaded" is slightly overstated** (`loop_adapter.hpp:3`). Behaviour is
   byte-identical, but `Verifier::run` now builds the schedule per window (`verify.cpp:3666`) and
   prefill per chunk (`prefill.cpp:3916-3917`) even when the adapter is off — three small vector
   allocations + an O(n_layers) walk per window/chunk. Negligible next to the GPU work, but not zero;
   a dense-plan fast path when `!loaded()` would restore the claim.
3. **Cosmetic:** stray whitespace `}     else` at `verify.cpp:3709` (logic untouched).
4. **Debug-only edges under the looped core** (never on the shipping path): the `qsa_index` counters in
   prefill keep counting schedule steps, so `SAGUARO_SEL_OVERLAP`'s trigger (`prefill.cpp:4628`), the
   FP16-indexer-keys summary's "last QSA layer" test (`prefill.cpp:4688`) and the `SAGUARO_QSA_DUMP`
   record header (`prefill.cpp:4702-4712`) carry the step ordinal instead of the QSA layer ordinal when
   the loop core is active; `verify.cpp`'s profiling/trace `stamp(l, ...)` likewise re-stamps one layer's
   slot once per pass (last pass wins, `verify.cpp:1362-1365`). Mislabeled diagnostics only.
5. **Test gap:** `build_loop_schedule` itself lives in the CUDA-only `loop_adapter.cu` and has no
   host-side unit test (the stub's copy serves Metal only). Its two load-bearing invariants — dense-plan
   identity when off/bypass, and extra-slot ordinals inside the session carve — are covered only by the
   manager's runtime bit-exactness battery (item 1) and the session-size validation. A CPU test (e.g.
   moving the builder next to the stub or a header-inline copy) would pin them; acceptable to defer.
6. **Divergence, unreachable:** the stub's `build_loop_schedule` falls back to interval 4 for
   `qsa_interval <= 0` (`loop_adapter_stub.cpp:31`) where CUDA uses `max(I, 1)`
   (`loop_adapter.cu:1070, 1081, 1091`); `qsa_interval <= 0` would crash `is_qsa_layer`'s modulo first,
   so this can never diverge in practice. Noted for completeness.
7. **Dead-but-ported code** (disclosed, plan step 2): `loop_split_cyclic`, `build_loop_itinerary`,
   `loop_adapter_replicate` (`loop_adapter.hpp:221-227, 117`) compile into every CUDA/HIP build with no
   caller. Harmless; the report's "minus the cyclic multi-GPU machinery" is accurate for the wiring.
8. **History:** the 1f commit message's false "MTP with adapter is refused" line stays in the log (the
   report corrects it without amending, per its disclosure 1). Fine as documented; flagged so nobody
   reads the commit message as fact.

## GPU tests for the manager (none run here — no GPU touched)

Confirming the report's list, in order:

0. **Weights prerequisite:** `Qwen4-35B-A3B-Loop.safetensors` (147.4 MB, sha256
   `072faae7...210b7f2`) present where the run config expects it; the Flash-Next checkpoint is still an
   open item (no URL upstream); the sibling `.json` must match the model (Qwen4 core 16..31 of 48).
1. **Refusals (exit 2, cheap):** `--loop-adapter F --layer-split K` (any cut, incl. same-GPU);
   `--loop-adapter F --batch N`; per-request `loop_passes=` other than 1/N → ERR line, no read.
   NOTE nit 1: the P125j layer-pause case prints no message — the pause is silently disarmed under a
   looped core and kept under `--loop-passes 1`.
2. **Correctness battery:** (a) bit-exactness: identical prompt/tokens/seed with vs without
   `--loop-adapter`, and with `--loop-adapter --loop-passes 1` → outputs bit-identical (plan step 3);
   (b) T=2 smoke, then T=8 (the 160 flag-set slots) and a chunked-prompt boundary case; (c) per-request
   `loop_passes=`/`loop_cd_omega=`/`loop_cd_thinking=` keys, mode change mid-session → fresh read;
   (d) live cache isolation + the LOOPKEY1 trailer on a loop-mode session file; (e) LoopCD with and
   without `--loop-cd-thinking` (defaults 248068 248069); (f) park/restore with the extra per-pass
   GDN/QSA state; (g) VRAM: ~268 MiB FP32 adapter at T=2 + the lazy T=1 bypass graph bank (~100 MiB);
   (h) optional MTP/DFlash2 + loop (untested in either engine; run without speculation first).
3. **A/B eval (plan step 1's decision point):** `tools/quality_score.py`, gpqa-diamond + agentic,
   thinking on, `--max-context 131072`, two engine starts on the same build (stock vs
   `--loop-adapter F --loop-passes 2`); park with the numbers if no accuracy gain worth ~1/3 decode.

## Reviewer notes

- Ran only the CPU test modules the report names (`conversation|session_dir|turn_save|loop_adapter`
  ctest selection, 8/8 green) plus a from-scratch-consistency CUDA compile of
  `scratch/build-lp1-cuda` (compile + link only; nothing executed on a GPU).
- The port's structure matches the report commit-by-commit; every disclosure I could check in code
  (refusals stricter than upstream, session-dir v3 without a loop key, `kv_prefetch_after` standing
  aside, the BF16/GDN-a-b and stub-backend notes, the 1i test adaptations) holds.