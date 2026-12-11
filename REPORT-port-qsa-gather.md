# REPORT-port-qsa-gather

Task: PLAN-port-qsa-gather.md - port PolyStrata PR 623 (open, simplexai-labs/PolyStrata,
"[Engine] poly/qwen4: gather streamed QSA cells on the card for --kv-resident") - on-card QSA
gather for `--kv-resident` into our live Qwen4 path (engines/qfn), CUDA first, bit-exact vs the
resident cache as the bar, a CPU/GPU parity test for the gather, HIP enablement as a second part if
small. Base: saguaro/q1-rel-136-rc5 (v1.3.6-rc5), branch saguaro/q1-port-qsa-gather.

## 1. Verdict

**ALREADY-HAVE, with one test completion.** The mechanism PR 623 lands - gathering the cells a
sparse (QSA) selection names on the card, with no host sync and no CPU copy, for `--kv-resident` -
is in engines/qfn today, implemented by our own block/page design (`kv_stream`, added 2026-09-27 in
0616dfb74e "KV streaming for the QSA layers (engine 0.1.5)", vendored into engines/qfn by
4f780fe714). The slow path PR 623 replaces - a per-token HOST gather (copy the selected ids to the
host and synchronize, memcpy the selected cells into a pinned buffer, upload, attend that one token,
synchronize again, per streamed layer) - is the POLY engine's old `attn_stream_qsa()` path
(engine/src/poly/qwen4.cpp); this tree never had it. Our decode, verify-window and prompt paths all
resolve and read the selection on the device (§3), and the bit-exact bar is already pinned by two
ctest parity tests (§3 rows 11-12).

The one code change this port makes: **kv_window_parity's window KV calls now run for every format
`--kv-resident` streams** - fp16 joins q4_0 / int8 / K8V4, so the byte-for-byte host-copy and
resident-slot checks (the gather's CPU/GPU parity) and the graph replays cover the fourth format
too. Test-only: no engine code changes, the engine binary is unaffected, no runtime behavior
changes, no new switches.

## 2. Sources (and what was not read)

- **REPORT-up-poly-1211.md** - the plan's path (/data/llm/saguaro-q1-up-poly-1211/) is outside the
  worktree and was NOT read (run rules). The same report was recovered from this repo's git history
  (commit 9c432f2039, branch saguaro/q1-up-poly-1211) into scratch/REPORT-up-poly-1211.md (uncommitted,
  scratch is gitignored). Top 10 #2 and the batch-3b row 623 are the plan's input.
- **The PR 623 diff** - the plan's diffs/ path (/data/llm/logs/opencode-dev/plans/q1/upstream-1211/)
  is outside the worktree and was NOT read. The diff was fetched with `gh pr diff 623` (the house
  precedent: scratch/strata/pr*.diff, as port-hip-q4k-down and port-basalt-glm-kv-int8 did) into
  scratch/strata/pr623.diff (uncommitted). The PR is open, 3 commits (1a5e14f9b5, 38b78cc18c,
  251e01ae75), 8 files, +774/-1, all under engine/src/poly/.
- **Scope**: PR 623 targets the poly engine's Qwen4 (monolithic NHD cache, `kv_ring()`,
  `attn_stream_qsa`). Our production Qwen4 runs engines/qfn (the Strata-lineage engine, cell/page QSA
  arena - the basinkv port's note: "this tree's KV is the cell/page QSA arena ..., not upstream's
  monolithic NHD cache"). The plan's anchors match qfn exactly: generate.cpp ~724 =
  engines/qfn/src/program/generate.cpp:724-725 (the `kv` / `kv_resident` options), ~1159 = the
  `--kv-resident` help line at :1159-1163; kv_stream.cu:35-53 = engines/qfn/src/kernels/cuda/
  kv_stream.cu's `runs_of` (the host-to-slot byte-run descriptor, :36-66).

## 3. Mechanism-by-mechanism audit (the port's core)

Every mechanism PR 623 lands, against our tree (all paths engines/qfn/ unless noted; line numbers at
this branch's HEAD~1, the audit's base):

| # | PR 623 mechanism | Our tree | Verdict |
|---|---|---|---|
| 1 | On-card gather: no host sync, no CPU copy; stamp each selected cell once per layer and call, copy from the VRAM ring or from the pinned host copy through its device mapping | `kv_stream_resolve`: resolve_kernel (src/kernels/cuda/kv_stream.cu:91, launched :266) claims the selection's misses on the device (atomicCAS -1 -> -2, one claim per block, ids ascending :105-113), a clock sweep picks victims (:118-152), copy_kernel (:172, :268) reads the missed blocks from the host copy - pinned, device-mapped, kv_stream.hpp:3-6 - zero-copy over PCIe into their slots. Called per token (src/core/layer.cpp:3985 via qsa_kv_resolve :3719) and per verify window (src/core/verify.cpp:2285 rowwise, :2303 batch), device-side, inside the captured graphs | AH |
| 2 | Per-cell epoch stamps (atomicExch) dedup a cell across the call's tokens | Per-block dedup: one lookup per block (ascending ids, kv_stream.cu:105-107), each miss claimed once (:110); slot_stamp holds the resolve epoch (:95, set on every hit :110 and every taken slot :150-160). Block granularity matches the indexer's own: the selection is whole 4-cell blocks plus a partial edge block (qsa_block_topk; kv_stream_parity.cpp's selection() mirrors it) | AH (coarser granularity, exact for our selection shape) |
| 3 | Ring hit reads VRAM; miss reads the host copy via its device mapping | The page table IS the residency map (page_table[block] = slot or -1, kv_stream.hpp:6-7); readers (qsa_decode_attn.cu:1129/:1262, kv_gather_*) go through it unchanged; misses were copied in by row 1's copy_kernel | AH |
| 4 | Decode/MTP windows: each token's cells into rows of their own in a small permanent buffer (window x sel_cap rows), ids rewritten, same attend | qsa_decode_attn_step/batch reads the pools through the page table directly (no gather buffer needed); the non-fast path gathers the selection into b.k_scratch/b.v_scratch (layer.cpp:3992-3999; kv_q8.cu:78/:121/:205, kv_q4.cu:141/:227, qsa.cu:424/:664) and attends the scratch. The MTP drafter's ring (kv_mode 2): static table block -> block % n_slots (kv_stream.cu:215/:272), no resolve - it reads only its window - refilled from the host copy on resume (kv_ring_restore :283) | AH |
| 5 | Cache of older cells: 4,096 rows/layer so a step reads from RAM only cells no earlier step read; per-call cap; cleared on any rewind | The resident window IS a clock-managed LRU over the WHOLE context: a block hit this call takes the epoch and its ref bit and is never a sweep victim (kv_stream.cu:105-116, :127-129); a block hit every call (attention sinks, repeated phrases) is never evicted. No rewind invalidation exists to need: writers write through - the host copy always, the slot only when the block is resident (kv_stream.hpp:16-17; kv_append_* with the host parameter, qsa.hpp:392-395, verify.cpp:2181/:2201) - so "the slots never go stale and nothing needs invalidating - not after a rejected draft, not on a conversation-cache resume" (kv_stream.hpp:16-17) | AH (superset: whole-context LRU vs ring + side cache; the invalidation class is excluded by construction) |
| 6 | Q4_0 keeps a Q8_0 ring and Q4_0 rows in RAM; a RAM-read cell is converted in the gather kernel (dequant_q4_to_q8 arithmetic) | The host copy holds the slots' own format - runs_of (kv_stream.cu:36-66) moves kKvInt8 codes+scales, kKvQ4, kKvF16 and kKvHybrid (K8V4's three runs) as bytes; no conversion exists or is needed - bit-exact by construction (a byte copy) | AH (simpler) |
| 7 | Prompt reads: the expert cache LENDS staging arrays a row per cell (lend_map/lend_give, 16K-cell steps); each QSA call gathers the chunk's cells once; attend the whole chunk with unchanged ids | A prompt read stages the layer's K/V blocks into a VRAM staging pool by DMA (kv_stage_from_host / kv_stage_blocks_from_host, prefill.cpp:3993, take_stage :1181), the read-prefix keep (include/strata/prefill/kv_prefix_keep.hpp, SAGUARO_KV_PREFIX_KEEP) copies only the blocks new to the read, and the QSA attention reads the staged pool through the identity table (prefill.cpp:4768). No host sync on the request path. The lending half is N/A: our window is carved at load (--kv-resident N), the gather scratch lives in the fixed QsaBuffers arena (qsa_buffers_bytes, layer.cpp:3729), and the staging comes from the prefill loan with its own spill handling | AH (different mechanism; lend_map N/A) |
| 8 | Fixed cost ~55-70 MiB VRAM (cell cache + decode buffer + stamps), no toggle (the old path never wins past the ring) | Our fixed costs: the residency map (5 ints/slot + ctl, kv_stream.hpp:86-87) and the window itself - the window IS the feature (--kv-resident N, min 20480 cells, layer.cpp:2675). No toggle exists because there is no old path to fall back to | AH / N/A |
| 9 | HIP, Metal and SYCL keep the host gather (the new kernels compiled out there); HIP enablement is a follow-up | Nothing is compiled out: kv_stream.cu is in the HIP recursive glob (cmake/hip_backend.cmake:136-141) and carries no CUDA-only syntax (atomicCAS / __shfl_up_sync / uint4 / cudaMemcpyDefault - all HIP-supported, the runtime names shimmed by include/maya/hip_compat). The plan itself records that our live Qwen4 runs --kv-resident 32768 at 1M on mortar (HIP), so the path is enabled and in production there | AH (HIP enablement already done; the real gfx1201 build/run stays the manager's) |
| 10 | Covers every streamed KV format (Q8_0, Q4_0, FP16, NVFP4) on CUDA | Ours: int8, fp16, q4_0, k8v4 (runs_of); NVFP4 is not a qfn format. Production Qwen4 runs int8 K/V (saguaro.py:11071-11072: --kv int8 --kv-resident 32768) - the plan's "the formats we run" | AH (our format set) |
| 11 | Bit-exact vs the resident cache (their regression subtest: logits match bit for bit, all four formats, before and after a rewind) | kv_stream_parity (ctest): decoded synthetic sequences into a resident pool and a streamed layer that must evict; the attention outputs are BITWISE equal, all four formats (int8/fp16/q4_0/k8v4), plus the residency map inverts itself, no overflow, the counters add up, and a ring restored from the host copy reads the same values (src/kernels/kv_stream_parity.cpp:1-13, :240-246) | AH - the plan's bar, already pinned |
| 12 | Kernel test qsa_gather_cache: both gathers called directly, every row layout, a cache smaller than the hot set, overfull calls capped; every gathered row and every cached row must be that cell's bytes | kv_window_parity (ctest): the verify window's KV calls exactly as the engine makes them (multi-cell appends with the host copy, batched resolve + attention, plain launches AND graph replays, a layer that must evict, plus a ring), checking (1) the host copy equals the resident reference byte for byte, (2) EVERY RESIDENT SLOT EQUALS THE BLOCK IT HOLDS - the gather's CPU/GPU byte parity - (3) the streamed attention equals the resident one bitwise, (4) the ring reads the same, (5) nothing faulted (src/kernels/kv_window_parity.cpp:1-13, :286-305). Ran q4_0 / int8 / k8v4 - **this port adds fp16**, completing all four streamed formats at the byte level | AH + completion (this port's change) |

Negative controls, the rewind scenario, the per-call cap check: rows 5 and 11-12 cover the classes
(their invalidation-fails-negative-control has no site here - row 5; their overfull-call cap is the
window's own bound, kv_stream.hpp:106-107, overflow flagged in ctl[3] and checked by both parity
tests).

## 4. What changed (files)

- **engines/qfn/src/kernels/kv_window_parity.cpp** - the fp16 arm: Pools::alloc gains the fp16
  branch (k_pool/v_pool, two bytes a value); append_window gains the fp16 branch (one cell per
  launch via kv_append_step - what the engine's own window does, verify.cpp:2201's per-row call;
  the engine has no fp16 steps kernel); the format name string and main()'s format list gain fp16;
  the header comment says so. Commit 55118e9b7b.
- **engines/qfn/CMakeLists.txt** - the kv_window_parity comment: "fp16 / q4_0 / int8 / K8V4". Same commit.
- **No engine code**: the engine binary is unaffected; no runtime behavior change; no new switch
  (the plan's SAGUARO_* naming rule not engaged); feature-OFF is vacuous (no feature added).
- **No CHANGELOG line**: nothing user-visible ships (test-only; the house precedent is
  port-basalt-glm-kv-int8's ALREADY-HAVE, 8233a80184). The plan's "One CHANGELOG line under 1.3.6"
  assumed a runtime port; disclosed here instead.
- **No NOTICE.md line**: no source was ported (the test completion is our own code against our own
  kernels - their qsa_gather_cache tests their kernels and cache layout; nothing shared). PR 623's
  MIT credit rides the commit body, per the plan's "credit ... in NOTICE.md + the commit body" for
  ported source and the basalt precedent's body-only credit for an ALREADY-HAVE audit.

## 5. What differs from the source

Nothing was ported, so the differences are design differences, all disclosed in §3: block/page
granularity with a clock-sweep whole-context window (ours) vs per-cell stamps with a positional ring
plus a 4,096-row side cache (theirs); write-through appends that exclude the staleness/invalidation
class (ours) vs explicit cache clearing on rewind/reset/keep/load_card_rows (theirs); whole-block
DMA staging with a read-prefix keep (ours) vs lent per-cell staging for the read (theirs); the host
copy holds the slots' own format, so no Q4_0->Q8_0 conversion exists (ours). Our decode path needs
no gather buffer at all - the attention reads the pools through the residency map.

## 6. Tests run here (CPU-only / compile-only) and results

The plan names no test module, so none was run (run rules). What ran:

- `g++ -std=c++20 -fsyntax-only` over the changed file (the host compile the build gives a .cpp): rc 0.
- Full build in a NEW dir, scratch/build-qsa-gather: cmake configure rc 0 (sm_75, nvcc 13.1,
  -DSAGUARO_ENABLE_CUDA=ON -DSAGUARO_BUILD_TESTS=ON); `cmake --build --target kv_window_parity -j 8`
  under nice -n 19: compiled and linked, rc 0, **no warning from the changed file** (the log's
  warnings are pre-existing unused-code ones in other TUs). The binary was NOT run - it is a GPU
  test and no GPU work was done here.
- tools/check_pre75.py: rc 0 (184 CUDA sources, engines/qfn included).
- tools/check_hip_compat.py: rc 0 (the root-tree gate; it does not scan engines/qfn - the dflash2
  HIP port's finding stands. The changed file is host-side C++ using engine API only, no new device
  syntax, so the HIP compile of the target is by-construction safe; the real hipcc build is the
  manager's).
- No GPU of any kind: no CUDA/HIP test binary run, no engine, no nvidia-smi.

## 7. The exact card test for the manager

1. Build engines/qfn the usual way (tools/qfn/build.sh or the setup's own line) and run the two
   parity tests, one at a time:
   - `ctest -R kv_window_parity --output-on-failure` - expected: PASS, now EIGHT rows (fp16, q4_0,
     int8, k8v4 x direct/graph), each with `host/ring-host bad 0, stale slots 0`, misses > 0 and no
     overflow. The fp16 rows are new and have never run anywhere - this is their first run.
   - `ctest -R kv_stream_parity --output-on-failure` - unchanged (four formats), re-run only to
     confirm the tree is green beside the new arm.
2. No engine re-measurement is owed: the engine binary is unchanged (test-only). The standing
   Qwen4 --kv-resident long-context runs (4x T4 at 1M, mortar) are untouched by this branch; if the
   manager wants the "within 11% of full-resident PP" class of figures for OUR path, that is a card
   A/B against the resident cache (SAGUARO_KV_MAIN_OFF=1 keeps the main layers fully resident,
   layer.cpp:1553-1556) - a measurement task, not a port obligation.
3. HIP (mortar, gfx1201): the gfx1201 build compiles the test target; kv_window_parity there is
   optional (the fp16 arm adds no device syntax).

## 8. Open questions

1. **The ranking vs the tree**: the 1211 report ranked PR 623 top-10 #2 (P) on the poly engine's
   measured win (PP 293 -> 1,661, TG 53.2 -> 74.4 at 240K). For our qfn engine the same mechanism has
   been in the tree since engine 0.1.5 (2026-09-27). If the manager expected a measurable win here,
   the expectation rests on the poly engine's numbers, not ours - our long-context path was never on
   the per-token host gather.
2. **The new fp16 arm has never run** (added here, built here, run by no one): its first run is the
   manager's ctest. Risk is low - the fp16 pool layout mirrors kv_stream_parity's fp16 arm and the
   append mirrors verify.cpp:2201 - but the arm is new.
3. **The poly engine keeps the old path**: ref/polystrata/engine/src/poly/ (the reference copy) still
   carries the per-token host gather. We ship no poly-engine Qwen4 (production Qwen4 is qfn), so
   there is nothing to do; if a poly-engine model ever ships, PR 623 becomes a direct port and this
   report's §3 table is the map.
4. **The plan's diffs/ inputs were not read** (outside the worktree, run rules); the gh-fetched PR
   diff (the PR's own 3 commits) is the authoritative source, and the report was recovered from git
   history - both disclosed in §2.
5. **Report committed though the plan says uncommitted**: the operator's instruction ("write
   ./REPORT-port-qsa-gather.md ... and commit it") wins, the house way (the earlier port reports
   record the same conflict). The file sits in the shared info/exclude (:1089, queried through git
   check-ignore, never read) and is force-added past it; PLAN-port-qsa-gather.md stays uncommitted
   per the plan's rule (exclude :1088).
6. **kv_window_parity's fp16 ring arm**: the ring check (row 4 of the test) now also runs fp16 - the
   ring path is format-generic (kv_ring_restore's runs_of else-branch), so it should pass as the
   other formats do; flagged only because it is new coverage, not a known risk.

## 9. Bottom line

The port's mechanism audit (§3) finds every piece of PR 623 already in engines/qfn - the on-card
gather has been our --kv-resident design since engine 0.1.5, bit-exact by construction (byte copies,
write-through appends, an authoritative host copy) and pinned by two ctest parity tests. The one
deliverable the plan named that was genuinely missing - a CPU/GPU parity test for the gather covering
every streamed format - is completed: kv_window_parity's fp16 arm (commit 55118e9b7b), built clean
here, first run on the manager's card. No engine code changed, no GPU was touched, and the long-
context path (4x T4 at 1M, mortar) needs no re-measurement for correctness - only the standing
A/B would tell us where our path sits against the resident cache, and that was never in question.