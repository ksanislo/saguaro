# REPORT-k5-qengine-survey — performance ideas Saguaro could lift from QEngine

Plan: `PLAN-k5-qengine-survey.md` (k5, READ-ONLY). Run: unattended, 2026-12-05, branch
`saguaro/q1-k5-qengine-survey`.

## What changed, files, tests

- **No source files changed.** This was a read-only survey; the only tracked file added is this report.
- `scratch/qengine/` — shallow clone of https://github.com/bpx03/QEngine at HEAD `e836bdd` ("QEngine 1.7.1",
  `scratch/qengine/VERSION` = 1.7.1), 5.8 MB. Treated as untrusted: **never built, never run**, read only.
  `scratch/` is gitignored, so the clone is not committed.
- `scratch/PERF-LEDGER.md` — **not created**: see the ledger note below.
- **Tests run: none.** Nothing was built or modified, and the run is GPU-forbidden (cards serve other work).
  There were no CPU-only tests to run either: no code changed. The GPU-side verifications that a future
  implementer of each idea would need are listed under "GPU tests left to the manager".

## Ledger note (deviation from the plan, forced)

The plan says to read `/data/llm/docs/PERF-LEDGER.md` and copy it into the worktree first. The sandbox refused
every access outside the worktree (the run rules also forbid it), and the ledger is **not in this tree or its git
history**: `docs/FEATURES.md:12` states "docs/PERF-LEDGER.md does not exist in this tree", and no file matching
`*ledger*` exists in any branch or commit (`git log --all`, `git ls-tree`). I used **`docs/DIVERGENCE.md`** as the
in-tree proxy: it quotes `ref/PERF-LEDGER.md` line by line for every gain it records (docs/DIVERGENCE.md:10-11),
and its "measured and not shipped" / "not taken" entries are exactly the done/failed list the plan says to skip.
Every idea below was checked against DIVERGENCE's QFN section (docs/DIVERGENCE.md:470-589) and the other engine
sections; ideas it lists as done, failed, parked or rolled back are not proposed (they appear in the skip list).

## What QEngine is

- **Repo / license.** https://github.com/bpx03/QEngine, v1.7.1. **MIT** (`scratch/qengine/LICENSE`, "Copyright
  (c) 2026 Krzysztof Jagus"); versions up to 1.3.5.7 were PolyForm Noncommercial 1.0.0 (README.md:397-398) — the
  shallow clone is current, so everything surveyed here is MIT and liftable with attribution. Saguaro is MIT too
  (LICENSE), so code or ideas transfer cleanly. Model weights are not in the repo and keep their own licenses.
- **Engines.** Seven C++/CUDA engines behind one Python server (OpenAI + Anthropic APIs): Qwen3.8-Flash-Next
  (`src/flash/`, `libqflash.so`), Qwen3.8-27B (`src/engine.cpp`, `src/model.cpp`, `libqengine.so`),
  Qwen4-35B-A3B, DeepSeek-V4.1-Flash (`src/dsv4/`), GLM-5.3-Flash (`src/glm/`), gpt-oss-120b (`src/gptoss/`),
  Inkling-2-Mini (`src/inkling/`), plus shared kernels in `src/kernels/`.
- **Hardware.** NVIDIA RTX 3000/4000/5000 only (sm_86/89/120), CUDA 13.1, Linux; tuned on **one home machine:
  3× RTX 3090 24 GB, PCIe 4.0 x16, GPU P2P via a patched open-kernel-module driver, one NUMA node** (README.md:11-12,
  29-31; docs/hardware.md:8-16; docs/benchmarks.md:8-10). No Pascal/Turing, no BF16-less cards, no AMD, no Metal,
  no AVX1 hosts (the DeepSeek CPU lane is AVX2: `src/dsv4/gguf_lane_avx2.h`). Our targets (T4 sm_75 at a 70 W cap
  on long reads, P40 sm_61 DP4A, RX 9070 XT HIP, Metal, AVX1-only Xeons, PCIe 3) are all outside its support
  matrix — ideas must be re-reasoned per hardware, which is done below.
- **Claimed numbers and whether they are measured or asserted.** The README model table (README.md:19-27:
  Flash-Next 320/454 tok/s single-stream decode narrative/code, 8,254/8,390 tok/s prefill at 10K/90K; 27B 275/524
  and 6,188/4,994; etc.) is **measured**: each row names the build and date (README.md:29-31), the method is
  documented (club-3090 `bench.sh` / `concurrency-probe.sh`, docs/benchmarks.md:16-32), and quality is a measured
  next-token KL against BF16 on a public reference set plus an 8-pack task suite (docs/benchmarks.md:36-105:
  Flash-Next KL 0.114, top-1 89.6%; 27B KL 0.0154). Per-feature micro-gains in docs/advanced.md:69-160 carry
  measured off-switch A/B numbers and are tagged bit-identical or answer-changing — an unusually disciplined
  register, directly comparable to our PERF-LEDGER practice. **Asserted or third-party**: community runs (4× RTX
  5080, 2× 5090, modded 3080s — hardware.md:12-14, 189-191) are reports, not verified; "4000/5000 series ... may
  have speed left unused" (hardware.md:16-17); the `FLASH_PAR=auto` pick model (hardware.md:130-132) is a
  calibrated heuristic; vision has "No vision quality benchmark yet" (advanced.md:297). The no-P2P and small-card
  tables (hardware.md:31-40, 107-111) are measured with VRAM artificially constrained on the author's 3090s.
- **Why it is a useful comparison despite the different hardware.** QEngine's `src/flash` serves **the same model
  family as QFN**: Qwen3.8-Flash-Next, 48 layers (36 Gated DeltaNet + 12 sparse-attention), 512 routed experts
  top-10 + shared expert, 4-stream hyper-connections, a per-layer n-gram embedding table (51.8 GB INT8), FP8 KV
  with an indexer selecting top-512 blocks beyond 2K (docs/models/qwen3.8-flash-next.md:12-27). Its code even
  tracks the same optimization series as Strata/QFN — internal tags `[qfn-bdec4/5-*]`, `[q35-dnconvf]`,
  `[q27-samp-par]` appear in `src/flash/flash.cu`, `flash_batch.cuh`, `src/kernels/sample.cu`. The workloads
  differ: QEngine is tuned for 16-64 concurrent agent conversations on 3× 3090 with P2P; QFN on our box serves
  1-2 chats across 4× T4 with experts streamed from a pinned RAM tier over PCIe 3 at a 70 W cap
  (docs/DIVERGENCE.md:13-15, 503-508). Concurrency-scheduling ideas therefore transfer poorly; kernel, cache,
  KV, MoE-offload and host-memory ideas transfer well.

## Method

Clone read-only; QEngine docs (README, hardware, benchmarks, api, advanced, model pages) mapped first, then each
hot path the plan names — kernels, scheduler, KV, MoE experts, prompt processing, speculative decoding,
multi-GPU split, CPU offload — traced to code on both sides, and checked against DIVERGENCE's done/failed list.
QEngine citations are `scratch/qengine/...` at HEAD `e836bdd`; QFN citations are in-tree.

## Ranked ideas

Gain estimates are reasoned for **our** hardware (T4 sm_75 power-capped, PCIe 3, AVX1 Xeon host; P40 sm_61;
RX 9070 XT HIP; Metal), not copied from QEngine's 3090 numbers. "Exact" = same tokens / bit-identical by
construction or by QEngine's own off-switch tag. License: MIT on both sides for every item; lifted code needs the
copyright notice kept (and QEngine's own MIT header where a file is copied).

### 1. Pressure-adaptive idle VRAM reclaim for the expert cache

- **What.** QEngine moves an idle conversation's KV/state to the host-RAM archive so the expert cache gets its
  VRAM back, with the wait set by pressure, not a fixed timer: 2 s (`FLASH_EC_RECLAIM_FAST_S`) while the expert
  cache holds < 90 % of its slots and another conversation is decoding, else 30 s; an idle conversation sitting
  above every still-generating one leaves after 0.5 s (`FLASH_EC_RECLAIM_ABOVE_S`); under archive pressure the
  reclaim may evict LRU-first, never the moving conversation (docs/advanced.md:77, 81-82;
  `scratch/qengine/src/flash/flash_capi.cpp:1375-1405`, `scratch/qengine/src/flash/kv_evict.h:85`). Measured
  effect: the expert cache stops being starved by idle conversations during n-way decode.
- **QFN has it?** Partially. QFN's elastic slots park an idle conversation and give VRAM back to the expert
  cache, but on a **fixed** idle timer: `SAGUARO_ELASTIC_IDLE_S` default 120 s
  (`engines/qfn/src/program/generate.cpp:260-273`), live config 300 s (docs/DIVERGENCE.md:506). No pressure
  condition, no "above every generator" rule. The give-back machinery exists (`elastic_idle` lambda,
  `engines/qfn/src/program/generate.cpp:15245`, `:20010-20017`); what is missing is QEngine's *policy*.
- **Expected gain on our hardware.** The T4 box runs the expert cache hard (RAM tier over PCIe 3, 71 GiB tier,
  docs/DIVERGENCE.md:677-681) and serves n2-n4 chats (live `--parallel` up to 4). With a 300 s timer, a
  conversation that finishes its turn keeps its slot VRAM for 5 minutes while the *decoding* conversation's
  experts stream from RAM. Under QEngine's rule that VRAM returns in 2 s when the cache is short and another
  conversation decodes → fewer RAM-tier expert reads during n-way decode. Plausible +1-3 % on n2 decode (the
  cache-hit rate rises exactly when it matters); solo decode unchanged. Policy-only change.
- **Hours.** 8-16 (policy in the `elastic_idle` path + a pressure input from the expert-cache fill level;
  parity tests exist: `park_policy_test.cpp`, `giveback_policy_test.cpp`, `slot_idle_test.cpp`).
- **Exactness risk.** Low: placement-level only (same weights, same compute); QEngine tags the analogous move
  exact. The evict-under-pressure rule can drop a conversation's archive copy (recompute on return) — keep that
  off initially.
- **GPU tests (manager).** T4: n2 decode A/B with one chat idling mid-run (`SAGUARO_ELASTIC_IDLE_S=300` vs the
  new policy), expert-cache hit counters on; 4× T4 live-profile soak.

### 2. Host-RAM planner that fits the machine + staged runtime pressure response

- **What.** QEngine plans every host-RAM consumer from `MemTotal`/`MemAvailable` at boot in a fixed priority
  order (host-backed experts first, never reduced; then the n-gram table; then archive + pinned prompts; KV pool
  down to seats×window, then one window, last) — `scratch/qengine/src/host_budget.h:1-30`, docs/hardware.md:283-300
  — and while serving runs a pressure monitor (PSI `/proc/pressure/memory`, swap-in rate, MemAvailable) that
  gives memory back in 5 logged stages (hold growth → free slabs → shrink archive → drop pinned prompts → unpin
  the n-gram table), recovering one stage per 30 s of calm — `scratch/qengine/src/host_pressure.h:1-25`,
  docs/advanced.md:795-831. Background pinning pauses adaptively when registration is slow (issue #32;
  docs/models/qwen3.8-flash-next.md:87). Motivation recorded verbatim: a 128 GB box at ~110 GB RSS swapped and
  "every rank stalled 51.6 s in a launch" (host_pressure.h:3-5).
- **QFN has it?** Only the static half: setup sizes the RAM tier as RAM − 20 GiB
  (`tools/qfn_fit.py:29`, `resident_budget_gib()` at `:161-162`), refuses/warns/scales down at setup
  (docs/DIVERGENCE.md:675-681). At runtime the engine warns when lendable slots cannot be kept
  (`engines/qfn/src/core/expert_source.cpp:4528-4539`) but does not sense pressure or shed in stages. THP and
  page-cache handling are already covered and in places ahead of QEngine's
  (`engines/qfn/src/core/pinned.cu:247-316` with the #771/#2126 lessons; `posix_fadvise` DONTNEED in
  `engines/qfn/src/core/expert_source.cpp:881, 4090-4101, 4441-4443`).
- **Expected gain on our hardware.** No speed gain on the dedicated 92 GiB T4 box. The gain is for **user
  machines** (Saguaro is installed on home PCs): a RAM tier sized from a setup-time guess plus another program
  growing later is exactly QEngine's swap-stall scenario; staged give-back keeps decode alive instead of
  stalling in reclaim. Also directly relevant to the RX 9070 XT runs where the box swapped until `--ssd-cache
  auto` (docs/DIVERGENCE.md:227-235, 342-350). This is robustness, priced as such.
- **Hours.** 40-80 (planner is mostly a port of the priority order into `tools/qfn_fit.py` + a load-time check;
  the runtime monitor + staged shed needs hooks into the RAM tier, session store and pin paths; log lines and
  `/metrics` exposure to match house style).
- **Exactness risk.** None at the token level (memory placement); the n-gram/PLE unpin stage would change read
  latency, not values — QEngine's table is the same bytes from the page cache (docs/advanced.md:816-818).
- **GPU tests (manager).** None strictly (host-side); validate with a RAM-limited run (`systemd-run -p
  MemoryMax=`) on the T4 box and one 9070 XT soak with the archive forced full.

### 3. MTP draft-layer elision in prefill batches (MTPB_KV + MTP_1ROW)

- **What.** With MTP drafts on, a prefill batch that does not end the prompt fills only the draft layer's
  attention cache instead of running the whole draft layer, and the batch that ends a > 512-token prompt runs
  the rest of the draft layer only for the last row (the one that makes the first draft): ~3 % faster time to
  first token at 4K, output the same — `scratch/qengine/src/flash/flash.cu:7948-7952`, `:8452-8456`,
  docs/advanced.md:132-133.
- **QFN has it?** The plumbing exists but the elision does not: QFN's prefill feeds the drafter through
  `Prefill::draft_kv` (`engines/qfn/src/prefill/prefill.cpp:2022-2032`, `SAGUARO_MTP_BATCH`), and the verify
  window's drafter K/V catch-up is switchable (`SAGUARO_MTP_CATCHUP_ALL`,
  `engines/qfn/src/core/mtp.cpp:80-86`). Whether QFN's prefill runs the full draft layer per chunk/row needs a
  read of `draft_kv`'s body before porting — that is the first hour of the work.
- **Expected gain on our hardware.** Our headline workload is long reads (TTFT on 22K-77K prompts), so a TTFT
  lever is welcome — but QEngine's 3 % was on compute-bound 3090 prefill; T4 reads are copy-bound (experts from
  the RAM tier) and the draft layer is a small slice of a chunk. Realistic T4 gain: well under 1 % on reads,
  possibly ~1-3 % on *warm short appends* (the agent shape, where the draft layer runs per append batch and
  copies are cached). P40/9070 XT similar reasoning. Measure before porting if short-append TTFT matters.
- **Hours.** 16-24 (verify QFN's current draft_kv behavior, then the two elisions + parity: `verify_parity.cpp`,
  `spec_verify_parity.cpp`, `dflash2_parity.cpp` are the harnesses).
- **Exactness risk.** Low: QEngine tags both bit-identical (the draft layer's output for non-last rows is
  unused; the K/V fill is the same state). Our own chunk-rounding rules (docs/DIVERGENCE.md:351-355 for MM3)
  mean any change to *what* prefill computes must go through the KL harness.
- **GPU tests (manager).** T4: TTFT A/B on 4K warm appends and a 32K cold read; KL harness (`tools/qfn/kl.py`)
  on the 8-pack prompt set.

### 4. First-start GEMM autotune with a fingerprinted, persistent table (fills the P40 hole)

- **What.** QEngine tunes its GEMM tile shapes/splits per card count at first start and caches the table in
  `~/.cache/qengine` (README.md:159); the table is written **once** by the first process that tunes a key,
  fingerprinted (build, model, cards, driver), and only keys the file lacks are tuned, so results are stable
  across restarts on a machine — `scratch/qengine/src/kernels/gemm.cu:4131-4142`. The same discipline guards the
  link-probe/decode-calibration cache: keyed on card UUID, link, clocks, driver; re-measured when any changes;
  refused when another process used the cards during measurement; 30-day expiry
  (`scratch/qengine/src/kernels/comm_cache.h`, docs/advanced.md:946-970).
- **QFN has it?** The offline half: the sm_75 stack is hand-tuned and on by default
  (`engines/qfn/include/strata/core/sm75_series.hpp:24-37`, docs/DIVERGENCE.md:475-485); P40 has **no defaults
  table yet** — `nv_default_env()` carries an empty `mj == 6 && mn == 1` entry and `tools/card_tests/p40_sweep.sh`
  is the sweep that would fill it (docs/DIVERGENCE.md:567-571); the AMD hipBLASLt table is measured (+12 % on 8K
  reads) but **not shipped** because it "makes two loads differ" (docs/DIVERGENCE.md:554-557). What QFN lacks is
  QEngine's *runtime* half: an autotune harness whose output is a frozen, fingerprinted file.
- **Expected gain on our hardware.** Unknown until measured — that is the point: the sweep *is* the measurement,
  and it can run on the actual user's card (clocks, RAM tier, PCIe generation) instead of one lab P40. For P40
  the ceiling is the IK2-analogous Pascal tuning already banked (+4.9 % reads on QFN, docs/DIVERGENCE.md:564);
  for the 9070 XT it could ship the hipBLASLt gain (+12 % on 8K reads) *without* the load-differing problem,
  because the table freezes after first write and is keyed to the machine. Across-machine answer differences
  remain (kernel choice varies) — same class as today's per-arch kernels, but it must be stated in the release
  notes and the parity harness must run per table.
- **Hours.** 60-100 (autotune over QFN's GEMV/MMQ/attention shapes per arch, cache file + fingerprint + busy
  check, `p40_sweep.sh` repurposed as the seed, CI syntax checks via `tools/hip_syntax_check.py` for the HIP
  side).
- **Exactness risk.** Medium and known: within a machine, exact after the first write; across machines, answers
  can differ at near-ties (the reason the hipBLASLt table was held back). Needs Ken's call on the policy, and
  the KL harness per shipped table.
- **GPU tests (manager).** P40: run the autotune, then `tools/card_tests/p40_sweep.sh` A/B + the bit-exact
  `gemm_f32_parity` re-run (docs/DIVERGENCE.md:565-566 says re-run it when CUDA changes); 9070 XT: the
  hipBLASLt-table A/B from ref/reports/REPORT-qfn-amd.md:169-180 reproduced through the new cache path.

### 5. VRAM adaptivity when another process takes the card's memory

- **What.** QEngine watches free VRAM every 200 ms; when another process takes it, resident expert groups move
  to host memory in 32 MB chunks (≤ 256 MB per step, so host time per step is bounded) at the **same address**
  and come back when the memory is freed; an emergency reserve is given up before a step that cannot get a
  graph — `scratch/qengine/src/flash/flash.cu:3062-3120`, `flash.h:1094`, docs/advanced.md:92-93, 111,
  122-124; docs/api.md:253-264 (measured: an app taking 1/2/4 GB mid-run, every request still served, speed
  back after).
- **QFN has it?** Partially: a static `--vram-reserve-mib` (live Q8 config uses 689/687,
  docs/DIVERGENCE.md:494-495) and its own give-back path (elastic slots, `giveback_policy_test.cpp`,
  `slot_give_guard_test.cpp`), but no reaction to *external* theft and no chunked same-address residency for
  expert groups. Related open item on our side: the AMD VRAM reserve is 3072 MiB whether or not a display drives
  the card (docs/DIVERGENCE.md:695-698).
- **Expected gain on our hardware.** Zero on the dedicated T4 box. Real for home users whose card also drives a
  desktop (QEngine supports this explicitly, README.md:152) and for the 9070 XT install reports where the
  reserve question is open. It converts "OOM / refuse" into "slower but serving" — the expert groups read from
  the RAM tier instead, which QFN already does by design.
- **Hours.** 24-40 (VMM-chunked expert residency like QEngine's `FLASH_VRAM_CHUNK_MB` + an NVML/rocml free-memory
  watcher off the step path + the HIP path through `include/maya/hip_compat`).
- **Exactness risk.** Low: same weights, read from host when evicted (QEngine tags the move exact; only which
  copy answers changes). Placement-level answer shifts only if a group is mid-copy — QEngine bounds that with
  the per-step cap.
- **GPU tests (manager).** T4 + 9070 XT: a second process allocating/freeing VRAM mid-decode (QEngine's test
  shape, docs/api.md:262-264), decode speed recovery after free.

### 6. Fuse the DeltaNet causal conv into the in-projection kernel (decode)

- **What.** QEngine runs the GDN causal convolution inside the in-projection kernel: one launch less per
  DeltaNet layer per step, bit-identical — `scratch/qengine/src/flash/flash.cu:5514-5519` (`[q35-dnconvf]`),
  docs/advanced.md:150. The prefill analogue (front end inside chunk prep) is `FLASH_DNF`,
  docs/advanced.md:153.
- **QFN has it?** No: QFN's decode conv is its own kernel, one thread per channel
  (`gdn_conv_kernel` / `gdn_conv_step`, `engines/qfn/src/kernels/cuda/gdn.cu:97-99, 174-176`); the fused GDN
  kernel that exists (`engines/qfn/src/kernels/cuda/fused_gdn.cu:17-60`) fuses the state-update+norm, not the
  conv. 36 GDN layers → 36 launches saved per step.
- **Expected gain on our hardware.** Launch overhead is ~2-3 µs a launch on T4 → ~70-100 µs/step against a
  10-25 ms step: 0.3-1 %, and DIVERGENCE's hardware note warns a kernel faster in isolation can be flat on the
  power-capped T4s (docs/DIVERGENCE.md:13-15). The better cases are the cards where launch cost is relatively
  higher: P40 (sm_61, no graphs in places), HIP (gfx1201), Metal (encode dispatch). Same-weight, same-order
  fusion → parity-testable against `gdn_parity.cpp` / `gdn_chunk_parity.cpp`.
- **Hours.** 8-16 per backend (CUDA first; HIP via the compat layer; Metal separately).
- **Exactness risk.** Low: QEngine tags it bit-identical; our own fusion must keep the conv's accumulation order
  (the `gdn_parity` harness decides).
- **GPU tests (manager).** T4/P40: step-time A/B at solo and n4; `gdn_parity`, `fused_gr`-style parity suites;
  9070 XT: `tools/hip_syntax_check.py` then the same A/B.

### 7. Non-finite output guard (fail the request, not the user's trust)

- **What.** QEngine's output-head guard fails a request whose forward produced non-finite values instead of
  emitting garbage tokens, and logs instead of stopping by default (`FLASH_GUARD`, docs/advanced.md:110;
  `scratch/qengine/src/flash/guard_rule.h`; docs/api.md:245-246). It is also their early-warning for a flaky
  PCIe link (docs/api.md:236-240 pairs it with the P2P data check).
- **QFN has it?** No: QFN validates *inputs* (temperature, top_p — `engines/qfn/src/program/generate.cpp:3966-3990`)
  but nothing checks a forward's outputs for finite values before they are sampled and streamed.
- **Expected gain on our hardware.** No speed gain; it converts a class of silent corruption (a dying card, a
  bad PCIe slot — plausible on home rigs with risers/switches, QEngine's whole `FLASH_COMM=ce` troubleshooting
  section, docs/api.md:234-240) into a clean per-request error with the server surviving. Cheap insurance for
  an unattended product.
- **Hours.** 8-16 (a finite check on the sampled row's logits or the final hidden state per step, request-scoped
  failure path; the batch path needs the per-row flag, not a whole-step kill).
- **Exactness risk.** None when clean (off-path); a faulting request changes from "garbage tokens" to "error" —
  a behaviour change to note in CHANGELOG.
- **GPU tests (manager).** Fault injection via the existing test hooks; one T4 soak to confirm no false positives
  (QEngine ran it long enough to call non-finite fp16 "not seen in testing", docs/advanced.md:291).

### 8. Engine-side step watchdog with bounded diagnostics and exit-for-restart

- **What.** QEngine bounds every GPU wait: an engine step that has not finished in `FLASH_RUN_TIMEOUT_S` (120 s)
  or no scheduler progress for `QE_HANG_S` (180 s) fails the open requests at once, writes bounded diagnostics
  (stacks, nvidia-smi), and **exits 75** so Docker/systemd restarts it; the watchdog disables itself under
  profilers/debuggers; every collective wait is bounded (`QE_COLL_TIMEOUT_MS`, 20 s) with a named rank in the
  error — docs/api.md:234-240, docs/advanced.md:775-789, `scratch/qengine/src/kernels/watchdog.cu`,
  `scratch/qengine/src/flash/graph_oom.h`.
- **QFN has it?** Server-side only: a request whose engine prints nothing for a long time is flagged as "lost
  step" (#481, `engines/qfn/serve/server.py:393-397`, `:3314`) and disk-session waits have allowances
  (`SWAIT`). There is no engine-side step timer that fails requests and exits for the supervisor
  (grep of `engines/qfn/src/program/generate.cpp` finds no timeout path; the Saguaro side has crash traces from
  the g1 work but not this).
- **Expected gain on our hardware.** Unattended-box recovery: a wedged card (Xid, a stalled copy engine) ends
  with a clean error to open requests and a restart by llama-swap instead of a hung server holding the cards —
  the failure mode QEngine's issue #32 (a stalled log reader causing a collective timeout that killed the
  process) and the exit-75 contract exist for. No speed gain.
- **Hours.** 16-32 (a step-deadline check on the serve loop + request failure plumbing through
  `engines/qfn/serve/server.py` — remember the generated-file rule: change `engines/qfn/serve/server.py` and
  re-run `tools/saguaro/extract_qfn_engine.py`, never hand-edit `serve/qfn_engine.py`; supervisor-interaction
  care so llama-swap's own polling is not fought, cf. docs/DIVERGENCE.md:621-624).
- **Exactness risk.** None (off-path); the timeout value must exceed the longest legitimate read (a 77K read on
  4× T4 is minutes — make it a progress-based deadline, not absolute, like QEngine's `QE_HANG_PREFILL_TPS`
  allowance, docs/advanced.md:779).
- **GPU tests (manager).** T4: inject a stall (SIGSTOP a worker in a debug build), confirm requests fail,
  diagnostics land, exit code restarts cleanly under llama-swap.

### 9. Async logging so a stalled log reader never holds a GPU step

- **What.** QEngine buffers engine log lines in memory and a writer thread passes them to stdout/stderr, with
  drop-when-behind and a flush on every exit path including crash signals — docs/advanced.md:790-791
  (`QE_LOG_ASYNC`), motivated by issue #32 where a rate-limited journal stalled a tee and the stall ended the
  process with a collective timeout at a slot hand-off.
- **QFN has it?** No: the engine `fprintf`s to stderr synchronously from step threads throughout
  (`engines/qfn/src/program/generate.cpp`, e.g. the trace lines at `:12191-12197`; QEngine's own history shows
  how this kills a run under a slow reader). Saguaro runs under systemd/llama-swap with high log volume, so the
  exposure is real.
- **Expected gain on our hardware.** No throughput gain; removes a tail-latency/liveness failure (a stepped-on
  step when journald rate-limits). Also makes the 70 W-capped read runs' trace lines free.
- **Hours.** 8-16 (ring buffer + writer thread in the engine's log path; keep the exit-path flush; the serve
  side already tees to files).
- **Exactness risk.** None (logging only; ordering within a stream preserved).
- **GPU tests (manager).** None beyond a soak with a deliberately slow reader (`sleep`-piped stderr).

### 10. Inner-dimension splits for the router and DeltaNet a/b in wide batched steps

- **What.** For batched decode steps of 17-32 rows, QEngine splits the router's K and the DeltaNet a/b
  projections' inner dimension over 2/4 blocks per output tile so more SMs work on these small matrices:
  8 concurrent sequences 24.3 → 23.6 ms/step (~3 %), next-token KL stayed level (0.113 vs 0.114) —
  `scratch/qengine/src/flash/flash.cu:6385-6401` (`[qfn-bdec-rks]`), docs/advanced.md:136. The companion
  multi-block job builder (`FLASH_JOBS_NB`, 8.1 → 5.9 µs/layer, bit-identical) is at
  `scratch/qengine/src/flash/flash.cu:6399-6401`, docs/advanced.md:137.
- **QFN has it?** No: QFN's router is the llama.cpp topk-moe adaptation with no inner split
  (`engines/qfn/src/kernels/cuda/native_router.cu:1-2`), and QFN's batched-decode expert path has no single-block
  job builder to parallelize (different structure — `native_moe.cu`/`moe_mmq.cu` build work per launch).
- **Expected gain on our hardware.** Scales with rows: QEngine's 3 % is at 8 conversations; QFN runs `--batch 8`
  with piped MTP up to 4 chats (docs/DIVERGENCE.md:486-489, 529-530), so rows of 8-40 do occur, but on T4 the
  step is weight-streaming-bound and the router is a small slice — expect ≤ 1 % at n2-n4, more on the 9070 XT
  where compute is relatively cheaper. The job-builder piece (~100 µs/step) is worth less on T4 than its
  3090 numbers suggest.
- **Hours.** 24-40 (two kernels + parity; the sum order changes → near-tie answer shifts must go through the KL
  harness, as QEngine's own KL-flat note implies).
- **Exactness risk.** Medium: answer-changing at near-ties by construction (different summation order); QEngine
  measured KL flat but that is their model/run, ours must be measured (`router_top10_parity.cpp`,
  `gdn_parity.cpp`, KL harness).
- **GPU tests (manager).** T4 + 9070 XT: n2/n4 decode A/B at `--batch 8`; KL harness on the 8-pack set.

### 11. Build the next prefill batch's PLE/n-gram rows on a helper thread (verify first)

- **What.** QEngine builds the next batch's n-gram input rows on a helper thread while the current batch runs on
  the GPUs, in pinned memory the cards copy from directly: the GPUs no longer wait ~8 ms for the host between
  batches, TTFT 1-2 % lower at 8K-90K, same output — `scratch/qengine/src/flash/ngram_ahead.h:11, 138`,
  `scratch/qengine/src/flash/flash_main.cpp:1187`, docs/advanced.md:144 (`FLASH_PF_AHEAD`).
- **QFN has it?** Half: QFN's PLE reader is already async at the *file* level — one io_thread owns every
  DirectFile call and `issue` only builds jobs and wakes it (~11 µs)
  (`engines/qfn/src/ngram/ple_reader.cpp:95-98`), with a set-associative row cache (`:33-50`) and batched K/V
  projections in verify (`SAGUARO_PLE_BATCH`, `engines/qfn/src/core/verify.cpp:1344-1354`). What is unverified
  is whether QFN's *row-build* (the embedding lookups + projection inputs between prefill chunks) sits on the
  critical path. **First hour: profile a 32K read on the T4 box and find the between-chunk host gap before
  writing any code.**
- **Expected gain on our hardware.** If the gap exists, it is worth more here than on QEngine's box: the T4
  host is an AVX1-only Xeon (docs/DIVERGENCE.md:663-664), so host-side row work is relatively slower than on
  the author's machine, and reads are our headline workload. QEngine's 1-2 % TTFT is the ceiling; the T4 share
  could be larger or zero — measure first.
- **Hours.** 4 (profile) + 16-24 if the gap is real.
- **Exactness risk.** Low: same rows, same order if the builder keeps per-chunk sequencing; QEngine tags it
  same-output.
- **GPU tests (manager).** T4: TTFT A/B on 8K/32K/77K reads once the profile shows a gap.

### 12. Opt-in deterministic batched decode (a QA investment, not a speed one)

- **What.** QEngine offers fixed-order reductions that make output independent of batch shape and machine state:
  `FLASH_ATTN_CHUNK=1` (measured cost: 8 agents −8.6 %, burst TTFT +125 ms, docs/advanced.md:106),
  `FLASH_DEC_INV` (same attention kernel/exchange for > 8 rows, docs/advanced.md:108), `FLASH_MOE_WIN` +
  `FLASH_MOE_DN_FX` (ordered/windowed expert sums, fixed-point decode sums, docs/advanced.md:127, 155),
  `FLASH_HCD_KS=2` (restart-stable greedy, docs/advanced.md:128), `FLASH_DETERMINISTIC` (docs/advanced.md:105).
- **QFN has it?** No — and QFN's register records the cost of not having it: "batched decode is not
  bit-identical to solo" recurs as a caveat (docs/DIVERGENCE.md:508 QFN item 5, :299-300 MM3 item 5, :152 DS4
  item 2), and the GLM "same answers on every start" was declined partly for its cost
  (docs/DIVERGENCE.md:125-127). QFN's parity culture (`*_parity.cpp` everywhere, the KL harness
  `tools/qfn/kl.py`) currently cannot separate "the engine changed" from "the batch shape changed".
- **Expected gain on our hardware.** Negative throughput when on (QEngine measured −8.6 % at 8 agents); the gain
  is in the QA loop: reproducible A/B arms for every future idea in this report, and a cleaner story for the
  near-tie answer changes several ideas above would carry. Ship it off-by-default, for parity runs and bug
  reproduction only.
- **Hours.** 40-80 (fixed-order reductions across the attention exchange, router and expert sums; the cost
  numbers above are QEngine's, ours must be measured on T4).
- **Exactness risk.** It *is* the exactness work; the risk is the standing −x % throughput if anyone leaves it
  on by mistake (guard: refuse it together with `--batch`, or log loudly).
- **GPU tests (manager).** T4: run-to-run and solo-vs-batched identity under the mode; the cost A/B at n2/n4.

## Already have / measured-negative / not applicable (checked, not proposed)

- **Staging skip for cached expert groups** (`FLASH_PF_STAGE_SKIP`, `scratch/qengine/src/flash/flash.cu:3961-3967`,
  620→530 ms per 4096-row pass): QFN reads resident experts **in place** from their cache slots during prompt
  MMQ (`SAGUARO_MMQ_DIRECT`, `engines/qfn/src/prefill/prefill.cpp:1290, 1382-1406`) and resident experts occupy
  no staging slot (`:5399-5410`). Covered.
- **4-bit KV with Hadamard rotation** (`FLASH_KV_BITS=4`, rotated rows, one fp16 scale per 32,
  docs/hardware.md:302-315): QFN has Q4_0 KV with Walsh-Hadamard rotation and a deterministic group maximum
  (`engines/qfn/src/kernels/cuda/kv_q4.cu:1-2`, PR #21 lineage). Covered; QEngine's measured KL 4.95e-2 vs FP8
  is a useful calibration point for our own q4 arms.
- **Confidence-adaptive MTP draft count** (`FLASH_MTP_CONF` kmin 3/tau 0.60/kmax 5, docs/advanced.md:145):
  QFN's draft policy is strictly richer — measured per-width round costs with EMA, context buckets, lookup and
  chain decisions, calibrated draft rates (`engines/qfn/src/spec/draft_policy.cpp:41-53, 123-152, 199-224,
  233-256`). Covered, ahead.
- **Shared prefill batches for simultaneous prompts** (`FLASH_PF_MULTI`/`FLASH_MAX_PREFILLS`, 4×1K burst
  4,816→7,311 tok/s, docs/advanced.md:1216-1227): QFN has `SAGUARO_BATCH_READS` (chunks of several prompts'
  pieces, `engines/qfn/src/prefill/prefill.cpp:2981-2997`) with `SAGUARO_BATCH_READS_DECODE_SHARE`
  (`engines/qfn/src/program/generate.cpp:18755`). Covered.
- **Prompt-end / message-start restore points** (`FLASH_CKPT_PE`/`CKPT_TAIL`, 125K conversation 15.5→0.5 s per
  turn, docs/api.md:296-307): QFN has tail checkpoints (`as_tail`, `engines/qfn/src/program/generate.cpp:12201-12211`)
  and `SAGUARO_CKPT_SPREAD` keeping the newest two message starts (`:12220-12247`, off by default, Ken 12-02).
  Covered; the spread default is a policy question, not a gap.
- **KV in host RAM** (`FLASH_KV=ram`, bit-identical, 4×64K follow-ups 455→580 tok/s,
  docs/advanced.md:1232-1244): QFN has elastic host KV (`SAGUARO_KV_HOST_ELASTIC`, the growth rule MM3/HY4
  copied — docs/DIVERGENCE.md:280-287, 390-407) and KV streaming (`engines/qfn/src/kernels/cuda/kv_stream.cu`).
  QEngine's VRAM block cache of recently-selected blocks (`FLASH_KV_CACHE_BLOCKS`, docs/advanced.md:76) is a
  possible refinement, but QFN's QSA indexer already keeps its keys resident; not worth a survey cycle.
- **Agent-concurrency scheduling** (queue-aware prefill split, parking beyond the seats, `--burst-wait`,
  `--long-share` cut-ins, `scratch/qengine/server/app.py:984-1038`, docs/api.md:166-199): built for 16-64
  agents in flight. QFN serves 1-2 chats per box (docs/DIVERGENCE.md:503-508) and already has the fair-read
  pause and batch wrap-spill (docs/DIVERGENCE.md:522-526, 626-631). Not applicable at our workload shape.
- **TP collectives, link probe, co-run tax, decode-collective calibration** (`scratch/qengine/src/kernels/comm_probe.cuh:1-8`,
  `comm.cu`, `QE_DECODE_COMM`, docs/advanced.md:882-970): all exist to choose between GPU↔GPU transports for
  tensor parallel. QFN's multi-card mode is a layer split with chunk hand-offs (no per-layer collectives), and
  QFN already probes the host→device link with the better discipline (four 256 MiB bursts, take the fastest,
  #485 — `engines/qfn/src/program/generate.cpp:2498-2512`) to size the CPU/DMA share. Not applicable; would
  become applicable only if QFN ever gains TP (rejected once for GLM on VRAM grounds, docs/DIVERGENCE.md:128-130).
- **Uneven-card calibration and speed-based layer split** (`scratch/qengine/src/flash/card_probe.cu:1-5`,
  `FLASH_PP_CARD_SPLIT`): our four T4s are equal; relevant only if users mix cards (a future concern, noted).
- **Per-step server lookahead** (`FLASH_BLOOKAHEAD`, `scratch/qengine/src/flash/flash_capi.cpp:6174-6176`):
  QEngine's engine returns per step and the server re-calls, so queueing the next step hides Python latency.
  QFN's engine boundary is a generate-iterator that runs its own loop (`engines/qfn/serve/server.py:23, 455`) —
  the GPU never waits for the server between steps. Covered by architecture.
- **Parallel sampling of verify rows** (`QE_SAMPLE_PAR`, ~13 % at 8 concurrent with penalties,
  `scratch/qengine/src/kernels/sample.cu:606-640`): QFN's split sampler grids over (blocks per row, rows) in
  one launch (`engines/qfn/src/kernels/cuda/sampler.cu:691`, `:1229`). Covered.
- **L2 prefetch of next dense / hyper-connection weights** (`FLASH_TAILPF`, `FLASH_HCL2B`,
  `scratch/qengine/src/flash/flash.cu:5082-5129, 5340-5341`): QFN's fused hyper-connection kernel already
  explored prefetch variants and recorded no gain on its shapes ("the epilogue inputs measured no gain",
  `engines/qfn/src/kernels/cuda/fused_gr.cu:2675`; TQ-5 prefetch costs half the registers, `:1087`).
  Measured-negative territory on our kernels; skip unless a new shape appears.
- **Slot-state memory lending** (`FLASH_SS_LEND`, ~69 MB/slot, 9.49→9.31 ms solo, docs/advanced.md:135):
  QFN's elastic slots draw from and give back to the expert cache as a pool
  (`engines/qfn/src/program/generate.cpp:260-262, 14699-14703`). Covered in substance.
- **Expert-cache admission after launch** (`FLASH_EC_LATE`, `scratch/qengine/src/flash/flash_batch.cuh:775-778`):
  QFN overlaps its host-side warming already (RouterLookahead submits "warm layer + 1" during the current token,
  `engines/qfn/src/core/expert_source.cpp:5207-5212`; `SAGUARO_COLD_OVERLAP`/`SAGUARO_IO_PREFETCH` read-ahead,
  `engines/qfn/src/program/generate.cpp:6831-6840`). Covered in substance; the residual host scan is small.
- **PLE/n-gram page-cache mode** (`FLASH_NGRAM_PIN=0` disk mode, warm 793 vs pinned 805 tok/s at 8 agents,
  docs/advanced.md:251-269): QFN's PLE reader is file-backed with an io_thread and a row cache
  (`engines/qfn/src/ngram/ple_reader.cpp:33-50, 95-98`) and drops weight-file pages after reading
  (`engines/qfn/src/core/expert_source.cpp:881` etc.). Covered.
- **THP / pinned-buffer page size** (`QE_ARCHIVE_THP`, +1.5 ms/step with 4 KB pages, docs/advanced.md:113-115):
  QFN's pinned.cu is ahead — it reads buddyinfo, handles THP always/madvise/defrag interactions and the #771
  25 s→432 s regression (`engines/qfn/src/core/pinned.cu:61, 247-316`). Covered.
- **GDN chunked recurrence on tensor cores** (`scratch/qengine/src/kernels/dn_chunk.cu:1-17`, WY form, fp16 MMA
  / fp32 accum, prep/scan split): QFN has its own port (`engines/qfn/src/prefill/gdn_chunk.cu`,
  `gdn_chunk_sm75.cuh`) — correct and 1.74-2.0× in isolation but **parked on the T4s by the 70 W cap**
  (docs/DIVERGENCE.md:538-542), and an sm_61 twin is already in flight (branch `saguaro/q1-g14-gdn-chunk-sm61`).
  QEngine's implementation is a useful cross-reference for that branch, not a port target: the power cap that
  parked ours applies to theirs on T4 equally.
- **DFlash2 block drafter** (`scratch/qengine/src/dflash.cpp`, 27B: +10 % code / −7 % prose vs MTP when it fits,
  docs/hardware.md:79-81): QFN has DFlash2 ported with parity and bench harnesses
  (`engines/qfn/src/core/dflash2.cpp`, `dflash2_parity.cpp`, `dflash2_*_bench.cpp`). Whether it is wired into
  the live T4 configs is a setup question, not a QEngine idea.
- **Qwen4 D3 prefill, LSA sparse attention, INT8 verify head, gpt-oss/Inkling/DSV4 engines**: different models or
  engines than QFN serves; the DSV4 CPU lane is AVX2-only (our hosts are AVX1) and Saguaro's own AVX1 rows beat
  it where they overlap (docs/DIVERGENCE.md:45-49, 183-190). Nothing to lift for QFN.
- **Quantization recipe (weights-side, not code).** QEngine's Flash-Next checkpoint stores the DeltaNet
  projections INT8 g128 and the shared expert / n-gram projections GPTQ-calibrated INT4, which "brings the model
  about twice as close to BF16" (KL 0.114 vs 0.267 for the older RTN pack) at 4-9 % decode cost
  (docs/models/qwen3.8-flash-next.md:29-37; docs/benchmarks.md:42-46). If Saguaro's packs (CYBER-FROST, UD-Q4_K_XL)
  store DeltaNet projections at RTN INT4, this is a measured quality lever with a known speed price — a
  conversion-tooling decision for Ken, outside this survey's code scope, but the numbers are worth having.

## GPU tests left to the manager

Nothing in this run touched a GPU (no builds, no binaries, no nvidia-smi). When ideas 1-12 are implemented, the
card-side verification each needs:

1. Idea 1 (reclaim policy): T4 n2/n4 decode A/B with an idling chat, expert-cache hit counters; live-profile soak.
2. Idea 2 (RAM planner): host-side; RAM-capped run on the T4 box, one 9070 XT archive-full soak.
3. Idea 3 (MTP prefill elision): T4 TTFT A/B (4K warm append, 32K cold read); `tools/qfn/kl.py` 8-pack set.
4. Idea 4 (GEMM autotune): P40 autotune + `tools/card_tests/p40_sweep.sh` A/B + `gemm_f32_parity` re-run;
   9070 XT hipBLASLt-table A/B per ref/reports/REPORT-qfn-amd.md:169-180 through the new cache.
5. Idea 5 (VRAM adapt): T4 + 9070 XT external-allocation test (QEngine's shape, docs/api.md:262-264).
6. Idea 6 (conv fusion): T4/P40 step-time A/B solo + n4; `gdn_parity`; 9070 XT `tools/hip_syntax_check.py` then A/B.
7. Idea 7 (output guard): fault-injection test; one T4 soak for false positives.
8. Idea 8 (watchdog): T4 injected stall; llama-swap restart contract.
9. Idea 9 (async log): soak with a slow stderr reader.
10. Idea 10 (router/DNAB splits): T4 + 9070 XT n2/n4 A/B at `--batch 8`; KL harness (near-tie risk).
11. Idea 11 (PLE row overlap): T4 TTFT A/B on 8K/32K/77K reads, only after the profile confirms the gap.
12. Idea 12 (deterministic mode): T4 solo-vs-batched identity + the cost A/B at n2/n4.

Plus, for any lifted QEngine code: the MIT notice must travel with it, and `tools/check_hip_compat.py` /
`tools/hip_syntax_check.py` gate anything that reaches the HIP build (docs/DIVERGENCE.md:651-660).

## Open questions

1. **PERF-LEDGER.md itself** could not be read (sandbox + not in tree). If the manager can drop a copy into the
   worktree (e.g. `ref/PERF-LEDGER.md`), ideas 1, 3, 10 and 12 should be re-checked against its exact line
   ranges before any A/B is scheduled — DIVERGENCE's summaries are second-hand.
2. **Idea 3's premise** (does QFN's prefill run the full MTP draft layer per chunk/row?) is unverified; the
   first hour of that work is a code read + profile, and the idea dies if `draft_kv` already elides.
3. **Idea 11's premise** (a between-chunk host gap on the AVX1 Xeon) is unverified for the same reason.
4. **Policy call for Ken**: idea 4's across-machine answer divergence (the reason the hipBLASLt table is not
   shipped today) and idea 12's standing throughput cost if left on — both need a product decision, not just a
   measurement.
5. **QEngine's reclaim interacts with its archive/eviction LRU** (flash_capi.cpp:1375-1405); QFN's park path
   (`park_fast`, session save/reclaim) has different failure semantics (a dropped archive copy = recompute).
   Whether idea 1 should port the policy only, or the policy plus QEngine's eviction-order rules, is a design
   choice for implementation time.
6. The clone sits at v1.7.1 (2026-12-05 era). QEngine ships roughly monthly (README.md:99, 383-384); re-diff
   `src/flash` and `src/kernels` before implementing if the intake slips a quarter.