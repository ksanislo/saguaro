# REPORT-ports-hip-paths-144: the ported engines on an AMD card, read before the card test

Base: `saguaro/q1-int-144`. Plan: `./PLAN-ports-hip-paths-144.md`. `ref/RULES.md` binds.
CPU only here: no card, no model start, no engine run. The card tests below are for the manager on the
RX 9070 XT (gfx1201, 16 GB, HIP); nothing in this report was run on a card.

Scope read: `models/{ling,ik2}` + the `src/{ling,ik2}` code they call, the host paths as a HIP build compiles
them, and the server side (`serve/families/{ling,ik2}.py`, `saguaro.py`) for an AMD config. One fix was clear
enough to make with CPU tests (step 2, below); the rest are findings for the card test.

---

## What changed (step 2 — the one fix made here)

**Ling's `--ram-cap-gib` now reaches the host's plan** (commit `27810a3a7d`).

The setup's AMD RAM answer (`saguaro.py`'s `ling_ram_question`, written into the config by
`write_config_ling`) emits `--ram-cap-gib` — the old engine's cap on its RAM expert tier
(`src/ling/ling_model.cu:2246`; `models/ling/ling_host.cu:170` hands the plan's grant to the engine as its
`ram_cap_gib`, the experts past it read from the drive). The model host's Ling family listed `--ram-cap-gib`
in `REFUSED` ("no key there"), so `serve/families/ling.py`'s `to_host` **raised** on it: a setup-written AMD
Ling config that answered the RAM question **could not load on the host** — the user's cap broke the start.
That is the plan's step-2 rule ("a refused one = the user's config does not start on the host: fix that"),
and on the target card it is the closest thing to a high-severity breakage found.

The fix gives the cap a key on the host:

- `app/model_host/host_plan.hpp` — `cap_expert_ram(d, gib)`: the experts' RAM store asks for at most `gib`,
  the plan grants what the room leaves (never more than the cap), the rest is read from the drive. `0`/absent
  = no cap (the behaviour before the key). A cap above the ask changes nothing. One figure the planner does
  not recompute: `expert_ssd` shows `want - granted`, so a cap under the experts' off-card bytes shows `0`
  there while the engine still reads the rest from the drive — the **grant**, not the figure, caps the tier
  (noted in the comment).
- `app/model_host/host_main.cpp` — `--expert-ram-gib N` (parse + `settings_seed` key `expert_ram_gib` + a
  load line under "experts not on a card", only when a cap is set and a store exists).
- `serve/model_host.py` — `expert_ram_gib` -> `--expert-ram-gib`; the flag in `NEW_FLAGS` (an older host drops
  it with a line, never dies on it).
- `serve/families/ling.py` — `--ram-cap-gib` translated to `expert_ram_gib` (a bad/missing/negative value is
  named), removed from `REFUSED`.
- `app/model_host/tests/expert_ram_test.cpp` — the cap section: a cap under and over the ask, `0` = no cap,
  the room binding below the cap, a cap under the off-card experts.

**Tests / builds run (all CPU, all green):**

| check | result |
|---|---|
| `expert_ram_test` (CPU, the cap logic) | 187 checks, 0 failed |
| `serve.test_ling_host` | 41 tests, OK (1 skip) |
| `serve.test_ik2_host` | 12 tests, OK |
| `serve.test_model_host` | 68 tests, OK (59 skips — toy-host) |
| `saguaro-model` CUDA build (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`) | compiles + links; `--expert-ram-gib` in its `--help` usage |

**HIP check: none needed, and why.** The changed files are `host_main.cpp`, `host_plan.hpp`,
`expert_ram_test.cpp` (plain C++) and three Python files. None is a `.cu` translation unit: `saguaro_host` is
a STATIC library whose sources (`CMakeLists.txt:3915-3920`) carry no CUDA/HIP language property, so the C++
compiler builds `host_main.cpp` in every configuration (CPU, CUDA, HIP); `host_plan.hpp` is included only by
`.cpp` files (`host_main.cpp` and the tests — grep-confirmed, never a `.cu`), so hipcc never processes it;
`expert_ram_test.cpp` is a CPU test. The change adds no HIP/CUDA API and no device code. Per the plan
("Files with no HIP part need no HIP check: say so"), no HIP `-fsyntax-only` run is owed for this commit. The
CUDA build of the touched target (`saguaro-model`) was run (never deferred); `ling_engine` — the large GPU
target this change does **not** touch — was left out of that build ("only the targets the change touches").

---

## Findings by severity

No high-severity breakage remains open (the one that was — the refused `--ram-cap-gib` — is fixed above).

### MEDIUM — Ling's prefill chunk and drafter are priced off the card's TOTAL VRAM, not its measured free room

`app/model_host/host_plan.hpp:58-60` (`topology_of`) reads both free and total from `mem_info` but sets
`f.vram_bytes = tot` (the **total**). Ling's `make_shape` (`models/ling/ling_spec.hpp:583-590`) reads that
figure into `vram`, computes `left = vram - dense`, and sizes `s.chunk = prefill_chunk(room, s.ctx)` (`:590`)
and `s.drafter = drafter_on(f, cfg, head_left)` (`:592`) from it. The family's `cfg.topology` is exactly this
`topology_of` output (`app/model_host/host_main.cpp:877`).

Inkling hit the same source and **documented and cushioned it** (`models/ik2/ik2_spec.hpp:273-277`): "the
topology's figure (host_plan.hpp's topology_of: the card's total, not its free room at this instant); the
engine's reserve and spare - 2 GiB between them ... cover that difference." Inkling's `auto_chunk` is also
gated to pre-Volta cards only (`:286`), so on the 9070 XT it does not fire at all.

Ling has **no documented cushion**, and the host's `need_at` step-down re-tries only an explicit `--chunk`,
never the family's own choice (`ik2_spec.hpp:276-277`) — so Ling's auto chunk gets no retry. The plan's
capacity itself is measured (`card_facts`, `host_plan.hpp:245`, see the step-3 note), so an over-sized chunk
is booked against the card's **free** room and the plan refuses the load **by name** (not a silent OOM) — but
on a card that also drives a desktop (the plan's step-3 scenario; the desktop eats 1-2 GiB of the 16), Ling's
chunk sized for the total can be past what is free, and the model then fails to start on the target card.

*Card test 2 below.* A fix, if the card confirms it: price `make_shape`'s `room` off the measured free room
(`card_facts`'s `fr`, or `tot - kPlanCardKeep` as `--plan` does) the way the plan's capacity already is, or
give Ling the reserve/spare cushion Inkling documents.

### LOW (potential, trigger unverified) — ik2 treats a modern AMD card as pre-Volta if HIP reports no compute capability

`runtime/mem/src/part_memory_device.cpp:209-219` (`compute_capability`) returns `false` when the driver
reports `a <= 0`; `topology_of` (`host_plan.hpp:62`) **ignores the return value**, so `cc_major` stays `0`.
hip_compat maps `cudaDevAttrComputeCapabilityMajor` -> `hipDeviceAttributeComputeCapabilityMajor` and
`cudaDeviceGetAttribute` -> `hipDeviceGetAttribute` (`include/saguaro/hip_compat/cuda_runtime.h:49,64`). An
AMD GPU has no CUDA compute capability, so whether ROCm reports `0`/error or a derived value for gfx1201 is
**not verifiable without the card** — and it decides this finding.

If `cc_major == 0` on the 9070 XT: ik2's `pre_volta` becomes `true` (`models/ik2/ik2_spec.hpp:394-395`,
`cc_major < 7`), and `work_bytes` adds the pre-Volta F32-upcast term (`:243`,
`b += 4 * (min(dense16, 20000000) + T*C)`) — over-booking the work buffers on RDNA4. The effect is bounded
(~100-200 MB at a 2048 chunk) and **safe** (over-, not under-booking); `auto_chunk` returns `0` when
`cc_major == 0` (`:286`, the safe direction — base chunk 2048). Ling has **no** `cc_major`/`pre_volta`
dependency (grep-confirmed — its only architecture check is the GGUF architecture name,
`models/ling/ling_spec.hpp:144-145`). So this is a waste-of-VRAM / mis-identification concern, not a crash,
but on a tight 16 GB card with a desktop it is worth knowing.

*Card test 1 below* (it is the first test because it is the cheapest high-information check and it gates how
the rest of the ik2 numbers read).

### LOW — ik2's engine refuses 2+ AMD GPUs; the host's ik2 family has no matching up-front refusal

The engine refuses `n_gpu >= 2` under HIP (`src/ik2/ik2_main.cu:11811-11815`, "two AMD GPUs are not supported
yet" — the split runs GPU 0 on the offload path, "not checked on AMD yet"). The host's ik2 family runs a pair
as tensor parallel (`serve/families/ik2.py:225-227`) and accepts `backend` `cuda` **or** `hip` (`:109`) with
no check refusing a pair under HIP. So a **hand-written** 2-AMD-card ik2 config (`backend: hip`, `--gpus 0,1`
/ `--tp 2`) is not refused at translation: the host plans it (it sees two cards) and it then fails at the
engine's load with the engine's message, if the host's tp2 path reaches that check at all. The setup's
two-card ik2 path is documented for NVIDIA (`families/ik2.py`'s `plan_two`: "Two NVIDIA cards";
`saguaro.py:2085` sorts the pair by VRAM with no AMD gate visible in that snippet), so a setup-written config
is less likely to hit it — but that was not fully traced here.

Severity LOW: robustness/UX, hand-written configs. The host could refuse 2+ AMD cards for ik2 up front,
mirroring the engine's message, instead of planning and failing at load. *Card test 3 below.*

### (fixed) — the refused `--ram-cap-gib`; would have been high

See "What changed" above. A setup-written AMD Ling config that answered the RAM-budget question carried
`--ram-cap-gib`, which the host refused — the config did not start. Fixed and tested in `27810a3a7d`. The
`expert_ssd` display edge case the fix introduces is noted there and in the `cap_expert_ram` comment.

---

## Audit notes (read, not defects)

- **Step 3 — the plan measures free room, not total: confirmed for Ling and Inkling.** The plan's capacity is
  `card_facts` (`app/model_host/host_plan.hpp:238-253`): `df.vram_bytes = fr` (measured **free**) in serve
  mode; `--plan` mode uses `max(fr, tot - kPlanCardKeep)` (`kPlanCardKeep` = 512 MiB for the driver's and the
  process's own share, `:237,246-247`) — a dedicated-card preview. The fallback `facts_of`
  (`app/model_host/host_main.cpp:508`) uses the **total**, but only for a family that reports no placement —
  Ling and Inkling both have placement, so neither takes that path. (The chunk/drafter pricing is separate and
  is the MEDIUM finding above.) `kCardMarginBytes` = 256 MiB (`host_plan.hpp:40`) is the per-card overhead term.
- **Give-way without cuMem / HIP virtual memory: inert without VMM, by design.** Ling's `host_give_way` ->
  `pool_give_gpu` needs VMM (`vmm::unback`/`release`); with no VMM there is nothing to give.
  `SAGUARO_LING_HIP_VMM` / `SAGUARO_IK2_HIP_VMM` are decided at configure time (`CMakeLists.txt:2491` /
  `:2241`); Windows HIP has no `hipMemCreate`/`hipMemMap`. So on a HIP build without VMM the give-way /
  elastic-K/V paths stay off and the engine runs without handing VRAM back. Worth confirming the build's VMM
  state on the 9070 XT (card test 4).
- **Pinned / registered host memory and peer copies: HIP-supported.** hip_compat maps `cudaHostRegister` ->
  `hipHostRegister`, `cudaMemcpyPeerAsync`, `cudaMemGetInfo`, `cudaDeviceCanAccessPeer`
  (`include/saguaro/hip_compat/cuda_runtime.h`). Peer access is probed at runtime
  (`can_access_peer`, `part_memory_device.cpp:205-208`) with a host-staging fallback (`h_xfer`) in both
  engines, so the no-P2P case is covered.
- **Read chunk / drafter translation:** ik2's `--chunk` and `mtp_pack`, Ling's `prefill_chunk` and MTP block —
  all translated by the family modules. Ling's lookup drafter (`--lookahead` / `--lookup`) is refused by name
  (the host family carries the MTP block only).

---

## Ordered card-test list (for the manager on the RX 9070 XT, gfx1201, 16 GB, HIP)

None of these were run here (CPU only). Commands use `saguaro-model`'s verified flags
(`--pack --family --devices --plan --describe --pick check --json --serve --expert-ram-gib`); substitute the
real pack paths and, where the serve path is meant, the `serve/` config the manager uses. Run in this order —
the first gates how the rest read.

1. **Compute capability under HIP (gates the ik2 MEDIUM/LOW finding).** On the 9070 XT, find out what
   `cc_major`/`cc_minor` the card reports under HIP, and whether ik2's `pre_volta` fires.
   `saguaro-model --pack <ik2.gguf> --family ik2 --devices 0 --describe --json` (and/or `--pick check`); if
   neither prints the capability, use a device probe or a debug build. **A card run must show:** the reported
   `cc_major`. If it is `0`/unknown, finding 2 fires — ik2 over-books its work buffers on RDNA4 (compare the
   ik2 work-buffer figure against an equivalently-sized CUDA card; the difference is the pre-Volta F32-upcast
   term). If it is `>= 7`, the finding does not fire and ik2's numbers read as on CUDA.

2. **Ling load with the desktop running (the MEDIUM finding).** With a desktop on the 9070 XT, load Ling and
   watch the chosen chunk/drafter and whether the load starts.
   `saguaro-model --pack <ling.gguf> --family ling --devices 0 --plan` first (preview), then the serve path.
   **A card run must show:** the `[host]` plan lines (the prefill chunk, "experts not on a card", the expert
   RAM cap if set) and whether the plan says SHORT / refuses by name. Compare the chunk's working set against
   the card's **measured** free room (`--pick check` / `hipMemGetInfo`): if the chunk was sized past the free
   room, finding 1 is confirmed (Ling does not start on a desktop card; a smaller chunk would).

3. **ik2 pair on two AMD cards (the LOW tp2 finding).** Hand-write a 2-AMD-card ik2 config
   (`backend: hip`, `--gpus 0,1` / `--tp 2`) and load it.
   **A card run must show:** where it is refused — at translation, at the plan, or at the engine's load
   ("two AMD GPUs are not supported yet", `ik2_main.cu:11811`). If it plans and then fails at load, the host
   should refuse a pair up front (the suggested fix).

4. **Give-way / elastic-K/V state (audit note).** Confirm the HIP build's VMM state and whether
   `SAGUARO_LING_HIP_VMM` / `SAGUARO_IK2_HIP_VMM` are off, and whether elastic K/V engages on the 9070 XT.
   **A card run must show:** the build's configure VMM decision and, with the give-way env set, whether the
   engine hands VRAM back or runs without giving (the no-VMM case is inert by design).

5. **`--expert-ram-gib` end to end (the step-2 fix, on the card).** Load Ling with a config carrying
   `expert_ram_gib` (from `--ram-cap-gib`) and confirm the cap reaches the engine's RAM tier.
   `saguaro-model --pack <ling.gguf> --family ling --devices 0 --expert-ram-gib 4 --serve`.
   **A card run must show:** the `[host]   expert RAM cap 4.0 GiB (--expert-ram-gib)` load line, and the
   engine's RAM expert tier capped at ~4 GiB with the experts past it read from the drive (the old engine's
   `ram_cap_gib` behaviour). This is the on-card confirmation of the fix made here.

---

## Open questions

- **Does ROCm report a compute capability for gfx1201?** It decides finding 2 (card test 1). Not answerable
  without the card; the mechanism (topology_of ignores the return value; `pre_volta = cc_major < 7`) is
  confirmed in code.
- **Does the host's ik2 tp2 path reach the engine's `n_gpu >= 2` HIP refusal?** Finding 3's exact failure
  point (translation / plan / load) is a card test (test 3); the engine's refusal and the family's missing
  guard are confirmed in code.
- **Should Ling's `room` be priced off measured free?** If card test 2 confirms the chunk is sized past the
  free room on a desktop card, the fix is to price `make_shape`'s `room` off `card_facts`'s `fr` (or
  `tot - kPlanCardKeep`) or give Ling Inkling's reserve/spare cushion — a decision for after the card run.
- **`expert_ssd` under a cap:** the cap does not recompute `expert_ssd` (it shows `want - granted`, so `0`
  under a small cap while the engine still reads the rest from the drive). Documented in `cap_expert_ram`;
  whether the planner should recompute it is a follow-up, not needed for the cap to work.