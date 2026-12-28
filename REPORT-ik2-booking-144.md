# REPORT-ik2-booking-144: Inkling's work-buffer booking, and the pre-Volta auto chunk

The family's `work_bytes` booked ~127 MiB a card of memory no card allocates on the hosted path; those terms are
gone and the booking now equals the engine's allocation term for term.  The engine's pre-Volta auto-chunk rule is
ported to the family.  No card ran (the manager's).  Base `saguaro/q1-int-144`; commits `e9aeaa2dd9` (the booking),
`7a4f45feb5` (the auto chunk), and this one (the tests and this report).

Geometry throughout: Inkling-2-Mini as documented (docs/INKLING2.md §8: C 2304, H 24, KV 8, D 128, E 128, K 8,
F 1152, n_layer 24, block 6, core0 6, core1 18, n_pass 3, rank 64, window 1024, d_rel 16, vocab 200058); the
repo carries no GGUF, so the weights' bytes are the docs'.  The measured path is two T4 (`--tp 2`), hosted, f16
K/V, the grouped batch prefill off (sm_75).  Per member unless said.

## The table - term | booked before | allocated | booked now

| term | booked before | allocated | booked now |
|---|---|---|---|
| `dense16` - a layer's dense products' FP16 decode, `2·(2HD+2KD+R)·C`, inside `h` | 18.8 MiB | **0** - the host keeps the dense weights as the GGUF's blocks on every path (`ik2_main.cu:13140`, `:13213`); a `--tp` member's rows die without them (`:1124`) | **0** - removed |
| `W.tp_h` / `W.xq16_sup` - the pair's `h += T·C + S·F`, `2·(T·C + S·F)` | 108.0 MiB | **0** - the older `SAGUARO_IK2_TP` / `_EP` modes; the host refuses them (`serve/families/ik2.py`'s REFUSED_ENV), `dual()` is false (`ik2_main.cu:502`, `g_tp :12739`) | **0** - removed |
| `tp_init`'s send slots - the two `[C]` a member sends, `8·C` | 0 | 18 KB (`ik2_main.cu:9959-9985`) | **+18 KB** - added; the term no longer falls below what is allocated |
| `tp_init`'s receive slots - `2·(tp-1)·T·C·4` | 144.0 MiB | 144.0 MiB (`ik2_main.cu:9959-9985`) | 144.0 MiB - unchanged (real) |
| `W.ex16` / `W.w16` - the grouped batch prefill's tiles, `T·C + 2·F·C` fp16 | 41.1 MiB | 41.1 MiB on T4 / HIP (`g_grp` false, `:12876` / `:12502`); **0** on sm_80+ (`grp_all`) | 41.1 MiB - kept; the sm_80+ upper bound, the path named in the comment |

Net at the measured path (tp2, chunk 8192, ctx 80K): `work_bytes` **3689.7 → 3562.9 MiB (−126.8)**, now equal to
the T4 engine's allocation for the grp-off hosted path.  `check_work_buffers` (ik2_host_test.cpp) pins that
equality term for term - tp1 and tp2, ctx 4096 and 81920 - against a transcription of the engine's loop.  The
over-book was +72.8 MiB at chunk 4096 and +45.8 MiB at 2048 (`dense16` is chunk-independent at 18.8; the `tp`
term halves with the chunk).  `card_demand`'s own terms (host_plan.hpp:108-191: `fixed_bytes·R`,
`alloc_slack(full)·R`, the transient `(full+1)/2`, the logits, the 256 MiB margin) were checked against the
Store's parts and match; `host_keep` is the engine's `Config::keep`, not a plan term.

## The ~600 MiB the plan measured

The plan's header measured "~600 MiB too much in the load's terms" (12745 booked of 12124 allocated at the load,
2×T4, chunk 8192, 80K).  `work_bytes`' dead terms are ~127 MiB of that (fixed above).  The remaining ~490 MiB is
a constant, chunk-independent gap that is **not** a `work_bytes` term: the CUDA context (~300 MiB, booked as the
256 MiB margin + the 256 MiB scratch), cuBLAS's lazily-allocated workspace and the per-token graph, and the
Store's growth transient (booked at `(full+1)/2`; the doubling's step is not all held at the load's steady
state).  These are safety margins and lazy allocations, not dead terms - removing them would under-book.  Pinning
the ~490 MiB needs a card-side measurement (`cudaMemGetInfo` around the load, the cuBLAS workspace's size); left
to the manager (open question below).

## The auto chunk (step 3)

The engine's pre-Volta rule (`ik2_main.cu:13215-13238`, "the auto chunk"; P40 an 8K read 374 → 451 → 503 tok/s at
2048 / 4096 / 8192) is ported to the family as `auto_chunk` (ik2_spec.hpp), wired into `describe_config` and
`Ik2Model`'s constructor through `set_chunk`.  `read_chunk` 0 ("the family's own", model.hpp:727) now takes 8192,
else 4096, on a known pre-Volta single card with no `--chunk`, where the K/V at the chunk, the work buffers'
growth past the base, the other conversations' rings and the engine's 1.5 GiB reserve leave half a GiB beside
every expert; else 2048.  A pair, an unknown card, a card not pre-Volta, or no VRAM figure keeps 2048 (the
engine's gate: one GPU, no tensor parallel, Pascal).

`host_main.cpp`'s `need_at` step-down (:953-974) is left unchanged: it tries sizes for an explicit `--chunk`
(`read_chunk > 2048`) and does not re-try the family's own choice, so `auto_chunk` stays conservative - the
engine's reserve and spare (2 GiB between them) cover the card's driver share and the plan's few hundred MiB of
slack, scratch and logits past the weights.  The card's VRAM here is the topology's total
(host_plan.hpp `topology_of:60`), not its free room at the instant; the host's plan (`card_demand` over the
card's free room, `card_facts:230`) stays the authority, and a card that does not hold the larger chunk refuses
the load by name (host_main.cpp:1033-1036).

## GPU compile (no card ran)

The branch changed no `.cu`.  The changed files (ik2_spec.hpp, ik2_model.cpp) are host C++, compiled by the C++
compiler in both GPU builds:

- **HIP**: the four `ik2_model` sources -fsyntax-only **clean** against the gfx1201 HIP configure
  (tools/hip_syntax_check.py's `prepare` + `run_configure`; the 668-file sweep not run, per ref/RULES.md).
- **CUDA**: the same four sources -fsyntax-only **clean** against an sm_75 configure (nvcc 13.1,
  `MAYA_GGML_DIR` the pin, `MAYA_NATIVE_EXPERTS`, `SAGUARO_HOST_IK2`).
- ik2_host_test.cpp is a CPU test (`MAYA_BUILD_TESTS=OFF` in both configures) - no GPU part.

## CPU tests (all 0 failed)

`ik2_host_test` 443 (the work buffers pinned to the engine's allocation, tp1 and tp2; the FP8 and window terms;
`kv_cache_bytes` against the declared parts; `auto_chunk`'s gate and order), `ik2_store_test` 86,
`ik2_tower_test` 18, `ik2_lookup_test` 233, `ik2_hosted_call_test` 18.

## The card tests, for the manager - what a card run must show

1. **The booking, on two T4 (`--tp 2`, chunk 8192, 80K context).**  The load's
   `[host] card 0: allocated X of Y booked` line: **Y (booked) drops ~127 MiB** from before (the `work_bytes`
   term), X (allocated) unchanged.  The plan's stated motivations: the pair should no longer step the read chunk
   8192 → 4096 at 131072 (63 s → 58 s for 78K), and `--parallel 2` at 131072 should no longer be refused.
   *Caveat:* the ~490 MiB constant gap remains, so if the step-down / refusal was driven by the total demand and
   not `work_bytes` alone, it may still fire - the run will show which, and the gap is the open question below.
2. **The auto chunk, on one P40 (sm_61), no `--chunk`.**  The load names the prompt chunk it took: 8192 where
   every expert stays in VRAM with the reserve and the half-GiB spare (the engine's own line,
   `ik2_main.cu:13232`, "prompt chunk: 8192 (Pascal's default; every expert stays in VRAM)"), else 4096, else
   2048.  A P40 that holds 8192 reads ~503 tok/s on an 8K prompt (the engine's measure).
3. `ik2_card_test` (models/ik2/tests/ik2_card_test.cpp; REPORT-ik2-host-143.md's ordered list): build sm_75, one
   T4 first - the family's plans, refusals and the engine's load over a real pack.

## Open questions

- The ~490 MiB constant gap (above): card-side measurement needed to say whether it is the CUDA context, the
  cuBLAS workspace, or the growth transient, and whether any of it is bookable.
- Inkling-2-Mini's exact `dense_bytes` / `expert_bytes` are unavailable (no GGUF in the repo); the table's weight
  terms rest on the documented geometry.  A real pack's figures would move the auto chunk's boundary on a P40.
- `auto_chunk` weighs the card's total VRAM (the topology's figure), not its free room at the instant; the
  engine's 2 GiB reserve and spare are the margin for that difference.  A card shared with another process at
  load time could take a chunk the plan then refuses - loudly, by name, not silently.