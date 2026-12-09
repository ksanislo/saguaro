# REPORT-ple-auto-metal-fnext

`--ple-io auto` with Qwen3.8-Flash-Next (28.8 GB PLE table) on the 32 GB M2 Max — read + verification of the
1.3.5-rc5 Metal fix, carried out on the Linux worktree (no Mac, no GPU run here). Base: v1.3.5-rc5 (the branch was
fast-forwarded `ec20e9978..d4762a34c` to the plan's base first; the tree is clean at the tag).

## What changed

Nothing in the tree. The plan is a read-and-verify task ("fix only if wrong"); the rc5 Metal fix
(`b8699ebb6`, in v1.3.5-rc5) is correct for Flash-Next, so no Metal-only file and no `SAGUARO_GPU_METAL`-guarded
block needed a change. The only artifact is this report. (The branch move to the plan's base is a fast-forward, not
a commit; `scratch/` holds the throwaway simulation and is gitignored.)

## The three questions, answered

The Flash-Next PLE table is `per_layer_token_embd.weight`, IQ4_NL: 320,001,536 rows x 90 B
(`PLE_HEAD_DIM` 160 for Flash-Next vs 128 for Qwen4, `ngram.hpp:34,48-49`) = **28.80 GB (26.82 GiB)** — the plan's
figure. The Mac config (`set_up_qfn_metal`, saguaro.py:12146) streams the experts (`SAGUARO_METAL_STREAM=1`), forces
`--mmap-experts` (and generate.cpp:4312 forces it on Metal too), sets the setup's arena
(`SAGUARO_METAL_ARENA_GB` = 12.8 for gsq-iq3_s, 9.3 for ud-q4_k_xl on a 32 GB Mac, `qfn_metal_arena_gb`), and adds
neither `--mtp` nor `--vision` (`--suffix-draft 0` when streaming).

1. **Does auto choose direct with the arena counted? — Yes.**
   The decision (generate.cpp:7179-7215) sets `pf.tier = expert_tier_want(...)` — which is **0** on Metal, because
   `--mmap-experts` is on and no `--resident-budget-gib` is given (expert_source.hpp:135) — then, under
   `#if defined(SAGUARO_GPU_METAL)`, adds `pf.tier += ple_auto_window_bytes()` (generate.cpp:7207-7211). That hook
   (window.cpp:3394) opens the model shard (`g_shard1`, set at generate.cpp:4311, before the decision), finds
   `ExpertStream::wanted` true (streaming), and returns `arena_budget(am)` — with `SAGUARO_METAL_ARENA_GB` set, that
   is the configured arena outright (arena_budget.h:113). So the arena IS the counted tier. The 28.80 GB table then
   exceeds the room on a 32 GB Mac for every plausible free-memory figure, so auto chooses **direct** (see the
   simulation below). The rc4 failure mode (ram chosen on 16.9 GiB free, then the arena lands over the locked table)
   cannot recur: the arena is in the room arithmetic before the choice.

2. **Does the stream plan size its mapped table by row_bytes? — Yes.**
   `Window::stream_arena` sets `am.ple_mapped = rows * row_bytes()` (window.cpp:1526) — the rc5 change from the
   `192.0` guess. For Flash-Next that is 320,001,536 x 90 = 28.80 GB (the 192/row guess would have said 61.44 GB,
   2.1x over). No other site still uses 192 for the mapped table (the only remaining `192`s are a reader stress
   test's header/spec constants, unrelated). Note: on a 32 GB Mac the decision is direct, so the table is never
   mapped and `ple_mapped` stays 0 there; the fix matters on a bigger Mac where auto could choose ram and map the
   table — there it now reserves the table's real bytes instead of over-counting them.

3. **Any other Metal RAM consumer after the decision? — None uncounted for this config.**
   - *Vision:* the Mac Flash-Next config passes no `--vision` and the model has no picture tower on the Mac
     (METAL.md:17-19). No consumer.
   - *Drafter:* no `--mtp` (MTP drafting needs it, generate.cpp:5245) and `--suffix-draft 0`; `--spec 2` is only the
     MTP verify-window parameter and is inert without a draft layer. No consumer.
   - *K/V growth:* the decision counts the committed K/V at the decision (generate.cpp:7212), and the K/V grows
     after it as a conversation fills — but that growth is met by the arena giving way (`Window::kv_room`,
     window.cpp:3309-3383, "the expert arena gave way"), not by the PLE table. With the table direct (this config),
     nothing is locked over the growth. (The residual risk is the ram-mode case on a bigger Mac — a locked table
     cannot give way — but that is not the 32 GB Mac shape and is unchanged by rc5.)

## Tests run (CPU-only, one at a time; no GPU, no engine, no nvidia-smi)

- `engines/qfn/src/core/ple_auto_test.cpp` (the decision rule, header-only): built `-std=c++20 -Wall -Wextra
  -Werror -O2`, **50 checks passed**, exit 0. It already pins Flash-Next's table (320,001,536 x 90 = 26.82 GiB) as
  not fitting a small room -> direct.
- `engines/qfn/metal/tests/arena_budget_test.cpp` (the arena rule, plain arithmetic): built clean, **all passed**,
  exit 0 — including the M4/M2-class 32 GB figures and `SAGUARO_METAL_ARENA_GB` winning outright.
- `scratch/flash_next_decision.cpp` (throwaway, gitignored): drives the REAL `arena_budget.h` + `ple_auto.hpp` +
  `expert_tier_want` for the Mac's figures. Result: for both Mac quants (arena 12.8 / 9.3 GB counted as the tier)
  and free memory swept 12-30 GB, **every figure chooses DIRECT**; the engine's log line for the rc4 gate's 16.9 GB
  figure reads "the PLE table is 26.82 GiB and only 0.00 GiB of room are left (15.74 GiB available, less the
  11.92 GiB expert tier, 0.47 GiB of committed K/V and the 4.00 GiB the plan keeps beside every consumer): direct".
  The counterfactual (arena NOT counted, 30 GB free) is still DIRECT — on a 32 GB Mac the 28.80 GB table never fits,
  so rc5's counting is belt-and-braces here (it is what saves the 10.73 GiB Qwen4 table, whose rc4 bug it fixes).

## Files examined (none changed)

`engines/qfn/src/program/generate.cpp` (decision :7179-7290, shard set :4311, Metal mmap force :4312),
`engines/qfn/metal/src/engine/window.cpp` (`stream_arena` :1490-1585, `ple_auto_window_bytes` :3394-3417,
`kv_room` :3309), `engines/qfn/metal/src/engine/arena_budget.h`, `engines/qfn/metal/src/engine/stream.cpp`
(`ExpertStream::wanted` :37), `engines/qfn/include/strata/core/ple_auto.hpp`,
`engines/qfn/include/strata/core/expert_source.hpp` (`expert_tier_want` :130),
`engines/qfn/include/strata/kernels/ngram.hpp` (row bytes), `saguaro.py` (`set_up_qfn_metal` :12146,
`qfn_metal_arena_gb` :12088), `docs/METAL.md`, `docs/MODELS.md`, `tools/qfn/download.json`.

## Left to the manager (GPU / Mac — not runnable here)

1. **The plan's one real start** of the Flash-Next config on the Mac's **beta** install (production's :8080 stays
   up): start it, capture the `--ple-io auto:` decision line and the `strata metal stream:` planned-footprint line
   (arena + held + n-gram reserve vs the cap), confirm the choice is **direct** with the arena in the tier figure,
   then stop it. This is the on-hardware confirmation of the simulation above.
2. A longer-conversation run on the Mac to watch the K/V growth give way from the arena (`the expert arena gave
   way` / `grew back` lines) with the table direct — the post-decision consumer path, read here but not run.
3. (Unchanged from rc5's own gate) the Qwen4 streamed-arena regression on the Mac, if the manager wants the rc4
   fix re-confirmed on hardware.

## Open questions

- None blocking. The rc5 fix is correct for Flash-Next on the 32 GB M2 Max; the decision is direct with the arena
  counted, the mapped-table sizing uses real row bytes, and no uncounted Metal RAM consumer remains for this config.
  The only thing this worktree cannot do is the Mac's real start (listed above for the manager).