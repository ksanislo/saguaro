# REPORT: lp1 — recurrent-depth loop adapter (`--loop-adapter`) ported to the QFN engine

Status: **plan step 1's port is complete (steps 1a–1i, branch `saguaro/q1-lp1-loop-adapter`).**
Everything compiles with the real CUDA 13.1 toolchain and the full engine binary `saguaro-qfn`
links; the CPU test suites are green. **No GPU was run** — the accuracy check (plan step 1's
decision point) and all GPU verification are the manager's, enumerated below.

## What was ported

Upstream Strata's Looped Qwen3.8-Flash-Next adapter (`--loop-adapter`): runs the core layers
`[core_start, core_end)` T=2..8 times per forward, with per-pass LoRAs on the core projections
(GDN qkv/z/a/b/out, QSA q/k/v/o, MoE router, shared expert) + coda LoRAs, a grouped-RMSNorm
workspace entry / cross-pass mixer, per-pass GDN + KV state, optional ratio-preserving
LoopCD-Hidden (`--loop-cd-omega`, `<think>`-gated via `--loop-cd-thinking`), and execution-mode
keying of every conversation cache / session save. Sources: upstream commits `c620e729c`,
`0c63a902c`, `1a26f5f85`, `0703867d1`, `e3f62bfe9` (design: `docs/LOOPED_ADAPTER.md`, ported
copy at `scratch/upstream/LOOPED_ADAPTER.md`).

### Commits (newest first)

| step | commit | what |
|---|---|---|
| 1i | `b6fb8586e` | `src/kernels/loop_adapter_test.cpp` (upstream 070's test, adapted): 344 checks — omega/think-gating semantics, loop cache-key derivation, cache + session-file mode isolation. Registered under `SAGUARO_BUILD_CONVERSATION_TESTS` (CPU-only). |
| 1h | `bf5934e86` | `strata_control/user_args.py`: the five loop flags in `USER_KEPT_FLAGS`, think-ids pair in `MULTI_VALUE_FLAGS`. |
| 1g | `18dfdb51b` | `generate.cpp`: CLI (`--loop-adapter/--loop-passes/--loop-cd-omega/--loop-cd-thinking/--loop-cd-think-ids`), loader + start-up refusals, fingerprint + INFO fields, `loop_key` through the whole conversation-cache chain, per-request `loop_passes=`/`loop_cd_omega=`/`loop_cd_thinking=` request keys, `set_loop_request` wiring, session/turn-hold mode guards. |
| 1f | `a7e409e4c` | `prefill.cpp/.hpp`: the looped schedule in the batched prompt path — schedule-driven layer loop, residual checkpoints, workspace entry + cross-pass mixer, GDN/QSA/router/shared-expert LoRA hooks, per-pass state slots, per-token LoopCD tail, DF2 tap gating, per-request bypass. |
| 1e | `10e6812cd` | `verify.cpp/.hpp`: the looped schedule in the CUDA-graph verifier — per-pass state buffers, hooks, omega staging, materialize tail, lazy T=1 bypass graph bank, flag-set slots 2·64·2 → 2·160·2 (T=8 headroom). |
| 1d | `369dd5d86` | conversation cache + session file carry `loop_key` (0 stock / 1 bypass / ≥2 config hash); `LOOPKEY1` 16-byte session-file trailer (stock files byte-identical); tests +23 checks. |
| 1c | `2c0d6eb9e` | `session.cpp` + `conversation_state.cpp`: extra passes' GDN/QSA state sized into the session carve, snapshot/restore validation admits the grown alloc. |
| 1b | `13d8a1496` | `shared_expert_multi` grows the shared-expert LoRA (pass, layer), incl. this tree's BF16 (UD-Q8_K_XL) branch. |
| 1a | `433126c83` | kernels + loader: `loop_adapter.hpp`, `cuda/loop_adapter.cu` (safetensors/JSON loader, FP32 CUDA-graph-safe kernels, cuBLAS Sgemm), `loop_adapter_stub.cpp` for non-CUDA backends; build wiring incl. gfx906 hip_compat cublas shim. |

Each commit message carries the full divergence mapping from upstream — this report is the
manager's guide, not a second copy of that detail.

## Verification done (no GPU touched)

- **Compile**: every touched object with CUDA 13.1 `nvcc`/`g++` in `scratch/build-lp1-cuda`;
  **full link of `saguaro-qfn`** (184-step build) — no unresolved symbol anywhere in the port.
- **CPU tests** (`scratch/build-lp1-cpu`, `SAGUARO_BUILD_CONVERSATION_TESTS=ON`): ctest
  selection `conversation|session_dir|turn_save|loop_adapter` = **8/8 green**, including
  `loop_adapter_test` (344 checks, 0 failed), `conversation_cache_test` (+14), `conversation_file_test` (+9),
  `session_dir_test`, `turn_save_test`, `conversation_split_failure/host_copy/memory_test`.
- CUDA build dir keeps `SAGUARO_BUILD_CONVERSATION_TESTS=OFF` — unaffected by the test addition.
- One pre-existing warning in `generate.cpp` (unused `w` in HEAD's batch-timing lambda) — untouched.

## What the manager must run on GPU

### 0. Weights (prerequisite)

- Qwen4 adapter: `Qwen4-35B-A3B-Loop.safetensors` (147.4 MB, sha256
  `072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2`) in
  `strata-engine/Qwen4-35B-A3B-Strata` (mirrored in `SC117/...`) — outside this worktree, verify presence.
- Flash-Next adapter: **open item** — the plan says find upstream's published checkpoint (the
  upstream doc's example uses `ckpt_final.safetensors`); no URL in the doc. The loader reads the
  optional sibling `.json` for `core_start`/`core_end`/`coda_lora_layers`/`lora_alpha`/`t_max`/`mode`
  — confirm the JSON matches the model (Qwen4 core is 16..31 of 48).

### 1. Refusals (exit 2, cheap)

- `--loop-adapter F --layer-split K` (any cut, incl. same-GPU) → refusal.
- `--loop-adapter F --batch N` → refusal.
- P125j layer pause with a looped core active → refusal message (kept working under `--loop-passes 1`).
- Per-request `loop_passes=` with a value other than 1 or the loaded N → error line, no read.

### 2. Correctness battery

1. **Bit-exactness (plan step 3)**: identical prompt/tokens/seed **with vs without**
   `--loop-adapter`, and with `--loop-adapter --loop-passes 1` → outputs bit-identical.
   Structurally guaranteed (stock/bypass schedule carries the same base ordinals; every hook gated
   on `loop_on`; DF2 tap returns true for bypass) — confirm at runtime.
2. **T=2 smoke**: prompt read + decode with `--loop-adapter F --loop-passes 2` (no crash/hang,
   sane output). Then T=8 (exercises the 160 flag-set slots) and a chunked-prompt boundary case.
3. **Per-request keys**: `loop_passes=1` / `loop_passes=N` / `loop_cd_omega=` / `loop_cd_thinking=`
   on the request line; mode change mid-session → fresh read, no cross-mode reuse.
4. **Cache isolation live**: park a looped conversation → a stock (or different-mode) request must
   not reuse it; session file written under loop mode carries the `LOOPKEY1` trailer and reads back.
5. **LoopCD**: `--loop-cd-omega 0.x` with and without `--loop-cd-thinking` (defaults 248068 248069).
6. **Park/restore with extra state**: snapshot a looped session, restore, continue (per-pass
   GDN/QSA state rides the image).
7. **VRAM**: ~268 MiB FP32 adapter at T=2 (upstream figure) + lazy T=1 bypass graph bank (~100 MiB,
   all window widths) on first `loop_passes=1` request. Check fit on the target card.
8. **MTP/DFlash2 + loop (optional, untested here)**: upstream's doc claims full compatibility;
   this port does not refuse it. The DF2 tap is gated to tap the final pass; this tree's extra
   DMTP taps (prefill `tap_mslot`, final mixer) are unchanged — last-write-wins = final pass, and
   the final mixer fires once (layer 47 is outside the core). If tested, run without speculation first.

### 3. A/B eval — plan step 1's decision point

`tools/quality_score.py` against a running server; two engine starts on the **same build**:

- arm 1 (stock): no `--loop-adapter` (or `--loop-adapter F --loop-passes 1` — same bypass);
- arm 2 (looped): `--loop-adapter F --loop-passes 2`.

Both with thinking on, 128K cap (`--max-context 131072`), then
`python tools/quality_score.py http://127.0.0.1:PORT --set gpqa-diamond --set-file <questions> --out <arm>.jsonl`
and `--set agentic`. Compare time-to-correct-answer. **Plan's rule: if no accuracy gain worth
~1/3 decode slowdown → park with the numbers.** Upstream's own numbers (be sceptical): Qwen4 card
36-prompt test "quality about the same"; M5 Max 79-80 → 51-53 tok/s (-1/3).

## Deviations, disclosures, known gaps

1. **MTP is NOT refused** — and the 1f commit message wrongly says "MTP with adapter is refused in
   the generate.cpp commit". Correct reading: upstream's doc claims loop + MTP/DFlash2/`--spec`
   compatibility and this port refuses neither; the DF2 tap is loop-aware. MTP+loop is untested in
   either engine (see battery item 8). Plan step 2's "fix or measure" note stands.
2. **Refusals are stricter than upstream**: any `--layer-split` (upstream supports cyclic multi-GPU
   splits inside the core; this tree has none of that machinery) and `--batch > 0`. Cyclic split,
   `--layer-split auto`, `--split-device`, `STRATA_SPLIT_OVERLAP` interplay: all plan step 2.
3. **Per-request HTTP JSON fields** (upstream `serve/server.py` + `http_api.py`: `loop_passes`,
   `loop_cd_omega`, `loop_cd_thinking`, `--loop-direct-t1`) are **plan step 2**. This port has the
   engine-native request keys only (`loop_passes=` etc., same protocol as `ckpt=`).
4. **Session-dir v3 tier carries no loop key**: a looped conversation restored from there reads
   back stock and is refused for reuse — safe (mode-change guard) but loses the cache hit. Plan step 2.
5. **`kv_prefetch_after` stands aside** under the looped core (layer-ordered prefetch cannot name a
   step's position). Bypass/stock unaffected.
6. **GDN a/b LoRA form**: with a down-LoRA present the fused SwiGLU+Q8_1 launch steps aside (the
   LoRA needs the FP32 post-SwiGLU rows); on Qwen4 UD-Q8_K_XL the extra-pass base gate comes from
   the BF16 pack rather than Q8_0 rows — upstream-faithful, bypass unaffected.
7. **Non-CUDA backends**: `loop_adapter_stub.cpp` makes HIP/Metal/SYCL builds compile with a no-op
   loader ("not loaded"); the looped path itself is CUDA-only in this port. T4/P40/9070 XT/Metal:
   plan step 2.
8. **Test adaptation (1i)**: upstream's spill-tier test section dropped (no spill tier here);
   fixtures carry a checkpoint because this tree's `superseded_at` keeps checkpoint-less entries
   (no `live_extended_by` branch — that upstream change is out of scope).
9. `longest_cvec` diagnostic unchanged (token ids only, no state); `SAGUARO_BATCH_READS`
   unreachable (adapter refuses `--batch`); pipelined two-card reads and batch-slot runs untouched.

## Still to do (plan step 2, only if the A/B wins)

Per-request `loop_passes` in serve (both API paths) + `--loop-direct-t1`; session-dir v3 loop key;
multi-GPU cyclic split on our layer split; MTP measure/fix; T4 + P40 + 9070 XT + Metal; setup
option + catalog entry (sha256 download); Models page toggle; SETTINGS/README rows.