# PF1 - QFN's long prompt read: equal chunks instead of fixed 14,336 + a small tail (report)

Branch `saguaro/q1-pf1-qfn-even-chunks`, off dev `7fbad4843`. No card was used here
(the split is pure host arithmetic; the probe rerun and the KL check are the manager's
mortar/mangonel jobs, recipes below).

## Where the chunk is sized (the answer to "find it")

- **serve start**: `--prefill auto` sizes the buffers' chunk in `generate.cpp` (the scan,
  `#2824`'s host plan `host_plan_chunk` -> `pf_plan_chunk`), printed as
  `saguaro serve: prompt chunk auto: 14336 tokens, a 96-slot ring`
  (engines/qfn/src/program/generate.cpp:10000).
- **serve per request**: `lend_want` -> `planned_chunk` (:16956 -> :16959, the lambda at
  :8831) sizes the loan, `Prefill::relayout` lays the buffers at it (:17095) and the read
  loop splits the segment
  `for (c0 = 0; c0 < n; c0 += C)` (engines/qfn/src/prefill/prefill.cpp:3196). This is where
  the probe's `4 x 14,336 + 2,662` came from: `equal_chunk` was opt-in only.
- **single generate**: `generate.cpp:25398-25440` (the same `equal_chunk` / `planned_chunk`,
  the `prompt chunk auto` INFO).
- **layer split with `--prefill-pipe`**: `Prefill::plan_chunk` / `pipeline_chunk`
  (prefill.cpp:2577-2617) picks the per-run chunk *within* the buffers' chunk - untouched,
  and its `r = 1` arm is the same even-out formula.

## What changed

**`even_chunk(tokens, cap, stream_all_min)`** - new pure function in
engines/qfn/include/strata/program/prefill_plan.hpp:139: `n = ceil(tokens / cap)` chunks of
`ceil(tokens / n)` rounded **up** to the 256-token tile, **never above `cap`**; unchanged
`min(cap, round256(tokens))` when `n <= 1` or today's last chunk is under
`stream_all_min` tokens. It turns PR #693's opt-in rule into the default.

- **Step 1 (3be55513a)** - `generate.cpp`: `equal_chunks` (default ON) and the `equal_chunk`
  lambda now delegate to `even_chunk` with the engine's live `Prefill::stream_all_min_tokens()`;
  every caller keeps its own wiring (`planned_chunk` still prefers `balanced_chunk` when the
  host plan chose a smaller chunk; `request_chunk` - used by `SAGUARO_SPLIT_SMALL_OWN` - stays).
  The serve auto INFO gains a line (generate.cpp:10003):
  `saguaro serve: prompts longer than one chunk read in equal chunks, no short tail
  (SAGUARO_QFN_EVEN_CHUNKS=0: fixed chunks)`.
- **Step 3, the switch (3be55513a)** - `SAGUARO_QFN_EVEN_CHUNKS`: unset = on, any value
  starting `0` = today's fixed chunks + tail (the A/B off). `SAGUARO_PREFILL_EQUAL` keeps its
  old meaning (on only at `1`) while the new name is unset, so old A/B scripts keep working.
  The engine child inherits the whole environment (`child_env` copies `os.environ`), so
  **no Python changed and `serve/qfn_engine.py` did not need re-extraction**.
  Documented at docs/SETTINGS.md:2118 and in `--prefill`/`--prefill-pipe` help.
- **Tests (796c742a6)** - engines/qfn/tests/program/prefill_plan_test.cpp:127-160.

Existing limits, each checked:

| limit the auto chunk encodes | how the equal chunk respects it |
| --- | --- |
| VRAM borrow / the lend | the equal chunk is `<= cap`, so the loan (`part_slots`, the #2090 halving loop) only ever shrinks vs the chunk the scan priced |
| the ring | `ring_slots(T)` switches only at `stream_all_min` (prefill.cpp:329,341); the rule never lowers a chunk past it (see next row), so the 14,336 rig's 96-slot ring stays 96 at 12,032 |
| MMQ tiles | chunks stay on the 256-token tile grid (the same grid `request_chunk` uses) - full tiles, which is the point: the probe's ragged 2,662-token tail ran the underfilled pass |
| `--prefill-pipe` on T4 | untouched: `pipeline_chunk` still chooses the read's chunk within the buffers' chunk; `pipe=1`'s own rule is the same formula |
| the light tail | a last chunk under `stream_all_min` moves only its routed experts - nearly free - so it stays fixed; evening it would add a full pass (the two-4090 `+25%` note). Brute-forced (scratch/even_probe.py, caps 512..14,336, lengths to 300K): the rule never creates a last chunk below `stream_all_min` and never changes the chunk count |

The probe's read: 60,006 at 14,336 -> `even_chunk = 12,032` -> **5 x 12,032 (last 11,878)**
instead of 4 x 14,336 + 2,662: same 5 passes over the streamed experts, no half-power chunk.

## Step 2 - is QFN exact across chunk sizes? (code answer)

**Not provably by construction; measured identical above the regime floor.** The code
documents chunk-size-sensitive kernels only *below* `stream_all_min` - "below ~1,000 tokens
the output changed on Q2_0 (a smaller chunk takes other kernels)" (prefill.cpp:192) - and
above it the recorded A/Bs say the bits do not move: the stream-min 2048 -> 1024 change was
"the same output" (prefill.cpp:190-195), gfx12's 16,384 chunk has "residuals identical to
8192" (generate.cpp:3430), `tests/hip/prefill_hcd_exact_parity.cpp` requires the HCD GEMM
bit-equal "for several chunk sizes T", and both #2824's `balanced_chunk` and #693's even
rule already re-chunk long prompts in shipped builds. What is *not* invariant by
construction: the MoE row buckets regroup per chunk (an expert's row-block size follows its
chunk's token count), so exactness rests on those measurements, not on the kernel shapes.

This change keeps every chunk it produces in the same regime today's full chunks sit in
(`>= stream_all_min` - proven property; on the 256-tile; `<= cap`), and prompts of one
chunk or with a light tail take the unchanged path. The remainder is a summation-order
question -> **the KL check is the manager's card job**:

```
/opt/llm/saguaro/.venv/bin/python tools/qfn/kl.py run --config <rig.json> --set tools/qfn/kl-set.json \
    --out scratch/kl-fixed --env SAGUARO_QFN_EVEN_CHUNKS=0
/opt/llm/saguaro/.venv/bin/python tools/qfn/kl.py run --config <rig.json> --set tools/qfn/kl-set.json \
    --out scratch/kl-even   --env SAGUARO_QFN_EVEN_CHUNKS=1
/opt/llm/saguaro/.venv/bin/python tools/qfn/kl.py compare scratch/kl-fixed scratch/kl-even
```

(one engine at a time, the base arm first as the reference; `kl.py` already pins
`SAGUARO_PREFILL_CPU_SHARE=0` etc; pass rule `RULE`: mean KL <= 0.01, confident top-1 >= 98%,
dPPL <= 0.005, first-KL <= 0.01. `kl.py build` needs the manager's docs corpus - the frozen
`kl-set.json` rides in tools/qfn/ and both arms score the same positions.)

## Step 4 - the chunk boundary (report only, sized)

What runs between two chunks on a solo serve read (the probe's rig), in order, with the
host work between the previous chunk's last kernels and the next chunk's first enqueue:

1. `ple_land()` / wait for the read-ahead (prefill.cpp:5630-5636) - already overlapped: the
   next chunk's PLE n-gram rows and their SSD reads run on a thread into the second of two
   buffers while the GPU computes (prefill.cpp:3119-3121). Not a stall.
2. `issuer.join()` (:5637) - the per-chunk expert-issue thread; its copies ride `m.copy` and
   drain here.
3. the full `cudaStreamSynchronize(m.cs)` (:5762) - the wait until the chunk's last kernel
   retires (the engine times it: `host_sync_ms`), then the host callbacks (:5767-5768: the
   serve progress/heartbeat, checkpoint decisions). **This is the serial boundary**: nothing
   of the next chunk is enqueued until they return, which is exactly the probe's ~0.5 s band
   (busy still 93-100% - the GPU is draining the memory-bound last layers, not idling).
4. The next chunk then enqueues its embeddings, the landed PLE and layer 1's expert stream.

The other two names in the plan are not boundary work: the next chunk's experts stream
per-layer *inside* the chunk through the 96-slot ring (only layer 1 restarts at the
boundary), and the chunk's K/V is appended to the host copy per layer inside the chunk too
("the chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident
blocks", prefill.cpp:3889-3891); the prefix reload `[0, p0)` - the engine's largest host
read (prefill.cpp:3938-3941) - is measured per read by the engine's own line
`KV staged this read: %.0f ms on stream, %.2f GiB copied host->VRAM` (:5858) - read it off
the probe log for exact bytes (it grows linearly with the chunk index; equal chunks keep the
total the same since the chunk count is unchanged).

Can the boundary overlap the previous chunk's last layers? The sync cannot move earlier (the
checkpoint/progress callback must see the chunk's K/V committed), and what could overlap -
enqueuing the next chunk's embeddings + layer-1 stream while the callbacks run - needs the
residual buffer double-buffered: the next chunk's embeddings write `m.R`, which the previous
chunk's last layers still read. That is a structural change (ping-pong `m.R`, the per-chunk
tables re-entrant), not trivial, so per the plan: **no code**. Value if ever done: the
probe's 4 boundaries ~ 2 s of 25.7 s (~7-8% pp); this change already removes the ~3 s
half-power tail (~11%) and keeps the boundary count as it was.

## Files

- engines/qfn/include/strata/program/prefill_plan.hpp (+even_chunk)
- engines/qfn/src/program/generate.cpp (switch, lambda, serve INFO, help)
- engines/qfn/tests/program/prefill_plan_test.cpp (+split tests)
- docs/SETTINGS.md (the `SAGUARO_QFN_EVEN_CHUNKS` line)

## Runs

| what | result |
| --- | --- |
| `prefill_plan_test` (g++ direct) | `prefill_plan_test: ok` - the plan's sizes (2K, 14336, 14337, 60006, 1M at caps 14336/8192/4096/2048 + 14080/1024 sweep), the probe case `60006@14336 -> 12032`, the light-tail and tile-rounding cases, the property sweep |
| `tools/qfn/build.sh scratch/b-qfn` (CUDA sm_75, llama.cpp 3cf03257f fetched by setup's own `get_llama_cpp` into the ignored `third_party/llama.cpp`) | `QFN BUILD OK 796c742a6`, 180/180, no new warnings; `saguaro-qfn --help` shows the new `--prefill` wording |
| `ctest --test-dir scratch/b-qfn -R prefill_plan_test` | `100% tests passed, 0 tests failed out of 1` |
| `tools/check_hip_compat.py` | rc=0, "every CUDA name ... has a mapping, no inline PTX, and no void* arithmetic" |
| clang HIP syntax check (`tools/hip_syntax_check.py`) | **not run - no ROCm in this worktree** (`/opt/rocm` absent, `SAGUARO_HIP_SYNTAX_ROCM` unset). The diff is host-only C++ with no CUDA runtime names and no `.cu`/`.cuh`; the same files compile in both builds and CI's `qfn-hip-compile` job (build_hip.sh, all targets) is the gate. Honestly recorded, as the sibling reports |
| card runs | none here (no card); the manager reruns the probe on mortar and mangonel with the switch on/off (the serve auto INFO line names the arm) |

## Open questions

1. **1M at cap 14,336**: `ceil(1,048,576 / 74)` tile-rounds back onto 14,336, so that shape
   keeps today's 73 + a 2,048-token tail (already a full-stream chunk; not an underfilled
   one at 1024+). Evening it would need `n` above the cap or a smaller tile - left as the
   rule says (never above the configured chunk).
2. The equal-chunks INFO prints only under `--prefill auto`; an explicit `--prefill N` run
   gets it silently. Fine for the probe (the setup writes auto); widen if the A/B wants it.
3. `--prompt-cache-tail`'s "near-tail chunk boundary" and any saved slot-grid/turn checkpoint
   positions shift with the geometry (deterministic per length, but a cache written by the
   off arm resumes at a different boundary - costs a re-read, never wrongness).
4. `balanced_chunk` (#2824) keeps its own 40%-tail rule instead of delegating to
   `even_chunk` - it already avoids stubs and must not exceed the *plan's* chunk; the two
   rules now live in the same header.
5. `pipeline_chunk`'s `r = 1` arm (prefill.cpp) re-implements the same formula rather than
   calling `even_chunk` (prefill.cpp does not include the program header); drift risk noted.
6. The KL verdict and the probe's tok/s/W traces (on vs off) are the manager's runs; the
   expected probe win is the ~3 s half-power tail, not the ~2 s of boundaries.
