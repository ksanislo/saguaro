# REPORT-slow-read-chat-145

A chat keeps answering beside a prompt read that is very slow. Base `int-145-prep` (`a13b49abf2`). Three numbered
steps, one commit each, no GPU of any kind touched.

The measured shape this plan is about (PLAN line 3-4, `ref/small-ram-saguaro-nemochonk-nano-c-server.out`,
1.4.4-rc1, NemoChonk Nano Q2_K, two T4s, most experts in RAM): a 24,650-token prompt read at 14-21 tok/s in chunks
of 2048 (~100 s a chunk); a 28-token chat sent 2 s into that read had **no words at the client after 300 s** (the
server counted 26 tokens at 290 s - ~11 s a token). The fix's target: the chunk beside a waiting or running chat is
sized by the read's own measured time, so the chat's pause is at most a few seconds, never a fixed count; a lone read
keeps its whole chunk and loses no speed.

## Step 1 - where the chat's time goes (commit `b1cf1b4371`)

`slow_read_chat_case` in `app/model_host/tests/host_loop_test.cpp` rebuilds the shape on the toy family - a 2048
chunk like NemoChonk's `read_chunk`, two rows like `--parallel 2`, the chunk made slow by the sleeping
`read_hold_ms` hook (600 ms per prefill of >= 512 tokens), no GPU - and prints the chat's three marks beside the
read's own chunk plan. Measured (both seats, `scratch/step3-diag5.log`):

- the read's chunk ends: `2048 4096 6144 8192 10240 12287 12288`;
- the chat: its prompt read done **601 ms** after it was sent, its first token **1202 ms** after, its tokens at
  `1202 1202 1802 2402 3003 3006 3006 ...` ms - **one token per read chunk, ~600 ms apart**, then fast once the
  read ends;
- the interleaving (`0`/`1` a read chunk end, `-1` a chat token): `0 0 1 0 1 -1 -1 0 -1 0 -1 0 -1 ...` - the chat's
  tokens fall **between** the read's chunk ends.

Both causes the plan names are therefore real and they compound:

1. **the chunk is too long** - every gap between the chat's tokens is a whole read chunk (600 ms here; 25-100 s on
   the cards);
2. **the chat gets one step per chunk** - `read_rows` takes ONE chunk and returns, `decode_turn` steps the chat once,
   so the chat's rate is one step per chunk time.

On the cards the chunk under way cannot be cut either (NemoChonk yields at a pass boundary, `nc_model.cpp:2625`),
which is the 26 s its own prompt read took; the toy's prefill is one blocking call, so the chat is sent between
chunks here and its 28-token read goes in at once - what the toy pins is the spacing after that. The test asserts only
correctness (both answers `== toy_greedy`), so it holds across the fix; the printed marks are the diagnosis.

## Step 2 - the fix (commit `ef1970b5b5`)

QFN is the reference: `beside_chunk` (`engines/qfn/include/saguaro_qfn/program/batch_read.hpp:42-48`) returns
`min(chunk, max(floor, by_time))`, `by_time = (int64)(rate * budget_ms / 1000)`, `budget_ms` ~1 s, `floor` 512, an
unmeasured rate defaulting to 512 tok/s - "a chunk under the floor trades its fixed cost for decode gaps." The host
loop already ports this rule in `read_wait_chunk` and `read_chunk`'s beside path (PLAN-read-beside-chunk-145), but
two defects made it fail a very slow read:

1. **the by-time chunk was rounded down to whole passes of `kPass`=256** - `(int64)(rate*beside_ms)/kPass*kPass`. A
   read slower than one pass a second (NemoChonk's 20 tok/s x 1000 ms = 20 tokens, under one 256 pass) had its
   by-time chunk dropped to **0**, so the chunk beside a chat fell back to the fixed 512-token floor - a ~25 s pause.
2. **the floor was hard-wired to the host's `beside_least`=512** (`read_wait_chunk` used
   `max(beside_least, read_chunk_least)`), so no family could declare a smaller, time-informed chunk.

The fix, all in `runtime/sched/src/host_loop.cpp` on the existing sizing:

- a `by_time_tokens()` helper (anonymous namespace): rounds down only when the by-time chunk is at least one whole
  pass, and otherwise keeps it as it is - the measured time's chunk, not the pass rounding's nothing;
- `read_chunk`'s beside path (host_loop.cpp:537,559) and `read_wait_chunk` (host_loop.cpp:575-576) now take the
  floor from the family's `read_chunk_least()` when it declares one, else `beside_least`. This is what
  `host_loop.hpp:102-106` already documented ("never below the family's smallest good chunk (Model::
  read_chunk_least, else this loop's beside_least)") - the old `max(...)` contradicted its own header.

`models/nemochonk/model/nc_model.hpp` declares `read_chunk_least() = 64`. Its `prefill` reads
`n = min(chunk.size(), step)` per pass (`nc_model.cpp:2605-2606`), so a 64-token chunk is a valid partial pass over
the experts those 64 tokens stream, and the call already sizes the next chunk by its own measured time (`stepped_` +
the pass event wait, `nc_model.cpp:2629-2630`). A read beside a chat is now 64 tokens - **~3-5 s at NemoChonk's
14-21 tok/s** - instead of the 512 floor's ~25 s.

**No speed lost for a lone read:** `if (!decoding()) return cfg_.chunk` (host_loop.cpp:553) is untouched and a read
with nobody beside it still takes the whole chunk; the 64 floor binds only beside a chat. **NemoChonk is the only
family that declares a floor** (grep: `read_chunk_least` is overridden nowhere else), so every other family - and the
plain toy in every pre-existing case - is bit-identical. The 64 is a starting figure; the card run (small-ram (c))
is the measure that confirms and tunes it.

## Step 3 - the tests (commit `668b20bd26`)

The toy family gains a `read_chunk_least` knob (`Faults.read_chunk_least` + `ToyModel::read_chunk_least`, default 0
= declares none, so every case before this plan is bit-identical and the full suite still passes). The new case
`slow_read_chat_bound_case` (`app/model_host/tests/host_loop_test.cpp`) sets it to 64 - the figure NemoChonk declares
- and makes the read slow with the sleeping hook (`read_hold_ms` 1100: the read's first 512-token chunk takes ~1.1 s,
the measured rate ~0.47 tok/ms), so the by-time sizing bites. Three sub-cases, run on **both seats**: the chat
**DURING** the read (sent once its first chunk has measured the rate - the plan's shape, and the one the gate's (c)
sends 2 s into the read), **BEFORE** it (sent first, the read right behind), and **AFTER** it (sent once the read is
done, on a 512-token read to keep the module's clock down). Measured (`scratch/step3-diag5.log`, both seats):

| sub-case | the read's chunk ends | the chat's longest pause | pinned |
|---|---|---|---|
| DURING | `512 768 1023 1024` | 2-3 ms | every chunk after the first `<= 256`; pause `< 1000 ms` |
| BEFORE | (waits the first chunk) | ~1100 ms | pause `< 5000 ms` |
| AFTER  | (read already done)      | 1-3 ms   | pause `< 1000 ms` |

Each sub-case also pins the plan's two invariants: the read's answer is `toy_greedy(long_p, 3)` whatever the chat does
beside it, and the chat's answer is `toy_greedy(chat_p, 32)` - the chat never changes what the read computes.

- **DURING** is the fix's mark: every chunk after the first is the measured time's (0.47 tok/ms x 1000 ms = 465,
  rounded down to a pass's 256), and the family's 64 floor lets it stand there instead of the old
  `max(beside_least, read_chunk_least)` = 512 floor lifting it to the whole chunk. 256 is under the hold's own
  512-token threshold, so those chunks are **not held** and the chat's pause is 2-3 ms. Without the fix the chunk
  stayed 512, the hold applied to it, and the pause was the ~1100 ms hold per token - the starvation. The `<= 256`
  chunk and `< 1000 ms` pause assertions are exactly what the fix turns.
- **BEFORE**: the chat waits the read's first, not-yet-measured chunk and then runs - the plain toy's read does not
  yield mid-chunk the way NemoChonk's `reads_yield` does, so that one chunk (~1100 ms, the hold) is the bound and the
  chat is answered, not starved.
- **AFTER**: alone, the pause is the toy's own step time.

`read_wait_chunk` is ON for the pin because it sizes the chunk by time whether the chat WAITS (queue not empty) or
RUNS (decoding) - `host_loop.cpp:547` - which makes the marks the fix's and not the scheduler's. NemoChonk's
production runs the switch **off** (`SAGUARO_HOST_READ_WAIT_CHUNK` unset, `host_main.cpp:1382`) and takes a
beside-a-running-chat chunk from `read_chunk`'s beside path (`host_loop.cpp:557`) - the very same rule (by_time_tokens
at the measured rate over the `read_chunk_least` floor) that step 2 fixed identically.

`host_loop_test` rc 0, both seats, 0 failures.

## Verification

- CPU build: `cmake -G Ninja -B scratch/build-cpu -DCMAKE_BUILD_TYPE=Release -DMAYA_BUILD_TESTS=ON`.
  `host_loop_test` builds rc 0; `nemochonk_model` builds rc 0 (`nc_model.cpp` recompiles clean against the new
  override). The one build warning (`ggml_table_f32_f16` weak symbol) is pre-existing and unrelated.
- `host_loop_test`: rc 0, both seats, 0 FAIL (full module, `scratch/step3-diag5.log`).
- **No GPU touched**: no CUDA/HIP test binary, no engine, no `nvidia-smi`/`rocm-smi` load. Relative paths only;
  scratch/ for every log; one test module run at a time; no sub-agents; no `cd`/`git stash`/`pkill -f`/`pgrep -f`.
- **HIP/CUDA: no device part in the changed files.** The branch's five files - `runtime/sched/src/host_loop.cpp`,
  `models/nemochonk/model/nc_model.hpp`, `app/model_host/tests/toy_family.{cpp,hpp}`,
  `app/model_host/tests/host_loop_test.cpp` - are host-side C++ and CPU test code: `host_loop.cpp` carries no device
  marker at all; `nc_model.hpp`'s only CUDA/HIP mention is a comment (`:331`, the decode-step graph note) and NemoChonk's GPU kernels
  live in `nemochonk_kernels`, which this branch does not touch; no `.cu`/`.hip` file includes `nc_model.hpp`; and
  none of the five is a HIP/CUDA source. A device `-fsyntax-only` check is therefore inapplicable. (The one-time HIP
  configure's `--ggml` toolchain, `/data/llm/toolchains/llam`, is also absent from this machine; the ROCm syntax
  tree is present but there is no device file for it to check.)
- **Module timing**: `host_loop_test` runs ~114 s, hold-dominated and variable under load (113-137 s observed across
  runs) against its 120 s ctest `TIMEOUT`. The spread is the base suite's, not the new holds - the two added cases
  contribute ~16 s (the step-1 diagnosis ~7 s, step 3 ~9 s), with the holds kept near their floor (a by-time chunk
  only escapes the 512 hold when the hold exceeds ~1 s) and the AFTER sub-case on a short read.

## GPU tests / card runs owed (the manager's) - none run here

No GPU of any kind exists on this machine, so no GPU test was run. The card runs the plan owes (PLAN line 10):

1. **small-ram (c) for NemoChonk on two T4s** (`tools/gate/small_ram.py` scenario (c): a short chat 2 s and 20 s into
   a long read, `--parallel >= 2`). This is the measure of the fix on the real family: the chat's first words and
   tok/s beside the 24,650-token read, against the gate's bounds `C_MAX_FIRST_S`=180 and `C_MIN_TOK_S`=0.5 - both of
   which the pre-fix shape failed (~11 s a token, no words for 300 s). The gate runs with
   `SAGUARO_HOST_READ_WAIT_CHUNK` unset, so NemoChonk's chat-adjacent chunk comes from the beside path
   (`host_loop.cpp:557`) - the same rule the toy pins via `read_wait_chunk`.
2. **reads alone at the same speed on T4, P40, 9070 XT** - confirms no speed lost for a lone read (the whole chunk
   stands, host_loop.cpp:553).

## Notes and caveats

- **NemoChonk's `read_chunk_least`=64 is a starting figure**, informed by its 14-21 tok/s rate (~3-5 s a pause). The
  card run is the measure that confirms/tunes it. One thing to watch: the chat gets one step per chat-adjacent chunk
  (~3.2 s for a 64-token chunk), so its tok/s is roughly tokens-per-step / 3.2 s; if draft acceptance under read
  interference leaves it under the gate's `C_MIN_TOK_S`=0.5 (i.e. fewer than ~1.6 tokens a step), the floor - or the
  bound - will need tuning, and the card run will say which.
- `read_wait_chunk` and `SAGUARO_HOST_READ_WAIT_CHUNK` stay off by default ("Off until measured on a card"); the fix
  improves the beside path and `read_wait_chunk` identically, so either switch position bounds the pause.
- The step-1 diagnosis (`slow_read_chat_case`) and the step-3 pin (`slow_read_chat_bound_case`) both remain in
  `host_loop_test`; the diagnosis asserts only correctness and prints the marks, the pin asserts the bounds.