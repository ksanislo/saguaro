# G2 - every engine announces keepread in READY (Saguaro 1.2.5, dev from a065bb515)

Plan: `PLAN-g2-keepread-word.md`; the audit rows and gaps: `ref/REPORT-a1-engine-parity.md`
(MiniMax-M3.1 §4, Inkling 2 §5, Hy4-Flash §2, and the "Shared / server" gap naming
`serve/server.py:1595-1600,1641-1647` vs `ds4_main.cpp:766`).

No server was started, no GPU was touched, no model was loaded. Line numbers below are true at the tip of
this branch (`c4f4443ed`).

## 1. What changed

**The engines say the word they really support** (`keepread` = "a prompt read that a STOP ends keeps what it
read, and the next request of the same prompt reads only the rest"):

* `src/mm3/mm3_main.cpp:605` - solo: `READY %d stop keepread`. P124j's keep has no switch here: the read's
  tokens stand in `state` (its `from` prefix match at `:657-658`), the cancel branch reports how far it read and
  returns without touching `state` (`:764-772`), and only the failed read's branch clears it (`:758-760`).
* `src/mm3/mm3_main.cpp:1054` - `--parallel`: `READY %d stop multi=%d keepread`. The `STOP <rid>` cancel
  (`:1488-1499`) keeps the sequence's `state` and `release()`s it (`:1117-1121`) still holding them; only the
  failed-read branch (`:1482`) clears.
* `src/hy4/hy4_main.cpp:962` - `READY %lld stop keepread`: the STOP is taken between chunks (`:1096-1099`), the
  cancel DONE reports how far it read (`:1110-1114`) and `state` is left alone.
* `src/ik2/ik2_main.cu:10187-10188` - solo: `READY %d stop%s`, the word printed only where the keep stands:
  `keep_n > 0 && (!drafter || draft_snap_on())` - `keep_n` is 0 with `SAGUARO_IK2_KEEP=0`, KV-streaming or KV-Q4,
  and a drafter's run keeps its read only under `SAGUARO_IK2_DRAFT_SNAP` (the keep itself: the two `g_cancel`
  checks at `:10860-10863,10881-10884` and the keep/snapshot branch at `:10913-10936`). Its `--parallel` line
  (`:10186`) says **no** word: that loop `slot_reset`s a stopped reader, "nothing of its prompt is kept"
  (`:10516-10525`).
* `src/ik2/ik2_main.cu:7401-7407` - `draft_snap_on()`: `SAGUARO_IK2_DRAFT_SNAP` read in one place, used by the
  READY word and by the request loop's `draft_snap` (`:10838`).
* Header comments updated where they list the READY line: `src/mm3/mm3_main.cpp:5`, `src/hy4/hy4_main.cpp:59`.

**The server reads the words** (`serve/server.py`):

* `:1575` `keepread_said = False`, set at `:1606` from READY's fields; `:1607-1608` the word gives
  `keeps_stopped_read`.
* The name/kind guesses became explicit fallbacks, applied only when the word was not said:
  `engine_kind == mm3` is now an `elif` (`:1609-1610`); the ik2 rule is `not self.multi and not keepread_said`
  (`:1651`); the hy4 rule is `and not keepread_said` (`:1659`). Their cites were re-anchored to the new engine
  line numbers.
* `can_stop` / `can_pause` / `multi` parsing is untouched, and no engine gained a `pause` word: none of the
  three cuts an answer mid-way (the audit's Hy4 "PAUSE wire" item is a separate S gap, not done here).

**No behaviour changes for any engine built today** - the word and the old rule agree everywhere:

| shape | new engine's READY | flag before | flag now |
|---|---|---|---|
| saguaro-mm3 solo | `stop keepread` | True (kind) | True (word) |
| saguaro-mm3 `--parallel` | `stop multi=N keepread` | True (kind) | True (word) |
| saguaro-ik2 solo, keep on | `stop keepread` | True (kind + solo) | True (word) |
| saguaro-ik2 solo, keep off (`KEEP=0`, KV-streaming, KV-Q4, drafter without `DRAFT_SNAP`) | `stop` | True (kind + solo) | True (fallback) |
| saguaro-ik2 `--parallel` | `stop multi=N` | False | False |
| saguaro-hy4 | `stop keepread` | True (kind) | True (word) |

Version skew is safe in both directions: `keepread` has been parsed by the server since P124u, so a new engine
with an older server is read by its word; an older engine with this server is read by the fallback. A new
engine that ever turns its keep off says so by dropping the word, and the driver follows the word.

**Tests** (`serve/test_priority.py`, class `TheReadKeepDriver`): `test_the_engines_now_say_the_word_themselves`
(`:1266`) - the four READY shapes those engines print now give the flag from the word alone, and an ik2 saying
the word on its multi READY beats the solo-only rule; `test_the_three_engines_print_the_word_the_driver_reads`
(`:1287`) - pins each engine's READY `printf` (mm3 solo and multi, hy4, ik2's wordless multi and its gated solo
word) to what the driver parses. The pre-existing no-word cases (`:1249`, `:1259`, `:1331`) now read as the
older-binary fallback. The module docstring's `ik2_main.cu` / `hy4_main.cpp` cites were re-anchored.

**Docs**: `docs/INKLING2.md:160-164` spells the two READY lines as they are now.

## 2. Commits

1. `87b7f2fce` - mm3 / hy4 / ik2 print the word.
2. `d31ee1cf2` - serve reads the word, kind rules become the fallback.
3. `485798099` - tests + cite re-anchoring.
4. `c4f4443ed` - INKLING2.md.

`engines/qfn` and `engines/qfn/serve/server.py` were not touched, so `serve/qfn_engine.py` is unchanged and
`tools/saguaro/extract_qfn_engine.py` had nothing to re-extract.

## 3. Build (CUDA sm_75, new dir) and the HIP check

Fresh dir `scratch/build-g2-keepread-word`, CUDA 13.1 (`/usr/local/cuda/bin/nvcc`), host g++ 14.2:

```
cmake -S . -B scratch/build-g2-keepread-word -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DMAYA_BUILD_TESTS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -G Ninja
cmake --build scratch/build-g2-keepread-word --target maya-mm3  -j 10   # -> saguaro-mm3   8m57s  clean
cmake --build scratch/build-g2-keepread-word --target maya-hy4  -j 10   # -> saguaro-hy4  10m30s  clean
cmake --build scratch/build-g2-keepread-word --target saguaro-ik2 -j 10 # -> saguaro-ik2   5m55s  clean
```

No new warnings: only the pre-existing `#177-D` (unused `o`, `wmma_now`, `dot4_acc` in `mm3_exl3.cu`; `ffe` in
`hy4_model.cu:6968`; `Shards::num` and `g_apu` in `ik2_main.cu`) and `#3012-D` in `mm3_os.hpp:159`.

**HIP syntax check: not run here.** `tools/hip_syntax_check.py` needs ROCm's clang; this PC has none
(`/opt/rocm` absent, `SAGUARO_HIP_SYNTAX_ROCM` unset, and no clang / clang++ / hipcc anywhere). What was run:
`python tools/check_hip_compat.py` -> **PASS** ("every CUDA name and header the HIP build compiles has a
mapping, and no inline PTX", exit 0). The only HIP-compiled file touched is `src/ik2/ik2_main.cu`, and what it
adds is host-side only: `getenv` + `std::atoi` in `draft_snap_on()` and a `std::printf` format - no CUDA API,
no mapping needed. `python tools/test_hip_compat.py` skips the syntax check when `SAGUARO_HIP_SYNTAX_ROCM` is
unset, so it is no substitute.

## 4. What ran, one at a time, and its results

Python (venv `/opt/llm/saguaro/.venv/bin/python`):

| run | at | result |
|---|---|---|
| `python -m unittest serve.test_priority` | a065bb515 (baseline) | **Ran 80, OK**, 108 s |
| `python -m unittest serve.test_server` | a065bb515 (baseline) | **Ran 186, OK**, 53 s |
| `python -m unittest serve.test_priority.TheReadKeepDriver -v` | after steps 1-2 | **Ran 6, OK** (the fallback keeps the old cases green) |
| same, after the new tests | step 3 | **Ran 8, OK** |
| negative check of the pin | step 3 | the four source assertions are all False against `git show HEAD~2` of the three engine files - they fail without step 1 |
| `python -m unittest serve.test_server` | final tip | **Ran 186, OK**, 55 s |
| `python -m unittest serve.test_priority` | final tip | **Ran 82, OK**, 117 s (80 + the 2 new) |
| `python tools/check_hip_compat.py` | final tip | **PASS**, exit 0 |

Engine unit tests built in the sm_75 tree and run one at a time (the host-only ones - a card's tests were left
for the card):

| test | result |
|---|---|
| `hy4_plan_test` | `ok`, exit 0 |
| `hy4_populate_test` | `ok`, exit 0 |
| `hy4_ring_test` | `ok` (5461 resumes refused / 6139 taken), exit 0 |
| `mm3_slots_test` | `ok`, exit 0 |
| `mm3_sampler_test` | `candidates vs the whole row: 0 of 13107 distributions differ`, OK, exit 0 |
| `mm3_lane_plan_test` | passed, exit 0 |
| `ik2_cpu_test` | `this CPU's rows are avx ... all passed`, exit 0 |
| `mm3_lane_test` | **SIGILL, exit 132 - pre-existing here**, this PC is AVX1-only (Xeon E5-2660 v2: no AVX2/FMA/AVX-512); its three sources (`tests/mm3_lane_test.cpp`, `src/mm3/mm3_cpu.cpp`, `src/kernels/cpu/exl3_cpu.cpp`) are unchanged between a065bb515 and this tip, and none of the four commits touches them |

Not run: the GPU-required tests (`mm3_kv_test`, `mm3_kernels_test`, `mm3_link_test`, `mm3_exl3_test`,
`mm3_gguf_test`, `hy4_kernels_test`, `hy4_experts_test`, `ik2_kernels_test`, `ik2_off_test`), any server, any
model load - the plan forbids it, and no model is installed here.

## 5. What a card test must check

1. **The words on the wire** - start each engine (`--serve`) and read its READY: solo saguaro-mm3
   `READY <ctx> stop keepread`; `--parallel N` `READY <ctx> stop multi=N keepread`; saguaro-hy4
   `READY <ctx> stop keepread`; solo saguaro-ik2 `READY <ctx> stop keepread` with its keep on, and
   `READY <ctx> stop` (no word) with `SAGUARO_IK2_KEEP=0`, `--kv-streaming`, KV-Q4, or a drafter without
   `SAGUARO_IK2_DRAFT_SNAP`; `--parallel` ik2 with no word in any of those.
2. **The server's flag follows the word** - the Monitor/dashboard is silent about it, so read it from the
   behaviour below, or from `StrataEngine.info` / `keeps_stopped_read` in a live server log; a LOW long prompt
   read beside a short NORMAL one must step aside on all three engines (it must NOT on ik2 `--parallel`, and a
   wordless engine whose kind rule was removed would not either).
3. **The cut read really continues where the engine kept it** - the shape of
   `scratch/card-test-lost-read.sh` (written for a QFN config) per engine: one ~100K low prompt cut three times
   by a short normal request. Expect, for each cut, the engine's own reuse figure to be the position it reached
   and never 0: saguaro-mm3's next `PP`/`DONE` reused = the chunk it stopped at (solo and `--parallel`),
   saguaro-hy4's `PP reused` likewise, saguaro-ik2's `cached` = `read_pos` at the boundary, and its
   `--parallel` sibling's cut read re-read from 0 (that one is the drop, by design).
4. **The answers are the same as before** - the whole point is that nothing about the tokens changed: the same
   greedy question on each engine, with and without the cut, must match.
5. **Re-run for ik2 with its keep off** (`SAGUARO_IK2_KEEP=0` or KV-streaming): it still gets
   `keeps_stopped_read` from the fallback as it always did, so its cut read rolls back to the engine's last
   snapshot; if that rollback ever shows a lost read on a card, the fix is in the engine's keep, not in the
   word - see open question 2.

## 6. Open questions

1. **The fallback can outlive its usefulness.** mm3 and hy4 have no switch for their keep, so their `elif`
   / `and not keepread_said` rules cannot contradict the word; an `engine_kind=ik2` binary with its keep off
   prints no word and still gets the flag P125l's rule always gave it. Making the word fully authoritative for
   ik2 needs a way to tell a pre-word binary from a keep-off one (an INFO version or a `keepread=0` marker) -
   neither exists today, and adding one is a bigger wire change than this gap.
2. **Is the ik2 keep-off shape (keep_n 0: `SAGUARO_IK2_KEEP=0`, KV-streaming, KV-Q4, or a drafter without
   `SAGUARO_IK2_DRAFT_SNAP`) actually safe to cut?** The driver has given it `keeps_stopped_read` since P125l,
   while the engine's own branch at `ik2_main.cu:10941+` rolls back to the last snapshot at or below the prompt.
   A card run of item 5 above is what decides whether the fallback should be dropped for that shape.
3. **QFN still says only `stop`** (`engines/qfn/src/program/generate.cpp:13496`); its
   `keeps_stopped_read` is a class attribute of `QfnEngine` (`serve/server.py:10200-10212`), and the audit left
   it out because a QFN word could not be plain `keepread`: SOLO keeps a stopped read while a batch slot drops
   one (`Service._sliced` gates on `not engine.batch`). A word for that split (say `keepread=solo`) is a
   follow-up for the QFN tree, which this task did not touch.
4. **`mm3_lane_test` SIGILLs on this AVX1-only box** (`exit 132`; exl3_cpu.cpp's AVX2/AVX-512 lanes,
   `__attribute__((target(...)))`). It predates this task and belongs to the audit's "AVX1-only CPU rows" line,
   not to this gap - flagging it because it is the one red thing seen here.
5. **No card or CI HIP evidence**: the HIP syntax check needs ROCm's clang, which this PC has not; CI's
   `qfn-hip-compile` job is `workflow_dispatch` only, and it builds `engines/qfn`, never `src/ik2`. Someone
   with a ROCm install should run `python tools/hip_syntax_check.py src/ik2/ik2_main.cu`.
