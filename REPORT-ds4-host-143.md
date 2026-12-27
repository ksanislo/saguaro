# DeepSeek-V4.1-Flash on the model host: report

Branch work in `/data/llm/saguaro-q1-ds4-host-143`, nothing pushed. No GPU was used and no engine was started.

## State

The code for load, prompt read and greedy decode on one card through the host is written over today's engine and
kernels. **It has never run on a card.** `saguaro-ds4` stays the default and its paths do not change: the new engine
option is off unless the host sets it.

- `docs/design/DS4-ON-HOST.md`: who does what, what the host lacks, the units left.
- `src/ds4/ds4_module_warm.cpp`: moved out of `ds4_main.cpp` unchanged, so the engine links without that main.
- `src/ds4/ds4_startup.{hpp,cpp}` (unit 1b): the per-architecture defaults, NUMA policy, cuBLAS setting, shipped expert
  profile and module reserve, moved out of `ds4_main.cpp` as they were. Both programs call them.
- `src/ds4/ds4_work_mem.hpp`: the bytes of the engine's own buffers, for the plan. `bind()` prints planned against loaded.
- `src/ds4/ds4_model.{hpp,cu}`: `Options::host_state`, `host_layout()`, `seq_attach()`, `seq_tail()`, `host_settle()`,
  `logits_row()`. A conversation's rings, compressed rows and index keys live in the host's regions. No kernel was
  copied and no K/V format changed.
- `models/ds4/ds4_pack.hpp`: sizes from `ds4.txt`, `tensors.txt` and `engram.bin`'s header; the state parts; one card's
  placement.
- `models/ds4/ds4_runtime.cpp`: `Ds4Model` (bind, prefill, decode of one token a row, stop flag, read chunk). bind()
  refuses if the engine's state layout differs from what the host was told.
- `saguaro-model` registers the family on every build. The engine is linked only with `-DSAGUARO_HOST_DS4=ON`
  (default OFF); without it bind() refuses by name.

Refused by name: more than one card, tensor parallelism, drafts, pictures, ERNIE-5.5.

## Checked (CPU only)

- ctest on the CPU build: 47 of 47 pass (every `ds4_*` test, with `ds4_host_plan`, and the five `host_*` / scheduler unit
  tests). `host_e2e_py` and `host_fake_cards_py` (the other families through the changed host, on fake cards) pass too.
- `ds4_pack_test` covers sizes, layout, declaration, the buffer sizes, the refusals by name, and the state through the
  host's Store: grown, parked, saved, loaded by a second store, every byte back.
- CUDA (sm_75), with `SAGUARO_HOST_DS4=ON`: **`saguaro-ds4` and `saguaro-model` both
  link**, the engine inside the second. Neither program was started.
- HIP: `tools/hip_syntax_check.py`'s own steps over the changed files only (gfx1201): clean, this round's files too. Nothing was linked for HIP.

## Not proven

- Any answer, speed or memory figure on a card.
- That the engine never reads past the rows a region holds. The parts are sized to the rows it writes.
- The buffer sizes in the plan against a real load. They are a second copy of the engine's lists, checked by reading; the
  load line will say. cuBLAS's workspace and the kernels' code are not in them.
- The caps of this round (experts within the plan's slots, the longest chunk) and `give_way` / `take_back` in a running host:
  compiled and linked, their arithmetic tested, never run with the engine.
- The RAM kept for parked conversations now leaves out the experts (`cache_rest_in_ram`, a shared-file change only DS4
  turns on). That line runs only with a real card, so it is compiled, not run. The plan counts every expert at the
  largest one's size: 174 GB for GSQ-RCO's 149 GB, so it errs on the safe side.
- The start-up defaults through `bind()`: compiled, not run. `CUDA_MODULE_LOADING` set there comes too late on the host
  (only `DS4_MODULE_WARM` and `DS4_READ_HELP` want it, both off).

## The packs on mangonel (listings and headers read only)

The first report said there was none; that was wrong. Four V4.1-Flash GGUF packs lie in `/data/llm/models/`:
`DeepSeek-V4.1-Flash-1017-GSQ-RCO` (weights ~155 GB, Engram 111 GB) and the larger Maya-S-IQ2_XXS, UD-IQ2_XXS and UD-Q2_K_XL.
**Use GSQ-RCO with its `pack-maya`:** the smallest, served in production before, no drafter in it.

Its `ds4.txt` names `/opt/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO` as the weights' folder, which no longer exists.
Before the test that path needs a link to the ZFS folder (slow load), or the weights copied to the NVMe with the Engram
file linked (204 GB free, the whole model is 266 GB). Nothing was linked or copied.

The plan on those real headers with a fake card, 2 chats, 1M context: valid on 16 GB (must 6.56 GiB, state 1.80 GiB, 813 of
15,360 experts on the card at load) and on 24 GB (1,611 experts). The engine's own buffers are 1,122 MiB of it. (After the
review's fixes: the same 813 on 16 GB; with a card of 24,400 MiB 1,595 experts.) Eight chats at 1M no longer pass on 16 GB:
the prompt rows did not fit and the plan did not say so; it now names seven, or a context of 1,016,562.

## Card test (one card)

    cmake -S . -B build-host -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
          -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_DS4=ON
    cmake --build build-host --target maya-ds4 saguaro-model -j4
    python3 bench/ds4_host_check.py --old build-host/saguaro-ds4 --host build-host/saguaro-model \
          --pack /data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya --ids prompt.ids --device 0 --n 128 --out <dir>

Layout: one T4 (arch 75) or one P40 (arch 61), `--parallel 2`, 32K context, no drafter. Run it with a prompt of about
300 ids, then one of about 9,000 (past the read chunk and the 4,096 positions of the engine's own scratch rows).
Clocks locked as for every measurement.

Pass rule: exit 0. Every host answer (alone, after another chat, next turn, two at once, after a restart) matches
`saguaro-ds4` for at least as many tokens as two `saguaro-ds4` runs match each other. Answers are not bit-equal from
run to run, because an expert's sums depend on where it runs. If the two old runs part early, compare KL against the
old-against-old spread instead. Also check in the host's log: no "PAST THE PLAN" beyond the expert cache, and no error.

Also read the `[ds4] planned / loaded` line: "MORE than planned" means `ds4_work_mem.hpp` misses a buffer.

## The review's faults (REPORT-ds4-host-review-143.md)

1. **Chunk rows of GGUF packs: right, fixed.** The plan now applies the engine's own rule (rows lie in expert slots only when the
   room for experts holds them twice), else books them: 1.8 GiB for 8K tokens. It was wrong only on a nearly full card. The
   engine takes no longer chunk than the planned one, else it could choose 3.5 or 7.1 GiB of rows the plan never saw.
   The cost: on a card near the limit a shorter chunk than `saguaro-ds4` would take, so slower long reads there.
2. **The reserve from `devices[0]`: not a fault.** Checked by reading: `card_facts` keeps `--devices`' order, the planner fills
   `devices[d]` from `facts.devices[d]` without a sort, and DS4 serves `cfg.devices[0]`; a second card is refused before.
3. **Experts sized from free VRAM: right, fixed.** `Options::host_cache_bytes` holds them within the plan's slots; unset (the
   old program) nothing changes. The engine still keeps the whole context free, so it holds fewer than the plan's figure at
   the load; that difference is what `give_way` now hands to the growing chats.
4. **Buffers not booked: partly right, fixed.** The expert groups' buffers and two counters were missing: 3 KiB. The opt-in ones
   (`DS4_DECODE_TRIM`, `DS4_HC_FUSE`) are counted too, 0.15 MiB. `mstage` was booked already: `multi_work_bytes`' first term.
5. **Host RAM not booked: right, and more than it says.** Added: the third set of a chunk's rows, the staging and request
   buffers, 256 MiB of Engram cache, and the 400 MB pinned stage beside the prompt ring, which the review did not name.
6. **Experts do not give way: not done, planned** (`docs/design/DS4-ON-HOST.md`, "Unit 2"). It is not a wrapper: today's take code
   refuses on one GGUF card (its recent slots, on by default, lie in the part that would give), so it needs a change there and a
   second placement when a card can not give. Nothing waits for it: the chats' whole context is kept free. It is
   worth 170 experts more at the load with 2 chats at 1M, 678 with 8 on 24 GB.

Tests: `ds4_pack_test` (1,482 checks). For each of 1, 3, 4 and 5 I took the fix out in a copy, and the test failed. For 3 it tests
the rule, not that the engine calls it: that needs a card. All 47 CPU tests pass, and `host_e2e_py` and `host_fake_cards_py`. `saguaro-ds4` and
`saguaro-model` link (CUDA, sm_75). HIP syntax of the changed files is clean.

### What the merge must know (saguaro-q1-ports-merge-144)

- It has my branch up to 9f2092becb; this round's commits are on top. A trial merge with its 71767c574c conflicts in two places
  only: `src/ds4/ds4_model.hpp` (new `Options` fields on both sides: keep all) and `ds4_pack_test.cpp` (its line on
  `expert_ram_bytes` replaces mine on `cache_rest_in_ram`; the new checks below it stay).
- Its one booking of the experts' RAM is what this port needs; nothing more is asked for there. `host_bytes` stays without experts.
- `host_bytes` counts as pinned memory. The Engram cache (256 MiB) is not pinned; a line for plain RAM would be exact. It
  matters only on ROCm, where pinned memory has a limit.
- The plan counts every expert at the largest one's size: 174 GB for GSQ-RCO's 149. A total beside slots x size would give
  the parked chats up to 25 GB more. Not urgent: it errs on the safe side.

## Next unit

1a: the card test above, with speed against `saguaro-ds4`. Then 2, the plan above.
