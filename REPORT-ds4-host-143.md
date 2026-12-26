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
- The engine sizes its experts from free VRAM, not from the plan's slots; the host may print "PAST THE PLAN".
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
15,360 experts on the card at load) and on 24 GB (1,611 experts). The engine's own buffers are 1,122 MiB of it.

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

## Next unit

1a: the card test above, with speed against `saguaro-ds4`. Then 2: experts give way (the plan already says some do at the
full context; today the engine keeps that room free from the start instead).
