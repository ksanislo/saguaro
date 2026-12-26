# DeepSeek-V4.1-Flash on the model host: report

Branch work in `/data/llm/saguaro-q1-ds4-host-143`, nothing pushed. No GPU was used and no engine was started.

## State

The code for load, prompt read and greedy decode on one card through the host is written over today's engine and
kernels. **It has never run on a card.** `saguaro-ds4` stays the default and its paths do not change: the new engine
option is off unless the host sets it.

- `docs/design/DS4-ON-HOST.md`: who does what, what the host lacks, the units left.
- `src/ds4/ds4_module_warm.cpp`: moved out of `ds4_main.cpp` unchanged, so the engine links without that main.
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

- `ds4_pack_test` (new): 1,458 checks, 0 failed. Sizes, layout, declaration, seven refusals, and the state through the
  host's Store: grown, parked, saved, loaded by a second store, every byte back.
- `ds4_spec_test`, `ds4_mem_route_test`, `ds4_describe`: pass. All four were built and run by hand with g++, not by
  ctest: the CPU build had not finished.
- `saguaro-model --plan --family ds4`: answers on gpu::fake cards for the made-up pack (24 GiB card, 1M context, 2
  chats: valid), and two cards are refused by name. Run through the host's own `host_main` with a small main; the ctest
  `ds4_host_plan` that does the same with `saguaro-model-fake` is registered but not run.
- CUDA (sm_75): `ds4_model.cu` and `ds4_runtime.cpp` compile, no warnings; the 17 engine symbols the family needs are
  all defined in `ds4_model.cu.o`. **`maya-ds4` and `saguaro-model` were not linked:** the kernel library was still
  building. A configure with `SAGUARO_HOST_DS4=ON` succeeds; that link is untried.
- HIP: `tools/hip_syntax_check.py`'s own steps over the changed files only (gfx1201): 7 of 7 compiles clean.

## Not proven

- Any answer, speed or memory figure on a card.
- That the engine never reads past the rows a region holds. The parts are sized to the rows it writes.
- The work-buffer estimate of 1.5 GiB in the plan is a guess until a card run prints the real figure.
- The engine sizes its experts from free VRAM, not from the plan's slots; the host may print "PAST THE PLAN".
- The host's plan does not count the experts' RAM copy.
- bind() does not yet apply the per-architecture defaults, the NUMA policy or the shipped expert profile that
  `ds4_main.cpp` does, so speed is not comparable until unit 1b.

## Card test (one card; needs a DeepSeek-V4.1 pack, none is on mangonel's disk today)

    cmake -S . -B build-host -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc \
          -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_DS4=ON
    cmake --build build-host --target maya-ds4 saguaro-model -j4
    python3 bench/ds4_host_check.py --old build-host/saguaro-ds4 --host build-host/saguaro-model \
          --pack <model>/maya-ds4 --ids prompt.ids --device 0 --n 128 --out <dir>

Layout: one T4 (arch 75) or one P40 (arch 61), `--parallel 2`, 32K context, no drafter. Run it with a prompt of about
300 ids, then one of about 9,000 (past the read chunk and the 4,096 positions of the engine's own scratch rows).
Clocks locked as for every measurement.

Pass rule: exit 0. Every host answer (alone, after another chat, next turn, two at once, after a restart) matches
`saguaro-ds4` for at least as many tokens as two `saguaro-ds4` runs match each other. Answers are not bit-equal from
run to run, because an expert's sums depend on where it runs. If the two old runs part early, compare KL against the
old-against-old spread instead. Also check in the host's log: no "PAST THE PLAN" beyond the expert cache, and no error.

## Next unit

1a: the card test above. Then 1b: move the start-up parts of `ds4_main.cpp` (arch defaults, NUMA policy, shipped
profile) into a file both programs call, and measure speed against `saguaro-ds4`. Then 2: experts give way.
