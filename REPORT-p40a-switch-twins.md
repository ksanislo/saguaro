# P40a - QFN on the Tesla P40 (sm_61): the bit-exact switches got sm_61 twins + a P40 sweep script (Saguaro 1.2.5)

Branch `saguaro/q1-p40a-switch-twins`, plan `PLAN-p40a-switch-twins.md`, audit `ref/REPORT-a2-p40-qfn-audit.md`.
Everything added here is **OFF by default**: a P40 (or any other card) runs exactly the code it ran before until a
measurement says otherwise, and `nv_default_env()`'s new sm_61 entry is empty. No server was started and no GPU work
was run here: the GPU-side changes are compile-only verified (this box also has no CUDA 12.x - see step 6).

## 1. What changed, step by step

**Step 1 - audit item 4: `SAGUARO_ATTN_V3` on cc 6.x (opt-in env only).**
`engines/qfn/src/kernels/cuda/qsa_decode_attn.cu:438-461` (`attn_v3_on()`, the gate the audit names). Its
`SAGUARO_ATTN_V3` environment path is now the explicit way onto `attn_chunk_q8_v3_kernel` below Turing: the comment
spells out that `=1` takes the kernel on any CUDA card, the pre-sm_75 ones included (there it replaces PR #540's
`attn_chunk_kernel_pre75`, which is bit for bit `attn_chunk_kernel`'s exactly as the v3 kernel is), and that there is
deliberately **no sm_61 default** - the sweep decides. `=1` also prints one line, `saguaro attn-v3: int8 decode
attention on the v3 kernel (SAGUARO_ATTN_V3=1)`, so a sweep can read from the engine log that the switch took effect
on that card (the same pattern as `saguaro q8 sm60:`). No sm_61 arch default was added, per the plan's "opt-in env
only". Honest note: the environment already overrode the gate on every arch before this change (`if (env >= 0) return
env == 1;`), so audit item 4's "has no sm_61 twin" is about the missing default/documentation, not about a switch that
was ignored - see the open questions.

**Step 2 - audit item 6: the greedy row argmax on `major == 6`.**
`engines/qfn/src/kernels/cuda/verify_kernels.cu:981-1005` (`argmax_rows_wanted()`): a new block for `major == 6`
honours **`SAGUARO_ARGMAX_ROWS_SM61=1`**, mirroring `SAGUARO_ARGMAX_ROWS_SM70` for `major == 7` - a separate switch
per generation, named after the card it is measured on, and honoured for the whole major family (6.x here, 7.x there).
A generalised `SAGUARO_ARGMAX_ROWS_SM6X`/`..._SMALL`-style switch was considered and rejected: the house convention is
one named opt-in per measured card, and the plan asked for the SM70 pattern. Bit-exact by construction (the
multi-block row argmax is the one-block pick's same sums), so the sweep's identity gate decides. The opt-in prints
`saguaro argmax-rows-sm61: ...` once, like `saguaro attn-v3:` does, and the sweep fails an on-arm run whose log lacks
the line, so a typo'd switch cannot come back as a quiet off==on row. The stale comment in
`engines/qfn/src/core/verify.cpp:2443` now says "sm_7x / sm_6x opt-in".

**Step 3 - audit item 7: `SAGUARO_SM75_Q8ROWS1`'s row mapping on Pascal.**
`engines/qfn/src/kernels/cuda/native_mmvq.cu:1276-1305`: `sm61_q8rows1_env()` reads **`SAGUARO_SM61_Q8ROWS1=1`** and
`dev_class()` puts `major == 6` in class 2 with it, i.e. sm_86's rule (one row per block at `n_out >= 2048`, every row
keeping its own partials and reduction - the same bits). The comment records the **overlap** the audit asks about:
the setup writes `SAGUARO_Q8_SM60=1` for all-sm_6x PCs, and with it every eligible Q8_0 matrix gets packed planes and
runs `q8sm60::kernel`, which never reaches this mapping - so the twin only bites where the GGUF-layout exact kernels
run (`SAGUARO_Q8_SM60=0`, or a shape the packed path declines), and the two must be benched together. The opt-in prints
`saguaro q8rows1 sm61: ...` once (the same once-per-process idiom), and the sweep fails an on-arm run that never sees
it - including the case this overlap creates, an on arm whose matrices all went to the packed kernel.

**Step 4 - audit item 1 scaffolding: the sm_61 defaults table.**
`engines/qfn/src/core/nv_defaults.cpp`: an `else if (mj == 6 && mn == 1)` branch in `nv_default_env()`, **empty**
(`t = {}`), with its own off switch `SAGUARO_SM61_DEFAULTS=0` and a comment listing the candidates the sweep measures
and the rule for joining (faster on a P40 AND identical tokens; `SAGUARO_PATTN_SM60` via `qsa_pattn_parity`;
`SAGUARO_GDN_CHUNK` never, it changes bits). `apply_nv_defaults()`'s start-up line gained the sm_61 arch name and off
switch name (it never prints while the table is empty). `include/strata/core/nv_defaults.hpp` documents the new
switch. `src/core/nv_defaults_test.cpp` covers: the 6.1 table is empty (unset, `=0` and `=1` alike), `=0` does not
touch sm_60's table, and sm_60 keeps its own members.

**Step 5 - the sweep: `tools/card_tests/p40_sweep.sh` (new, 532 lines, house style: a test copy of the config, own
port/session/log dirs, `health.sh` readiness).** Per switch: `PAIRS` (5) pairs of fresh servers, order rotated by pair
*and* switch index, a `NOISE` arm (unset against unset) for the noise floor, and per run one model load, a warm-up,
then decode tok/s at 0 / 8K / 30K context plus the 8K prompt read - read from the engine's own summary line
(`prompt N tokens = ... read in X ms (P tok/s), M generated in Y ms (D tok/s)`, matched per request by log offset so
a figure can never shift by one request) - and three fixed greedy prompts whose text is hashed: the **identity gate**,
compared on-arm against off-arm for every pair. The table prints switch, delta % per column, the noise floor and
`identical yes/no` (`parity: qsa_pattn_parity` for `SAGUARO_PATTN_SM60`, `KL: tools/qfn/kl.py` for
`SAGUARO_GDN_CHUNK`, which the sweep runs the parity target for when `QFN_BUILD=<dir>` names a build that has it),
plus the absolute means per arm. The default switch list is the plan's: the seven sm_60 members, `SAGUARO_QSA_ROWS`,
`SAGUARO_ATTN_V3`, `SAGUARO_ARGMAX_ROWS_SM61`, `SAGUARO_SM61_Q8ROWS1`, `SAGUARO_PATTN_SM60`, `SAGUARO_GDN_CHUNK=1/2`.
Card choice: the config's own `gpu` only (the server passes it as `CUDA_VISIBLE_DEVICES` with
`CUDA_DEVICE_ORDER=PCI_BUS_ID`); a config naming two cards is refused, and so is a card `nvidia-smi` does not call a
P40 (`ALLOW_OTHER_GPU=1` for another sm_6x box) - a second GPU is never selected. Production comes first: the box's
llama-swap `/running` (`SWAP_URL`, default `http://127.0.0.1:8080`) is checked before the sweep **and before every
run**, so a job that starts mid-night stops it at once; an unreachable endpoint, a non-JSON answer or a model with
requests in flight all refuse, and a model merely *loaded* refuses too (a second engine on the card would evict it;
`IDLE_OK=1` overrides, `SWAP_URL=` skips with a loud note). The in-flight counts are read from **exact** field names
(`busy_check`'s `ACTIVE` set, scanned through nested model descriptors too), so a config limit like `max_queue_size`
is never mistaken for work and a row of an unrecognised shape still lands in the refusing arm - `--check-only` once
against the live llama-swap pins the real `/running` schema before the first window. Other knobs: `--only`, `--pairs`, `CONTEXTS`, `DECODE`,
`--dry-run` (the plan and a wall estimate), `--report-only`, `--check-only`, `FRESH=1`, and `TABLE=1` to keep a future
filled sm_61 table as the baseline (drop-one style) instead of forcing `SAGUARO_SM61_DEFAULTS=0`; runs land in
`runs.jsonl` and a run already in it is skipped, so an interrupted sweep resumes.

**Step 6 (docs, while the builds ran).** `docs/SETTINGS.md` gained a "Pascal (Tesla P40 / P100 ...)" tuning-switch
table - `SAGUARO_SM61_DEFAULTS`, `SAGUARO_ATTN_V3`, `SAGUARO_ARGMAX_ROWS_SM61`, `SAGUARO_SM61_Q8ROWS1` - pointing at
the sweep and at the pre-Turing build's family in `docs/DIVERGENCE.md`; the DIVERGENCE Pascal entry (item 14) now
names the empty sm_61 table, the sweep and the three twins.

## 2. Files

Changed: `engines/qfn/src/kernels/cuda/qsa_decode_attn.cu`, `engines/qfn/src/kernels/cuda/verify_kernels.cu`,
`engines/qfn/src/kernels/cuda/native_mmvq.cu`, `engines/qfn/src/core/verify.cpp` (comment),
`engines/qfn/src/core/nv_defaults.cpp`, `engines/qfn/include/strata/core/nv_defaults.hpp`,
`engines/qfn/src/core/nv_defaults_test.cpp`, `docs/SETTINGS.md`, `docs/DIVERGENCE.md`.
New: `tools/card_tests/p40_sweep.sh`.
Builds and sweep output live under `scratch/` (gitignored): `scratch/build-p40a-sm75/`,
`scratch/build-p40a-sm60exp/`, `scratch/build-p40a-sm61/` and their `.cmake.log` / `.build.log`.

Commits, one per step (`git log 7ff578d52..HEAD`): twin 1 (attn v3), twin 2 (argmax rows), twin 3 (Q8ROWS1),
twin 4 (nv_defaults + test), twin 5 (p40_sweep.sh), docs, and this report.

## 3. Tests and builds run, and their results

* **`nv_defaults_test`** (the module the plan names), from the sm_75 build, one module at a time:
  `ctest --test-dir scratch/build-p40a-sm75 -R '^nv_defaults_test$'` → `Test #132: nv_defaults_test ... Passed`,
  `100% tests passed, 0 tests failed out of 1`; run directly it prints `nv_defaults_test: OK`. (It was also compiled
  and run standalone with `g++ -std=c++17 -Iengines/qfn/include` before the CMake build existed: `OK`.)
* **QFN for CUDA sm_75**: `tools/qfn/build.sh scratch/build-p40a-sm75` with `QFN_TARGETS="strata strata_kq
  strata_kq_tab nv_defaults_test"` → `QFN BUILD OK` (`saguaro-qfn`, `libstrata_kq.so`, `libstrata_kq_tab.so`). This is
  the real build of the changed files: `verify_kernels.cu`, `qsa_decode_attn.cu`, `native_mmvq.cu` and
  `nv_defaults.cpp` all compiled. No warning points at a changed line - the file/line warnings
  (`native_mmvq.cu(1258)` x147, `verify_kernels.cu(273)`, `verify_kernels.cu(1407)`) are the pre-existing ones.
* **QFN for CUDA sm_61**: **cannot be built on this box.** The only toolkit installed is CUDA 13.1 (`/usr/local/cuda*`
  has no 12.x), and CUDA 13 dropped sm_60/sm_70, exactly as `engines/qfn/CMakeLists.txt:245-284` and the audit's
  section 3 say. With the audit's supported combination (`-DSTRATA_EXPERIMENTAL_SM60=ON
  -DCMAKE_CUDA_ARCHITECTURES=61`) CMake's compiler test fails in `scratch/build-p40a-sm61.cmake.log`:
  `nvcc fatal : Unsupported gpu architecture 'compute_61'`.
* **Closest available proxy for the sm_61 build**: a second configure with the *experimental pre-Turing* switch on
  (`-DSTRATA_EXPERIMENTAL_SM60=ON`, arch 75 - `STRATA_EXPERIMENTAL_SM60=1` verified on the command lines in
  `scratch/build-p40a-sm60exp/compile_commands.json`) built the four changed translation units clean
  (`native_mmvq.cu.o`, `qsa_decode_attn.cu.o`, `verify_kernels.cu.o`, `nv_defaults.cpp.o`; `ninja: no work to do`,
  rc 0). The twins are host-side compute-capability gates plus pre-existing SIMT/dp4a kernels - nothing arch-specific
  was added - so the remaining risk is the code generator for `sm_61`, which only a CUDA 12.x box can settle.
* **Sweep script, checked without a card** (all of it local to `scratch/`): `bash -n` clean; `--dry-run` prints
  `switches: 14 + NOISE   pairs: 5   runs: 150` with a ~25 h wall estimate; `--report-only` on a synthetic
  `runs.jsonl` produces the table (correct deltas, `yes 3/3` / `no 2/3` identity columns, the noise column, the
  `parity` and `KL` rows); the llama-swap gate against a fake `/running` answered all six cases correctly (requests
  in flight → refuse, loaded-idle → refuse, loaded-idle with `IDLE_OK=1` → pass, nothing loaded → pass, nested model
  descriptor with a `processing` list → refuse, non-JSON → refuse, unreachable → refuse, `SWAP_URL=` → skip with the
  note); the per-arm config writer was exercised on a synthetic config (on arm sets the switch and keeps the base env,
  off arm removes it, `NOISE` touches neither, `api_key` dropped, own session dir/log/port, `idle_unload_s` 0,
  `SAGUARO_SM61_DEFAULTS=0` unless `TABLE=1`); the engine summary-line regex was checked against real
   `saguaro serve: prompt ... (tok/s), ... (tok/s)` lines, including the cancelled `12288 of 98179 read` shape, and it
   correctly refuses a truncated line - and the *indices* `measure()` takes from it are now checked against the format
   string at `engines/qfn/src/program/generate.cpp:24842-24847` too (8 capture groups: read tok/s is `g[4]`, decode
   tok/s is `g[7]`; the first check only verified that the pattern *matched*, and the indices it fed were wrong).
* Nothing else was run: no server, no model, no GPU work, and no other test module.

## 4. Open questions

1. **The sm_61 build still has to be made on a CUDA 12.x box** (this one only has 13.1). The command, mirroring
   `tools/qfn/build.sh`: `cmake -S engines/qfn -B <new dir> -G Ninja -DCMAKE_BUILD_TYPE=Release
   -DCMAKE_CUDA_COMPILER=<cuda-12.x>/bin/nvcc -DSTRATA_EXPERIMENTAL_SM60=ON -DCMAKE_CUDA_ARCHITECTURES=61
   -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ISA_FLOOR=avx -DSTRATA_BUILD_TESTS=ON -DSTRATA_GGML_DIR=<llama.cpp pin 3cf03257f>`
   then `ninja strata strata_kq strata_kq_tab nv_defaults_test`.
2. **Audit item 4 was already environment-honoured.** `SAGUARO_ATTN_V3=1` selected the v3 kernel on any CUDA card
   before this change; the gap was the missing documentation and the missing "the twin is available on 6.x" statement
   (and there is still no sm_61 *default*, which is what the plan asked to keep). If the intent was instead to make
   the P40 take the v3 kernel by default, that is a measurement decision for the sweep, not a code change - say the
   word and it becomes an `mj == 6 && mn == 1` table member once the sweep shows it faster and identical.
3. **Two naming/scope choices to confirm**: `SAGUARO_ARGMAX_ROWS_SM61` and `SAGUARO_SM61_Q8ROWS1` are named for the
   card that will measure them but honoured for all of `major == 6` (so a P100 takes them too, exactly as
   `SAGUARO_ARGMAX_ROWS_SM70` covers every 7.x). Narrowing them to `minor == 1` is a two-line change if the manager
   prefers the name to be literal.
4. **The sweep's default is a full night or two**: ~150 runs at the estimate (the load plus the 30K read per run) is
   ~25 h. It resumes from `runs.jsonl`, and `--only` / `PAIRS=` / `CONTEXTS=` / `DECODE=` scope it - worth agreeing
   which subset goes into the first window.
5. **`SAGUARO_Q8_SM60=0` is not in the default sweep list** (the plan's list does not name it), yet
   `SAGUARO_SM61_Q8ROWS1` is a no-op against the packed kernel the setup writes for all-sm_6x PCs. Add
   `SAGUARO_Q8_SM60=0` (or run the 2x2) in the same window, otherwise that row of the table measures nothing.
6. **The busy gate is stricter than the plan's literal wording**: it also refuses while a model is merely *loaded* in
   llama-swap (a second engine on the card would evict it), with `IDLE_OK=1` as the escape. Confirm that is the wanted
   default for Paul's box.
7. **`STRATA_SM60_PERF`** (the sm_60 table's off switch, `nv_defaults.cpp:53`) is the one legacy `STRATA_`-prefixed
   setting name in this file; the new sm_61 switch follows the `SAGUARO_` house rule instead. A rename with an alias
   is a separate, user-visible change and was left alone here.
8. **The `NOISE` arm measures the sweep's own floor, not the machine's** - a neighbour's job on the box between the
   arms shows up in a switch's delta, not in the noise column. If Paul's P40 shares the box, run the sweep with the
   production model unloaded (`--check-only` says whether it is).
