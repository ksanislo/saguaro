# L0 - Ling-3.2-air's engine builds in this tree (Saguaro 1.2.6, before L1-L3)

Branch `saguaro/q1-l0-ling-build`, cut from the U84b round-3 HEAD (`8ef6252c1`, REVIEW-RESULT
MERGE-WITH-NITS), where the five `saguaro-ling` targets were `EXCLUDE_FROM_ALL` and the setup
refused the model everywhere (`saguaro.py`'s `LING_PORT_PENDING`). Plan: `PLAN-l0-ling-build.md`.

Four commits, in the order they landed: `59e31f6b3` (step 1, the port), `2fec98f86` (step 2, the
gate), `5b9a713f0` (step 1b, the port revised by the tree's own GPU test), `660293f4f` (step 3, the
offer). Net diff: 12 files, +203/-65.

## Step 1 / 1b - the port: `saguaro-ling` compiles and links at sm_75

**What the build said at the base** (`cmake -S . -B scratch/l0-cfg -G Ninja -DCMAKE_BUILD_TYPE=Release
-DMAYA_ENABLE_CUDA=ON -DMAYA_ENABLE_HIP=OFF -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON
-DCMAKE_CUDA_COMPILER=<nvcc 13.1>`, then `ninja -k 0 saguaro-ling`, log `scratch/l0-ling-baseline.log`):
101 of 102 steps, two objects failed - `ling_parity.cpp` (`src/ds4/ds4_gguf_cpu.hpp:13/23/52/55/65/69`:
redefinition of `kMxCpuMaxN`, `IqCpu`, `MxTier`, `mx_act_bytes`, `mx_quant`, `mx_rows_tier`'s default
argument) and `ling_model.cu` (`namespace "maya::ds4::gguf::iq" has no member "mv_heads"` at :2127,
:2142, :4108, :4130) - exactly U84b's two recorded items.

**What the tree actually holds.** The two copies of the ds4 module diverge in both directions, and
neither one is what upstream's ling was written against:

| file | `v1.1.84:src/ds4/…` | this tree's `src/ds4/…` | this tree's `src/hy4/ds4/…` |
| --- | --- | --- | --- |
| `ds4_iq.cu` | `mv_heads` 39, `MAYA_LING_SWIGLU` 2 | `mv_heads` 0, hooks 2 | `mv_heads` 39, hooks 0 |
| `ds4_iq_cpu.cpp` | `iq_cpu_q4x_*` 13, hooks 4 | `iq_cpu_q4x_*` 0, hooks 3 | `iq_cpu_q4x_*` 13, hooks 0 |
| `ds4_gguf_cpu.hpp` | the `iq_cpu_q4x_*` block | without it | with it |
| `split_gu()` | `a.tu != 0 && a.tu != a.tg` (:2274) | same (:1859) | `a.act == kActOai && …` (:2068) |

**A third break was waiting behind the two named ones.** `src/hy4/hy4_lane.cpp` - in the link since
U84b step 2 - calls `iqc::iq_cpu_q4x_ok / _row_bytes / _convert / _gate_up / _down`
(`:490/491/501/754/780`) and `iq_cpu_row_hint` (`:483`), which only `src/hy4/ds4` declares and
defines: with the flat `src/ds4` sources the target could never have linked, whatever happened to
the two compile errors.

**What landed** (all of it in `CMakeLists.txt`'s `saguaro-ling` block and `src/ling/`, none of it in
`src/ds4`):

- The GPU module is this tree's `src/ds4/ds4_iq.cu` (and `ds4_lt.cu`, `ds4_lane_parity.cpp`), the CPU
  lane is `src/hy4/ds4/ds4_iq_cpu.cpp` + `ds4_gguf_cpu.cpp` - the copy with the `iq_cpu_q4x_*` rows.
  That split is what `ling_mixed_gu_test` forced; see "step 1b" below.
- `src/ling/ds4_iq.cuh` and `src/ling/ds4_gguf_cpu.hpp` (new): the engine's own folder, which its
  quoted includes find first, routes each name to the copy whose definitions it links -
  `ds4_iq.cuh` is `../ds4/ds4_iq.cuh` plus the `mv_heads` declaration, `ds4_gguf_cpu.hpp` is
  `../hy4/ds4/ds4_gguf_cpu.hpp`, the one header both `ling_parity.cpp` (by its plain include) and
  `hy4_lane.hpp:15` (by its folder) now read, which is U84b's second port item. `src/ds4/ds4_iq.cu`,
  compiled in the same target, keeps finding its own header (own folder first), so nothing in the
  DeepSeek engine's build moves.
- `src/ling/ling_ds4_compat.cu` (new): `maya::ds4::gguf::iq::mv_heads`, which `src/ds4` does not
  carry, built on the symbol it does - `mv()` takes an array of jobs and launches them `kMaxJobs`
  (8) at a time, and `mv_heads` is documented as "H jobs alike but for their offsets … each row's
  sums as mv's" (`v1.1.84:src/ds4/ds4_iq.cuh:166`), so the adapter hands `mv()` the H offset jobs:
  the same kernels, the same bits, one launch per 8 heads instead of the heads kernel's one.
  (Round 1's review: that sentence described the intent, not what landed - the adapter advanced each
  head's `y` in bytes while the kernel and every caller count float elements, so heads 1..H-1 wrote
  over the heads before them; fixed, and given the tests it should have landed with, in the fix
  round - see "Review round 1" at the end. Nothing here claimed those bits had been *measured*: no
  call of `mv_heads` ran anywhere, which is open question 5.)
- `src/hy4/ds4/ds4_iq_cpu.cpp` +53 lines: the four `MAYA_LING_SWIGLU` regions of
  `v1.1.84:src/ds4/ds4_iq_cpu.cpp` (:1828 `gu_rows_post_clamp`, :1879 the gate/up epilogue, :1894 the
  split-rows path, :1980 the q4x epilogue). Ling hands the CPU lane a **negative** limit
  (`ling_model.cu:1450` `l.cex.limit = -clamp_exp`, :1928/:1964 into `par::cpu_experts_parity`, and
  `hy4::cpu_experts` → `iq_cpu_gate_up` / `iq_cpu_q4x_gate_up` for the formats the parity lane does
  not cover), which without the hooks silently means "no clamp" instead of the post-SiLU clamp.
  `src/hy4/ds4/ds4_par_exp.h` (the device side) already carried its hook: the two copies are the
  same file.

**DeepSeek's kernels are byte-for-byte what they were.** `git diff 8ef6252c1 HEAD -- src/ds4` is
empty - `src/ds4` does not appear in the branch's diff at all, so `saguaro-ds4` and `saguaro-mm3`
compile the same sources they did at the base. The one file of `src/hy4/ds4` that changed grew by
53 guarded lines and lost none, and **every added line is byte-equal to a line of
`git show v1.1.84:src/ds4/ds4_iq_cpu.cpp`** - the check is `git diff -U0` against that blob
(`scratch/` script, also `scratch/splice_ling_hooks.py`, which inserts the regions straight from
`git show`, so no line was retyped). `MAYA_LING_SWIGLU` is a `saguaro-ling`-only define, and with
the engines' own recorded flags (`ninja -t commands`) the file preprocesses - `-E`, line markers and
blank lines dropped - to the same 136,807 non-blank lines at `8ef6252c1` and now, for **both**
`saguaro-hy4`'s (`c++ -E … -DMAYA_DS4_IQ_ONLY -DDS4_IQ_MIN_FORMS …`) and `saguaro-ik2`'s
(same, plus `-DSAGUARO_IK2_PASCAL=1`) compile of it: those two engines' objects are the same code.

**Step 1b - the tree's own test overruled step 1.** Step 1 had moved the *whole* ds4 module to
`src/hy4/ds4` (that copy has `mv_heads`, the q4x lane and the flat header's collision gone in one
move), and both named compile breaks went away; `ling_mixed_gu_test` - "ds4_iq.cu built as maya-ling
builds it", gate and up of different types, which is what a Maya-M / Maya-L layer is - then failed
**45 of its cases** (`scratch/l0-mixed-gu.log`: rel err 2.0 = g and u exchanged, and inf / nan on the
`lim 0` rows). The reason is in the table above: that copy's `split_gu()` only splits for `kActOai`
(:2068) and it has no `act_split()` at all (its EPI-3 epilogues call `act_out<EPI>`, upstream's call
`act_split(…, a.act, …)`), while `ling_model.cu:2254` sets `a.act = iq::kActSwiglu` and
`ling_model.cu:2252` `a.tu = l.tu_arg()` (`ling_model.hpp:268-269`). So a Ling layer of two types
never took the two passes on that copy: gate and up read with one type. The GPU half went back to
`src/ds4/ds4_iq.cu`, whose `split_gu` is upstream's (any act) and which already carries the two
clamp regions - and step 1's hooks in its `ds4_iq.cu` were reverted, so `src/hy4/ds4` now differs
from the base by the CPU file alone. `ling_mixed_gu_test` reads
`../src/ds4/ds4_iq.cuh` by relative path, so it needed no change; `tests/ling_gu_clamp_test.cpp` and
its CMake entry follow the CPU lane to `src/hy4/ds4` (its comment already named
`iq_cpu_q4x_gate_up`, a function the flat copy does not have).

**The build now** (`scratch/l0-ling-build2.log`, `scratch/l0-engine-saguaro-ling.log`): 15 objects,
`Linking CXX executable saguaro-ling`, rc=0, and the binary prints its usage (`maya-ling --gguf
MODEL.gguf …` - the engine's own upstream text, as U84b decision 1 left it).

## Step 2 - the gate: `EXCLUDE_FROM_ALL` dropped

All five targets (`saguaro-ling`, `ling_kernels_test`, `ling_mixed_gu_test`, `ling_unit_test`,
`ling_gu_clamp_test`) build, so all five lost `EXCLUDE_FROM_ALL`, which is upstream's shape
(`v1.1.84:CMakeLists.txt:1268/1277/1290/1908`: none of them excluded). Nothing is left excluded, so
the note that U84b step 3 wrote now says what is owed instead of what fails - the HIP path of
`src/ling` - and the block header names the ds4 copy the engine really builds.

Checked both ways: `cmake -S . -B scratch/l0-cfg` over the edited file rc=0 and `ninja -t query all`
lists all five (the same list `hy4_experts_test` / `hy4_kernels_test` are in); a plain
`cmake -S . -B scratch/l0-cfg-default` (no CUDA, no HIP - the CPU-only configure the round-3 review
re-ran) is rc=0 too and its `all` holds **no** ling target, because tests are off there by default.
(Round 1's review: the reason is that, not the GPU condition - put `-DMAYA_BUILD_TESTS=ON` on that
same CPU-only x86 configure and `make help` lists `ling_gu_clamp_test`, which sits behind
`MAYA_NATIVE_EXPERTS` (`CMakeLists.txt:1615/1620`), `MAYA_BUILD_TESTS` (`:1720`) and `MAYA_CPU_X86`
(`:1728`) and never behind a GPU condition, and ctest runs it - a CPU-only test, green. What the GPU
condition does keep out of a CPU-only `all` are the others - `saguaro-ling`, `ling_kernels_test`,
`ling_mixed_gu_test` behind the engine's own gate (`:1150`), and `ling_unit_test` plus the fix
round's `ling_mv_heads_test` behind the whole `if(MAYA_ENABLE_CUDA OR MAYA_ENABLE_HIP)` they sit in
(`:377`; that one needs no card to *run*, only a GPU-configured build to exist in, which is how it
was run here). So a CPU-only PC builds one ling-named test with tests on and
none with them off: `ling_gu_clamp_test`, which is CPU-only, green, and at the base was
`EXCLUDE_FROM_ALL` - step 2 dropping that is what put it in a CPU-only plan.)

## Step 3 - the offer: lifted for what builds, kept where nothing was compiled

`saguaro.py`'s `LING_PORT_PENDING` is gone. `family_unavailable("ling", …)` now answers None for CUDA
and keeps one arm, `backend == "hip"`, with a new line `LING_HIP_PENDING`: the engine builds and is
in the default build, but `src/ling`'s HIP compile has never been run anywhere and the check for it
(`tools/hip_syntax_check.py`, gfx1100 / gfx1201) needs ROCm's clang. Verified on this HEAD:

```
family_unavailable("ling", None)   -> None (offered)      ("cuda") -> None (offered)
family_unavailable("ling", "hip")  -> "Ling-3.2-air's engine (saguaro-ling) has not been built for AMD yet - …"
family_unavailable("ling", "metal")-> the NO_ENGINE Metal line (unchanged, by the existing comprehension)
```

`check_pc`'s ling arm stays (it reads that function), with a hint that names the check owed instead
of `FIX-REPORT-u84b.md`; `--model`'s help and `ling_about()` say NVIDIA yes / AMD owed.
`serve/model_pull.py` lost its `if ling.LING_PORT_PENDING: continue`, so the Models page and
`/api/pull` list the three sizes at their `download.json` sizes again (36.9 / 46.0 / 59.2), gated by
`ling_published()` alone - see the open questions for what that means on an AMD PC.

`tools/test_setup_ling.py`: `Picker.rows()` takes a backend; the row test asserts the NVIDIA shape
(mark `"new"`, `LING_HIP_PENDING` not in the words, and - what round 2 took away - a Ling config of
before the default again); the old "a pick is refused" test became the AMD one (row marked with the
reason, a pick of it fails with `LING_HIP_PENDING` / `NOT_HERE`).

`README.md`'s row, `docs/MODELS.md` (the TOC line, the note over the section, the sizes table's
"runs on" cell) and `docs/AMD_SAGUARO.md` (its what-runs-on-AMD row, the table the code comment asks
to keep in step with `NO_ENGINE`, and the section's note) now say: builds and installable on NVIDIA
Linux and Windows; not offered on AMD until the HIP check lands.

## The HIP syntax check: not run here, and what it will need

`tools/hip_syntax_check.py` could not be run from inside this worktree, for two reasons and one gap:

1. `--rocm` wants a ROCm copy with `llvm/bin/clang++` (the tool's own message, asked for a folder
   that is not there: `FileNotFoundError: …/llvm/bin/clang++ not found`). Nothing like it is inside
   the worktree, and the operator's rules for this run forbid reading outside it, so the toolchain
   the plan names could not be used.
2. Its `--ggml` default, `third_party/llama.cpp`, does not exist in this tree either
   (`third_party/` holds `beellama.cpp`, `exllamav3`, `ggml`, `wheels`), and `check()` raises
   `FileNotFoundError` for that before it compiles anything.
3. Even with both in hand the tool cannot check the engine today: `variants("src/ling/…")` returns
   `[[]]` - no defines, no include dirs, so `src/ling/ling_kernels.cu` would not find
   `hy4_kernels.cuh`, and `sources()` scans `src/**/*.cu` only, so the CPU lane with the new hooks
   (`src/hy4/ds4/ds4_iq_cpu.cpp`) is never syntax-checked at all.

What the owed run looks like, on a PC with the ROCm copy and the llama.cpp checkout: add a
`src/ling/` arm to `variants()` mirroring the target (`MIN_FORMS` + `["-DMAYA_LING_SWIGLU"]` +
`inc("src/ling", "src/hy4", "src/ds4", "src/mm3", "src/kernels/cuda")`), and pass the CPU-lane files
by name, then `python tools/hip_syntax_check.py --rocm <toolchain> --ggml <llama.cpp> --arch gfx1100
src/ling/*.cu src/hy4/ds4/ds4_iq_cpu.cpp` and the same for `gfx1201`. Until that is green the AMD
offer stays held (step 3), which is the honest state rather than a promise.

## Verification (one module at a time; builds only through CMake)

**Every engine, this sm_75 CUDA configuration** - each `ninja -C scratch/l0-cfg <target>`, rc=0, no
`error:` in any log:

| target | binary | log |
| --- | --- | --- |
| `maya` | `saguaro-glm` | `scratch/l0-engine-maya.log` (36 builds, 5 links) |
| `maya-ds4` | `saguaro-ds4` | `scratch/l0-engine-maya-ds4.log` |
| `maya-mm3` | `saguaro-mm3` | `scratch/l0-engine-maya-mm3.log` |
| `maya-hy4` | `saguaro-hy4` | `scratch/l0-engine-maya-hy4.log` (rebuilds `src/hy4/ds4/ds4_iq.cu` and `ds4_iq_cpu.cpp` after the hooks: links) |
| `saguaro-ik2` | `saguaro-ik2` | `scratch/l0-engine-saguaro-ik2.log` (links the same nested CPU lane) |
| `saguaro-ling` | `saguaro-ling` | `scratch/l0-engine-saguaro-ling.log` |

**The tree's Ling tests** - this box turned out to have NVIDIA devices (`/dev/nvidia0..2`), so the
two GPU tests ran rather than being skipped; no model files (37 GB+) were downloaded, so nothing
end-to-end:

- `scratch/l0-cfg/ling_unit_test` - `ALL ling_unit_test PASSED`, rc=0.
- `scratch/l0-cfg/ling_gu_clamp_test` - `480 cases (0 types not run), 0 results differ from
  ggml-cpu's dot - OK` - the negative-limit clamp in the CPU lane the engine now links.
- `scratch/l0-cfg/ling_kernels_test` - `ALL ling_kernels_test PASSED`, rc=0.
- `scratch/l0-cfg/ling_mixed_gu_test` - `PASS (0 failures)`, rc=0 (45 failures before step 1b).

**Two of the DS4 host tests beside them** (the CPU lanes the two ds4 copies are made of; both build
against `src/ds4` itself, which this branch does not touch, so they are the "nothing else broke"
half): `scratch/l0-cfg/ds4_iq1_rows_test` - `36 cases, 0 results differ from ggml-cpu's dot - OK`
under both settings the CMake entry runs it with (`DS4_IQ1_PDEP=0` and `=1`), and
`scratch/l0-cfg/ds4_mx_rows_test` - `74392 values compared, 0 differ (18117 NaN = NaN)`. rc=0 each.

**The Python modules the wiring belongs to**: `tools.test_setup_ling` 33 OK (1 Windows-only skip),
`tools.test_docs_new_engines` 7 OK, `tools.test_maya_quants` 26 OK (1 env skip),
`tools.test_ling_fit` 12 OK, `tools.test_maya_refresh_targets` 3 OK, `serve.test_server` 197 OK.
`py_compile` clean over `saguaro.py`, `serve/model_pull.py`, `tools/test_setup_ling.py`.

**Standing checks**: `tools/saguaro/extract_qfn_engine.py` reproduces `serve/qfn_engine.py`
byte-identical (153 definitions; the tree stayed clean - nothing under `engines/` or `serve/` was
touched there by this branch). `tools/check_hip_compat.py` - "every CUDA name and header the HIP
build compiles has a mapping, and no inline PTX", rc=0 (it scans the new `src/ling/ling_ds4_compat.cu`
too). `tools/saguaro/rename_upstream.py --check` still reports one file,
`serve/test_read_rate_true.py`, which is not a file this branch touched - a pre-existing condition
of this base (a later commit elsewhere, `4f670cdd4`, puts that quote in `EXC_TEXT`; it is not in
this history).

**Nothing outside the worktree was read or written**; every build directory, log and scratch script
is under `scratch/` (ignored). `saguaro.py:814`'s "three items" comment and `FIX-REPORT-u84b.md`
were left as the round-3 review has them: they are that round's record, and the CMake note no longer
points a reader at them for the port.

## Open questions

1. **`mv_heads` is the slow shape here.** The adapter costs a launch per 8 heads where upstream has
   one `mv_heads_kernel` launch (plus its `mv_heads_reg_kernel` / `mv_heads_rows_kernel` short-row
   forms, which is where Hy4's k_b/v_b decode time went down). It needs a card measurement on a Ling
   GGUF before anyone can say what it costs; taking upstream's kernel family into `src/ling` (or
   landing it in `src/ds4` as its own commit) is the follow-up. That "the same bits" is now something
   a card can check rather than something this report asserts: `ling_mv_heads_parity_test` (the fix
   round) compares it against the hand-built jobs.
2. **The Models page now lists the three Ling sizes on every PC**, because `catalog()` has no
   backend notion of its own (it reads NVIDIA cards through `this_pc()`); on an AMD PC the setup
   still refuses in step 1, before anything is downloaded. If the manager wants the page silent
   there too, the one line goes back with an AMD test - and it needs the same detection as
   `machine_gpus("hip")`.
3. **The AMD (HIP) build is unverified**, in the new `src/ling` adapter and routing headers as much
   as in `src/ling` itself: `hip_compat` has to cover `cudaStream_t` in the adapter (the scan says
   the names all map, but nothing has compiled it). The run to do is the one in that section; until
   it is green `LING_HIP_PENDING` is what an AMD PC is told.
4. **`tools/ling_fit.py`'s refusals still say `maya-ling`** (:298, :310, :313, :315, :326, :333) -
   round 3's nit, which the lifted gate makes reachable on NVIDIA (a pre-Volta card, a CPU without
   AVX2, Windows + AMD). Six strings to rename to `saguaro-ling` if the manager wants them to match
   the file the setup builds - though the engine's own usage line still prints `maya-ling`, so a
   reader may prefer them kept as the engine's name. *Landed in the fix round: the six refusals and
   that function's own doc line say `saguaro-ling` now; the module header and its planner comments
   keep the engine's name, which is what it prints.*
5. **No end-to-end Ling run** (no GGUF on this box): what is proven is the build, the engine's own
   kernel / clamp / mixed-type tests, the setup's offer and its config plumbing under test - not a
   served answer. The first real card run is a manager step with a card and 37 GB free; the fix
   round's `ling_mv_heads_parity_test` is the smaller card run that comes first (no GGUF, a minute),
   and `ling_kernels_test` / `ling_mixed_gu_test` / `ling_gu_clamp_test` are the ones to re-run there.
6. Unchanged from round 3 and untouched here: `serve/server.py`'s ling hunks still have no direct
   test of their own, and `serve/models.py:214`'s `model_file_of` reads `--gguf`/`-m` where
   `trained_context_of` reads `--model`.

## Review round 1 - the blocker, the nits, and what a card still owes

`REVIEW-RESULT.md` (round 1) said FIX-FIRST on one finding: the adapter's `y` heads. Its five nits are
the report's wrong reason, the missing test, the duplicated batch size, the `maya-ling` naming and the
Models page listing Ling on AMD. Four commits carry the changes, in order (the records of this round - this
section, `FIX-REPORT.md`, and `a294208df`'s line-number corrections - follow them):

1. `fa69b2d32` - **the blocker**: `mv_heads` advanced each head's `y` by `y_stride` **bytes** while
   the heads kernel (`v1.1.84:src/ds4/ds4_iq.cu:1554`, this tree's `src/hy4/ds4/ds4_iq.cu:1360`),
   hy4's hand-built jobs (`src/hy4/hy4_model.cu:5556`, two lines under the `mv_heads` call it is kept
   bit-equal to at `:5543`) and every Ling call site (`src/ling/ling_model.cu:2126/2140/4107/4129`)
   count it in **float elements**: heads 1..H-1 wrote on top of the heads before them, so the MLA
   k_b / v_b every decode token reads was garbage from the second head on, with no crash and nothing
   in the tree looking at the symbol. The offsets moved to `src/ling/ling_mv_heads.hpp` (which says
   the units per member and why), the `.cu` fills a job from them member by member, and the comments
   that read "the strides in bytes" - this report's "the same kernels, the same bits" included - are
   corrected above.
   It landed with the tests the review asked for. **`tests/ling_mv_heads_test.cpp`** (new CMake target
   `ling_mv_heads_test`, no GPU) holds the offsets to the four call shapes in `ling_model.cu` and two
   padded ones: every member's byte distance per head, head `h + 1`'s `y` exactly `y_stride` floats
   past head `h`'s, and a marking pass that fails on two heads writing a float, on a head writing
   outside the buffer the call sizes, and on output floats never written - `ALL ling_mv_heads_test
   PASSED`, and **30,193 failures** with the byte form put back into the header, so it is the check
   and not a tautology. **`tests/ling_mv_heads_parity_test.cu`** (new target
   `ling_mv_heads_parity_test`, needs a card) bit-compares `mv_heads` against the hand-built jobs over
   a poison buffer: 36 cases - Q8_0 / Q4_K / IQ4_XS, H 1, 2, 8, 9, 17, 65 (across `mv()`'s `kMaxJobs`
   and past the 64 jobs a call it takes at most), ncol 1 and 4, 0 and 3 floats of slack - and reports
   a stride bug as heads piled on head 0 plus a tail left poisoned. Built here rc=0; **not run**,
   which is open question 5's card.
2. `b57e75b84` - **nit 3**: `kHeadBatch = 8`, a private copy of `src/ds4`'s `kMaxJobs`, is gone; the
   loop chunks at what `mv()` accepts a call (its own 64, `src/ds4/ds4_iq.cu:2572-2573`) and lets
   `mv()` split into `kMaxJobs` launches inside it, as the hand-built form does
   (`src/hy4/hy4_model.cu:5560`). Nothing here can drift out of step with `src/ds4` now, and a
   32-head k_b is one call instead of four.
3. `beb83cd09` - **nit 4**: the six `tools/ling_fit.py` refusals the lifted gate makes reachable say
   `saguaro-ling` (open question 4).
4. `43f96b011` - the "five CMake targets" in two docs, `saguaro.py`'s AMD comment and the CMake block
   are seven, and the CMake note names the two tests and which one needs a card.

**Nit 1** (the wrong reason) is fixed in the step-2 paragraph above. Checked rather than argued:
`cmake -S . -B scratch/l0-cfg-default -DMAYA_BUILD_TESTS=ON` rc=0, `cmake --build ... --target help`
lists `ling_gu_clamp_test` (CMakeLists.txt:1743, under `MAYA_NATIVE_EXPERTS` `:1615/1620`,
`MAYA_BUILD_TESTS` `:1720`, `MAYA_CPU_X86` `:1728` - no GPU condition), and `ctest -N` lists it; the
directory was configured back with tests off, as it was found. It is CPU-only and green here either
way: `480 cases (0 types not run), 0 results differ from ggml-cpu's dot - OK`. **Nit 2** (no
test exercises `mv_heads`) is what finding 1's two tests are.

**Nit 5, not changed**: the Models page still lists the three Ling sizes on an AMD PC. Silencing it
needs `catalog()` to learn what backend this PC has - it reads NVIDIA cards through `this_pc()` and
has no `machine_gpus("hip")` notion of its own - plus a test for the AMD row that no other catalog
test exercises, which is not a nit-sized edit; the setup still refuses in step 1 before any download
(`saguaro.py:8995-8996`), so what is wrong there is a list, not an action. Open question 2 stands as
the manager's call.

**Rebuilt and re-run here, one module at a time, nothing on a card** (`scratch/r5-*`): six engines
`maya`, `maya-ds4`, `maya-mm3`, `maya-hy4`, `saguaro-ik2`, `saguaro-ling` rc=0 with no `error:` in any
log, and `ling_unit_test` `ALL PASSED`, `ling_gu_clamp_test` `480 cases ... 0 results differ`,
`ling_mv_heads_test` `ALL PASSED` (also green through `ctest -R`), `ds4_iq1_rows_test` `36 cases, 0
differ` under `DS4_IQ1_PDEP=0` and `=1`, `ds4_mx_rows_test` `74392 values compared, 0 differ`,
`tools.test_setup_ling` 33 OK (1 skip), `tools.test_docs_new_engines` 7 OK, `tools.test_ling_fit` 12
OK; `tools/saguaro/extract_qfn_engine.py` reproduces `serve/qfn_engine.py` byte-identical (153
definitions, tree clean after), `tools/check_hip_compat.py` rc=0 over `src/` including the new
`src/ling/ling_mv_heads.hpp` (`*.hpp` is in its `SOURCES`).

**Owed to a card** (built here, deliberately not run - the cards serve other work):
`ling_mv_heads_parity_test` (new, minutes, no GGUF), `ling_kernels_test`, `ling_mixed_gu_test` -
and the end-to-end Ling run of open question 5. The HIP syntax check of `src/ling` (including the new
adapter and header) is owed exactly as the section above says.
