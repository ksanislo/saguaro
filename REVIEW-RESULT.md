# REVIEW-RESULT-qe5-deltanet-conv-fuse

**MERGE-WITH-NITS** - no blocking finding. The diff `ee4a813bb..HEAD` (5 commits: `bc5e631b4` step 1 survey,
`3013b9ce2` step 2 kernel+test, `5b33ed4a9` step 3 wiring+GPU check, `fa1c23184` step 4 SETTINGS row,
`61ef557db` report) audited file by file against PLAN-qe5-deltanet-conv-fuse.md and
REPORT-qe5-deltanet-conv-fuse.md. Every CPU-only claim in the report was re-run here and matched (including
the 230313/1e6 silu sensitivity figure and the 178-source pre-75 scan); the two GPU-bound items (the
`fusions_parity` bitwise checks and the card A/Bs) were compiled, not run, and are listed for the manager
below. Findings are nits/observations only - the shipped (default-OFF) behaviour is unchanged and the fused
path's bitwise construction verifies by inspection against the untouched reference kernels.

## What was re-run here (CPU only, one at a time, no GPU anywhere)

| run | result |
|---|---|
| `gdn_conv_fuse_test` standalone (`g++ -std=c++20 -O2 -Wall -Wextra -I engines/qfn/include`) | OK, exit 0; dc 2/3/4/5 x 8 steps x 512 channels bitwise identical (output AND slid state), tap order + slide direction pinned, silu sensitivity **230313/1e6** - the report's exact figure |
| the CMake-registered binary (`scratch/build-qe5/gdn_conv_fuse_test`, the coder's build) | OK, exit 0, same output - the report's "run twice" reproduced |
| `python3 tools/test_settings_doc.py` | 5 tests OK |
| `python3 tools/check_hip_compat.py` | rc 0 (covers the new `.cu`/`.cuh`/`.hpp`: every CUDA name the HIP build compiles has a mapping, no inline PTX, no `void*` arithmetic) |
| `python3 tools/check_pre75.py` | rc 0 over **178** CUDA sources - the report's count |
| `nvcc 13.1 -arch=sm_75 -O2 -Xcompiler -Wall -Xcompiler -Wextra` on `gdn_conv_fuse.cu` | clean, exit 0, zero warnings |
| `nvcc 13.1 -arch=sm_75 -O2 -Xcompiler -Wall` on `fusions_parity.cu` | clean, exit 0 (compile only - running it is the manager's) |
| `g++ -fsyntax-only -std=c++20` on `layer.cpp` (with `engines/qfn/include` + CUDA includes) | clean, exit 0 |

The full sm_75 build and the seven pre-existing `strata_mmq`/cublas link failures were NOT re-run (long);
the report discloses both, the diff touches no `strata_mmq`/cublas input (verified against the diff's file
list), and the coder's build artifacts are present under `scratch/build-qe5`.

## Checklist (the brief's items, with file:line)

- **Correctness - the fusion itself.** The kernel (`engines/qfn/src/kernels/cuda/gdn_conv_fuse.cu:61-96`)
  runs one warp per output channel through the SAME row functions the standalone GEMVs use
  (`engines/qfn/include/strata/kernels/s_rowdev.cuh:52-135` `row_s_q8`, `:141-174` `row_s2_q8` - both
  pre-existing, untouched by the diff), and lane 0 applies the conv step + SiLU
  (`gdn_conv_fuse.cu:90-95`). The two epilogue expressions are verbatim copies of the references:
  `gdn_conv_dev.cuh:32-39` `gdn_conv_tap` vs `gdn.cu:99-111` `gdn_conv_kernel` (same `acc += st[i]*w[i]`
  order, same `x*w[dc-1]` last tap, same slide), `gdn_conv_dev.cuh:45-48` `silu_f32` vs
  `elementwise.cu:72-80` `silu_kernel` (double then cast). The S2 side: the fused kernel calls
  `row_s2_q8` at `threads_per_row=32` (`gdn_conv_fuse.cu:69`), the engine's TPR everywhere
  (`layer.cpp:117`), matching `s2_gemv_q8_kernel`'s own loop/tree (`s2_gemv_q8.cu:33-73`). The dispatch
  matches `gemv_quantized` exactly: `form.act_kind == 1 ? Q8_K : Q8_0` image
  (`gdn_conv_fuse.cu:139`) vs `w.wants_q8k()` (`layer.cpp:222`), and `wants_q8k()` IS `act_kind == 1`
  (`weights.hpp:84`), copied through by `sform_of` (`layer.cpp:80`). The decline conditions match the
  standalone launchers' own requirements (`s_gemv.cu:549-563` `q8k_form_ok`, `:607-618`, `:647-667`):
  power-of-two group, group % 16, `n_in` % 256 (Q8_K) / % 32 (Q8_0), S2's fixed attributes
  (`gdn_conv_fuse.cu:125-134` vs `layer.cpp:213-216`). `d_conv < 2` declines rather than reproducing the
  standalone kernel's latent `st[-1]` read (`gdn_conv_fuse.cu:104-107`; the standalone is untouched, as the
  house pattern requires). No race: the conv state is per-channel and each channel `o` has exactly one
  owning warp (`gdn_conv_fuse.cu:64`), the epilogue is lane 0 only (`:90`), the early return for
  `o >= n_out` is warp-uniform, and the kernel has no `__syncthreads` (only `row_s2_q8`'s per-warp
  `__syncwarp`, with each warp owning `s2p[warp][32]`, `gdn_conv_fuse.cu:62,69-70`). Float store/load is
  lossless, so the register-value conv is what the three-kernel pipeline computed from memory - the
  `s_gemv_pair.cu` argument, unchanged.
- **Compile-flag identity (part of the bitwise claim).** `gdn.cu` (`CMakeLists.txt:496`), `elementwise.cu`
  (`:498`), `s_gemv.cu`/`s2_gemv.cu`/`s_gemv_pair.cu` (`:482-484`) and the new `gdn_conv_fuse.cu` (`:485`)
  are all in `strata_kernels` with the same flags; the only per-source overrides are `--use_fast_math` on
  the `native_*` files (`CMakeLists.txt:640-658`, none of them here) and `-ffp-contract=off` on
  `elementwise.cu`/`quantize_act.cu` for HIP (`:663-664`). The silu expression has no contractible mul+add
  pair (`1.0 + exp(-v)` then a divide), so the off-list difference cannot move its bits; the conv's
  `acc += st[i]*w[i]` contracts identically in `gdn.cu` and `gdn_conv_fuse.cu` because both compile with
  the same default. `check_hip_compat` rc 0 covers the HIP name mappings.
- **Feature OFF unchanged.** `conv_fused` short-circuits on `gdn_conv_fuse()` (`gdn_conv_fuse.hpp:20-26`,
  magic-static `getenv`, opt-in `1` only) before the entry is ever called
  (`layer.cpp:308-312`), so with the setting off: `gemv_quantized` runs in step 9 exactly as before
  (`layer.cpp:313-316`) and step 3's `else if (!conv_fused)` runs the old `gdn_conv_step` + DtoD copy +
  `silu_inplace` sequence (`layer.cpp:323-331`) - the same GPU work, same order, same stream. The one
  moved computation, `fused_pre` (`layer.cpp:301-302`, now evaluated inside step 9's block), reads only
  globals and a relaxed atomic load (`native_gdn.cu:96` `native_gdn_enabled()`) - no side effects, so the
  reorder cannot change behaviour. The only added host work when OFF is one getenv read and two branches.
  Nothing else in the diff is on the OFF path.
- **Scope - what the fusion does NOT touch.** The decline conditions keep `fused_pre`, `native_gdn` and
  native-weight paths on their own kernels (`layer.cpp:308`); `b.qkv`/`b.conv_out` are read nowhere outside
  the step 2-3 region (repo-wide grep: `prefill.cpp`'s `m.qkv` and `ple_parity.cpp`'s `conv_out` are
  different structs), and `b.h` is the only buffer the next stage reads (`layer.cpp:333-348`). The
  batch/verify window path has its own conv kernels and never calls `gdn_layer`
  (`verify.cpp:1582-1594,2818`; `gdn_conv_step`'s only callers are `gdn.cu`, `gdn_parity.cpp` and
  `layer.cpp:327`), and `SAGUARO_FUSE_CONVAB` is untouched. The standalone kernels are unmodified and
  remain the reference.
- **Locks, threads, stdout.** No locks added or acquired. The one start-up line
  (`saguaro gdn-conv-fuse:`, `gdn_conv_fuse.cu:154-160`) is a C++11 magic static - thread-safe, printed
  exactly once even though batch-slot threads and the main context both reach `gdn_layer` - and goes to
  stderr, the `attn-v3` pattern (`qsa_decode_attn.cu:487`). No stdout interleaving introduced. The line
  prints only after validation succeeds and before the launch, so "took effect" is accurate (a failed
  launch is fatal, `gdn_conv_fuse.cu:165-176`, as every launcher here treats it).
- **Generated files.** `serve/qfn_engine.py` and `serve/server.py` are absent from the diff - nothing to
  re-extract, nothing hand-edited. The setting reaches the engine through the server's env inheritance
  (`serve/qfn_engine.py:4161-4174`, `child_env` starts from `dict(os.environ)` plus the config's `"env"`
  block), the same route as the other engine-read switches (`SAGUARO_ATTN_V3` etc. carry no server code).
- **Tests that really exercise the change.** The CPU test pins the shared expressions the epilogue calls
  (`gdn_conv_fuse_test.cpp:87-95`: the transcribed standalone sequence - conv over all channels THEN silu -
  vs `silu_f32(gdn_conv_tap(...))` per channel, memcmp on output AND slid state, 8 sliding steps, dc 2-5),
  plus tap order and slide direction WITHOUT the transcription (`:105-120`, a two-step hand-computed case)
  and the double-precision silu's non-vacuity (`:125-137`, fails on zero differences). It does not and
  cannot exercise the launch/warp mechanics - that is `fusions_parity`'s `check_gdn_conv_fuse`
  (`fusions_parity.cu:467-532`, four side kinds x three steps, memcmp on output AND slid conv state,
  `launched` required, the unfused side dispatched the way `gemv_quantized` dispatches it
  (`:516-519`); registered at `:550-553`) - a GPU run, left to the manager. The S2 side pins `row_s2_q8`
  against `s2_gemv_q8` for the first time: `gemv_dispatch` refuses code_bits 2
  (`fusions_parity.cu:398-401`), so nothing else in the file exercised the copy - the report's claim
  verified. The bench block (`:344-388`) measures fused-vs-legacy at the decode shapes (C=10240).
- **SETTINGS.md.** The row (`docs/SETTINGS.md:2263`) is in the Qwen3.8-Flash-Next table (section at
  `:2192`), off by default, with the survey's idea 6 and its T4 figure (the measurement note the plan
  asked for), the bitwise claim, both tests, the legacy-path-only scope, the start-up line's name and the
  manager's card A/B as what turns a card on. The Qwen4 section needs no copy of it: it states every row of
  the Flash-Next table "applies as it is" (`:2500-2501`). Not added to `test_settings_doc`'s
  `ENGINE_CHECKED` - that list is the R3 audit's curated one and qe7's two split-K settings are not on it
  either (precedent followed; `tools/test_settings_doc.py:46-102`).
- **SURVEY.md.** Byte-identical to the survey's own commit `68d33f147` (`REPORT-k5-qengine-survey.md`,
  verified with `cmp`); the plan's source path being outside the worktree, read back out of this repo's
  history - the qe1/qe2/qe3/qe7 pattern. Idea 6 (`SURVEY.md:222-241`) describes exactly what was built
  (conv inside the in-projection at decode, one launch less per DeltaNet layer, accumulation order kept);
  no QEngine code was copied (the fusion is re-stated from this tree's kernels), so no MIT notice travels.
- **Paths and secrets.** No code or doc in the diff reads or writes a path outside the repo and no secret
  appears. The `/data/llm/...` mentions are SURVEY.md's own prose (the history copy, byte-identical) and
  the report's prose. `scratch/` is gitignored; the worktree is clean.
- **Plan requirements.** New behaviour behind a `SAGUARO_*` setting, off by default with the measurement
  note left for the manager ✓; SETTINGS.md row ✓; CPU unit tests ✓; CUDA + HIP (the kernel is
  CUDA-shaped source in `strata_kernels`, `check_hip_compat` rc 0; the real HIP build is the manager's) ✓;
  sm_75 build at `nice -n 19`, no GPU runs ✓ (as claimed; my compiles back the warning-free claim);
  exact-or-bitwise-check ✓ (bitwise by construction + the two checks above); no attribution lines ✓ (all
  five commits carry no trailers); commit per step ✓ (each commit stages only its own files).

## Findings by severity

**BLOCKER / MEDIUM / LOW: none.** The fused path's numerics, the OFF path, the scope guards and the
test coverage all verify against the code.

**NIT 1 - the entry's decline paths are exercised by no test.** `gdn_qkv_conv_silu`'s validation
(`gdn_conv_fuse.cu:103-152`) is in a `.cu`, so the CPU test cannot call it, and `check_gdn_conv_fuse`
only exercises the four ACCEPT paths (`fusions_parity.cu:525` requires `launched`). A false-decline bug
would silently cost the fusion (correct output, no speedup); a missed decline would need a malformed form
that load-time validation already refuses (`sform_of`/`plane_ptrs`, `layer.cpp:80,279`). The start-up
line doubles as the canary: the manager's A/B checks the engine log carries `saguaro gdn-conv-fuse:` when
`=1`, and its absence would show a blanket decline. No production shape declines (n_embd 2560, C 10240,
dc 4, groups 64/32, both activation images produced at `layer.cpp:283-296`). Worth a follow-up only if
the fusion ever goes on.

**NIT 2 - the start-up line prints before the launch** (`gdn_conv_fuse.cu:154-164`), so a line in the log
technically precedes proof the launch succeeded; a launch failure is fatal (`:165-169`) so the line is
never observed without the fusion having taken effect. Same shape as `attn-v3` (`qsa_decode_attn.cu:487`).
Cosmetic.

**OBSERVATION 1 - the report's build claims were not re-run end to end.** The full sm_75 build (112 MB
`saguaro-qfn`, 285 pre-existing warnings) and the seven `strata_mmq`/cublas link failures are taken on
the report's disclosure; the diff touches none of those inputs (file list verified), the coder's build
tree is present under `scratch/build-qe5`, and qe7 documented the same vendored-link situation on this
host. The manager's build will confirm.

**OBSERVATION 2 - the n4 A/B reading caveat is real and disclosed.** `--spec` routes draft verification
through the window path's own conv (`verify.cpp`), so with the fusion on, an n4 step's savings cover only
the one-token-step portion; the report says so (`REPORT:99-101,163-164`) and the SETTINGS row scopes the
fusion to the legacy path. A window-path conv fusion is a legitimate follow-up candidate if the n4 A/B
shows the window dominates.

## The manager's GPU list (nothing GPU was run here)

1. `fusions_parity` on T4 (sm_75), P40 (sm_61, pre-75 build) and the RX 9070 XT (HIP build): the four new
   `gdn_qkv_conv_silu (...)` lines and every existing line must print "bitwise identical", exit 0.
2. `fusions_parity --bench`: the new `gdn qkv in-proj + conv + silu  (C=10240)` line - the fused-vs-legacy
   timing for the on/off decision.
3. Engine A/B, solo, T4 + P40: step time `SAGUARO_GDN_CONV_FUSE=0` vs `=1`; the greedy-token identity gate
   (bitwise construction predicts identical tokens); the engine log must carry `saguaro gdn-conv-fuse:`
   when `=1` and nothing when `=0`.
4. Engine A/B, n4: same, read with the window-path split above (Observation 2).
5. RX 9070 XT: `tools/hip_syntax_check.py`, then the build, `fusions_parity` and the A/B.
6. The untouched references (`gdn_parity`, `elementwise_parity`, `s_gemv_parity`, `s_gemv_q8k_parity`,
   `s2_gemv_q8_parity`) should stay green.
7. The full sm_75 build and the seven pre-existing `strata_mmq`/cublas link failures (Observation 1).

## Note on this file

`REVIEW-RESULT.md` is excluded by the shared `.git/info/exclude` (line 42); per this run's instruction
("Write ./REVIEW-RESULT.md only; do not edit or commit anything else") it is written, not committed -
the past reviews that committed it were told the review task asks for the commit (house way: force-add
past the exclude). The worktree is otherwise untouched: no code edited, nothing committed, all temp files
under `scratch/`.