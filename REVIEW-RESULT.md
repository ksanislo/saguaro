# REVIEW-RESULT - nc-mtp-second-file (local agent, read-only review)

VERDICT: MERGE-WITH-NITS

Reviewed `git diff ee9447029a128f6f9f5acbea49f060f9ca440049..HEAD` (5 commits: dfc5fa3ae seat + reader,
519e85148 bind / describe / --mtp, 147c8382e fixtures, 69a12d184 test, fb5491fb7 report; 12 files, +548/-30)
against PLAN-nc-mtp-second-file.md and REPORT-nc-mtp-second-file.md. Every runnable check re-run first-hand,
CPU-only, no GPU binary, no engine, no nvidia-smi (the owed card list stands below).

## Findings by severity

### MEDIUM
None.

### LOW

- **L1** `models/nemochonk/model/nc_spec.hpp:130-134` + `models/nemochonk/loader/gguf_loader.hpp:892-966`:
  the two-file `describe()` merges the second file's tensor types into `L.tensor_types` (so the mtp must-group's
  bytes are computed from the real types) but labels the group with the main pack's dense quant
  (`describe_loaded`'s `dq`, nc_spec.hpp:96-100), and neither `load_mtp` nor `bind` checks that the second
  file's quant matches the main pack's. A second file carrying a different-but-supported quant (e.g. main pack
  Q8_0 + MTP file BF16) would bind and declare with the main pack's quant label. Out of this plan's scope - the
  fixture pins the assumed shape and the report's open question 1 discloses the assumption - but the manager
  should know when the release's real `mtp-*.gguf` lands: a quant-equality check in `load_mtp` (or a declared
  mismatch refusal) would close it.

### NIT

- **N1** `models/nemochonk/tests/model_mtp_split_test.cpp:210`: no newline after the final `}` (the diff's
  `\ No newline at end of file`).
- **N2** `REPORT-nc-mtp-second-file.md:61-62`: the report says the CUDA build's "only warnings are pre-existing,
  in files this plan does not touch (src/core/weights.cpp, src/kernels/cuda/glm_ffn.cu / glm_fast.cu)". The
  enumeration is narrower than reality: the coder's own full log (`scratch/build-cuda-full.log`, 171 warning
  lines) and my fresh build both warn in ~12 src/ files (weights.cpp, glm_fast_path.cu, glm_ffn.cu, glm_fast.cu,
  exl3.cu, ds4_kernels.cu, hy4_kernels.cu, hy4_model.cu, hy4_vision.cu, ik2_kernels.cu, ik2_main.cu, mm3_*).
  The substance holds - `git diff --name-only` over the range touches zero src/ files, and greps of both build
  logs for warnings in `models/nemochonk/**` or `include/saguaro/model/**` are empty - so this is a report-
  accuracy nit, not a code defect.
- **N3** `REPORT-nc-mtp-second-file.md:58-59`: the step counts (CPU 365/365, CUDA 791 steps) are the coder's
  Ninja step totals; my fresh Unix Makefiles builds count differently (549 / 1059 step lines). Both rc 0, 0
  errors - a generator artifact, not missing work; noted so the figures are not read as comparable.

## What I checked, with the evidence

**Correctness.** No bug found.
- The feature gate `!loaded_->geo.has_mtp && !cfg_.mtp_pack.empty()` (nc_model.cpp:136, nc_spec.hpp:130):
  with `mtp_pack` empty (the default) nothing new runs.
- Feature OFF is byte-identical: `resolve` (nc_model.cpp:172-180) with `mtp_loaded_` null degenerates to the
  old `loaded_->tensors` lookup; `has` (nc_model.cpp:186) changed from `count(n) != 0` to a null check, but
  `load()` only ever emplaces `&t` (gguf_loader.hpp:799), never null, so the two are equivalent; `tdata`
  (nc_model.cpp:187-190) returns the same pointer the old `file.tensor_data(t)` did. Every `tdata` call site
  (hostvec :196, mat :216, emb :223, raw2 :312) is preceded by `info()` on the same name, which throws on
  missing - the unchecked `r.first->` deref in `tdata` is unreachable.
- Lifetime: the MoE rows (`raw2`'s `ptr`, nc_model.cpp:307-320) point into the second file's mapping;
  `mtp_loaded_` is a member unique_ptr (nc_model.hpp:131) alive as long as the model - the report's claim.
- `load_mtp` (gguf_loader.hpp:892-966): split-file refusal, one-index-across-the-file check, both name schemes
  (blk.<any single index>.<kind> normalised to the post-trunk index, or mtp_linear / mtp_norm_e/_h / mtp_norm /
  mtp_layers.0.*), missing / unknown / doubled / misshapen / non-MTP / empty refusals all named; the expected
  kinds + shapes come from `specs(with_mtp_block(trunk))`, and `with_mtp_block` (gguf_loader.hpp:880-890) builds
  the same block the one-file geometry parser builds (DSA 'd' + MoE 'm', mtp=true, index = trunk size - the
  one-file parser enforces DSA+MoE at gguf_loader.hpp:279-280 and the MTP block is the last block, so the
  normalised `blk.<trunk count>.<kind>` keys match the one-file pack's exactly).
- `describe()` two-file path (nc_spec.hpp:130-134): `loader::describe`'s expert-group and kv-layer counts
  (`g.n_moe() + has_mtp`, `g.n_dsa() + has_mtp`, gguf_loader.hpp:633, :663) see the appended block, so the
  declaration counts like the one file's - the test pins it (must groups, expert groups, state parts incl.
  `mtp_h`).

**Feature OFF unchanged.** Beyond the code reading above: the three pre-existing tiny fixtures' sha256s are
re-verified by `nemochonk_fixtures` (Passed in my run), and the `tiny.write` refactor (`_add_tensor`,
tiny.py:96-104) is a verbatim move - `write_trunk` / `write_mtp` share it. I also re-verified the fixture
byte-identity claim myself (scratch script): the trunk file's 166 tensors are byte-identical to the full
model's (none missing, none extra, none differing) and both MTP files carry the MTP block's 27 tensors
byte-identical under their name maps - the report's "166 checked byte-identical" figure reproduced.

**Locks / threads / stdout.** No lock or thread change in the diff; `run_main.cpp` is single-threaded with
one `fprintf` per line. Nothing to interleave.

**Generated file.** `serve/qfn_engine.py` is not in the diff (`git diff <base>..HEAD -- serve/ engines/qfn/`
empty) - the generator rule is vacuously satisfied.

**Tests really exercise the change.** `nemochonk_model_mtp_split_test` (models/nemochonk/tests/
model_mtp_split_test.cpp) compares one-file vs two-file (both name maps) bit for bit on every-position logits,
MTP entries, the 8-token greedy stream and the depth-3 draft chain (tokens, q, logits), plus the pack-carries-
the-MTP arm (mtp_pack ignored), the drafter-off arm, `describe_config` equality (info, drafts, must, experts,
state parts incl. `mtp_h`), and the refusals (missing file named, full pack as MTP file, trunk as MTP file).
No existing test changed from answered to refused; no assertion weakened (the diff only adds the test;
goldens.py's check() gains the split verification - a strengthening).

**No paths outside the repo, no secrets.** Greps over the full diff for `/data`, `/tmp`, `/opt`, `/home`,
`api_key`, `secret`, `token=` are clean (only `token_seed` / `tokens` / `tokenizer` fixture names); fixtures
resolve through `NEMOCHONK_FIXTURE_DIR` inside the build tree (ref/fixture.hpp:26-27); goldens.py paths are
`ROOT`-relative (goldens.py:32-33).

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | Bind the MTP tensors from the second file when the pack has none (the loader's GGUF reader, both name schemes as N0.2) | done - dfc5fa3ae (`loader::load_mtp` + `with_mtp_block`, gguf_loader.hpp:872-966), 519e85148 (bind's second-file resolution, nc_model.cpp:132-139, 170-219) |
| 2 | A `--mtp <file>` path in nemochonk_model_run | done - 519e85148 (run_main.cpp:7, :45, :76); re-run myself: one-file and both two-file runs decode the same greedy stream `171 83 75 139 34 174`, drafts accepted 0 / 18 (matches the report) |
| 3 | The config key the setup job (nc-n1-7-setup) writes | done - dfc5fa3ae (`ModelConfig::mtp_pack`, include/saguaro/model/model.hpp:311-312). The setup job itself is the separate nc-n1-7-setup plan and does not exist in this tree - disclosed in the report's open question 3, not an item of this plan |
| 4 | Tests: a tiny two-file fixture (main pack without MTP + an MTP-only file) gives the same greedy stream and drafts as the one-file pack | done - 147c8382e (fixtures + manifest `split_sha256` pins), 69a12d184 (`nemochonk_model_mtp_split_test`); re-run myself: Passed, 146 checks 0 failed |
| 5 | CPU + CUDA build, no card | done - my fresh builds below; no GPU binary run, no engine, no nvidia-smi anywhere in this review or the coder's record |

No item missing or deferred; no test weakened. The plan names no PLAN-UPDATE / RCA.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree, as in the prior
reviews here; the diff adds no runtime / engine / spec surface - a config-seat field, a loader reader, the
family Model's bind / describe, a CLI flag, fixtures and a test).

## Re-run first-hand (CPU only) vs relied on the coder's record

Re-run (fresh, this review):
- CUDA build: `cmake -S . -B scratch/review-build-cuda -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON`,
  full build rc 0, 0 errors, 0 warnings in any plan-touched file; `nc_ops_gpu.cu` compiled by nvcc 13.1
  (log: scratch/review-build-cuda.log).
- CPU build: `scratch/review-build-cpu` (Release, tests on, CUDA off): rc 0, 0 warnings
  (log: scratch/review-build-cpu.log).
- HIP syntax check, the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  rc 0 - "src/ 102 of 102, engines/qfn 82 of 82 HIP compiles clean for gfx1201" (log:
  scratch/review-hip-check.log), matching the report.
- `ctest -R ^nemochonk_model_mtp_split_test$` (pulls the `nemochonk_fixtures` setup it requires): both Passed;
  the test binary prints "146 checks, 0 failed" - the report's figure to the digit.
- The `nemochonk_model_run --mtp` smoke (CPU binary, the fixtures): identical greedy stream one-file and
  two-file (blk and orig), drafts 0 / 18.
- The fixture byte-identity check (my own scratch script): 166 trunk tensors + 27 + 27 MTP tensors
  byte-identical, as above.

Relied on the coder's record (not re-run - not test modules the plan names; per the run's rule I ran only the
plan's modules, one at a time):
- `nemochonk_model_test` (977 checks) and `nemochonk_loader_test` passing on the touched files.

## GPU work owed to the manager (never run here - the cards serve other work)

The report's list stands unchanged:
- `nemochonk_model_test` and `nemochonk_model_mtp_split_test` under a real CUDA / HIP backend (the CPU build
  ran them; the GPU build compiled `nc_ops_gpu.cu` but ran nothing on card).
- `nemochonk_model_run --pack <trunk> --mtp <mtp>` on card (the N1.1 owed G1 / G2 / 32K smokes, two-file
  layout), and the drafted-vs-undrafted acceptance on a real card.
- `ctest -L nemochonk` on card if the manager wants the whole family suite green there.

## Process notes

REVIEW-RESULT.md is the only file written and committed (force-added past the shared exclude, the house
pattern); no code edited, no commit of any other file. No GPU / engine / nvidia-smi; relative paths only for
everything inside the repo (the two toolchain paths are the brief's own command, read-only); no cd, no git
stash, no pkill -f / pgrep -f; scratch files under ./scratch/ only (review-build-cpu, review-build-cuda,
review-*.log, review-tokens.txt); no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push (the manager's).