VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT.md — gl0-2-loader (job GL0.2, Muse Glimmer 1.5 30B GGUF loader + describe() + --describe CLI)

Read-only review of `git diff ba4dc3f9bb7b83bda264738a753e92c64870262a..HEAD` (25 files, +4191/-0, all additive) against
PLAN-gl0-2-loader.md, REPORT-gl0-2-loader.md, and the binding inputs the plan names (ref/PLAN-glimmer.md §3/§4/§7,
ref/DECISIONS-ken-glimmer.md). The range carries two jobs: GL0.1 (reviewed at ea836c118, FIX-FIRST on F1/F2 only -
both resolved: F1 by the manager's own slice, MANAGER-NOTE.md / 232accb06, N2 checked; F2 by this job's CUDA + HIP
runs, which I re-ran first-hand below) and GL0.2 (this review's binding plan). The GL0.2 commits (b69c3a010, f15c93096,
bae080ca0) touch only their own files plus the glimmer CMake registration; no gl0-1 file was modified by them
(verified: `git diff --stat 232accb06..HEAD`).

The delivered code is correct and complete for its scope. I re-ran every plan-named check first-hand, CPU-only: the
three ctest tests (glimmer_fixtures, glimmer_loader_test 113 checks 0 failures, glimmer_loader_py 12 tests OK), the
CUDA sm_75 build (nvcc 13.1) and the gfx1201 HIP syntax check - the last two the plan's rules name as "must pass" and
the task names as reachable here, never a manager action. Both pass (CUDA: the build dir was current except 5 stale
units, which I rebuilt clean, rc 0, converged; the coder's full-tree log is 722/722; all four glimmer tests green
under that configuration; HIP: 91 of 91 clean, rc 0). I recomputed every PLAN §3 number the table test pins, by hand,
from the tree's own ggml block table - they agree byte for byte (below). No correctness bug, no test changed from
answered to refused, no weakened assertion (every test file is a pure addition), no out-of-repo path or secret in any
code hunk, CFG-2 clean, D-043 clean, commits named-path with no attribution and nothing pushed. Two nits, no action
required to merge.

## What I re-ran (CPU-only, one at a time; logs under scratch/)

- `ctest -R "^glimmer_fixtures$"`: **Passed** (sha256-pinned tiny GGUFs + the 2-block slice + goldens regenerated).
- `ctest -R "^glimmer_loader_test$"` + the binary directly (cwd scratch/build-gl02): **Passed - 113 checks, 0
  failures**, the report's figure exactly. `cmake --build` reported the binaries current with HEAD before the run.
- `ctest -R "^glimmer_loader_py$"` + the test file directly with `--describe-bin`: **Ran 12 tests, OK** - the CLI
  really exercised (no skips), end to end through the real `glimmer_describe` binary.
- `ctest -R "^glimmer_ref_test$"` (gl0-1's, for completeness): **Passed** (2/2 with its fixture setup).
- CUDA sm_75 full-tree build, `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`
  (scratch/build-cuda-sm75, nvcc V13.1.115 confirmed): `ninja` rebuilt the 5 stale units and completed rc 0; the next
  runs converge (only the deterministic build_id step re-runs, restat holds). The coder's log
  (scratch/cuda-sm75-build.log) ends `[722/722]` with no `error:`/`FAILED` line. Under this configuration all four
  glimmer tests pass (fixtures, ref_test, loader_test, loader_py). Compile-only - no GPU touched.
- HIP syntax check, the plan's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  **91 of 91 HIP compiles clean for gfx1201, rc 0** (scratch/review-hip-check.log). `-fsyntax-only`: no GPU, no link.
- No engine run, no GPU test binary, no nvidia-smi anywhere in this review.

## The §3 table, recomputed by hand (independent of the tests)

From the tree's block table (include/maya/artifact/gguf_reader.hpp:118-212, Q4_K 256/144 at :161-164) and the real
geometry (52 layers [T,T,T,F]x13, embd 6656, ffn 19968, 32 Q / 2 K/V heads of 128, vocab 202048):

- per-layer 272,311,296 B = attention 47,923,200 (q/gate/o 15,335,424 each, k/v 958,464 each) + SwiGLU 224,280,576
  (3 x 74,760,192) + norms 107,520 (4 x 26,624 F32 + 2 x 512 QK) - matches loader_test.cpp:312 and §3's 47.9 + 224.3 MB.
- on-card 14,916,655,104 B = 52 x 272,311,296 + head 756,467,712 (202048 x 6656 Q4_K); 13.8924 GiB = §3's
  "14.92 GB (13.89 GiB)" (loader_test.cpp:316-317).
- file_total 15,673,149,440 B = on-card + embedding 756,467,712 + output_norm 26,624 - §3's "731 tensors,
  15,673,149,440 B" exactly, and the spec set is exactly 731 (3 globals + 52 x 14, gguf_loader.hpp:335-363).
- drafter_total 1,870,369,792 B (fc 124,600,320 + 2 norms 53,248 + 5 x 307,082,240 blocks + selector 3,407,872 +
  2 x 103,448,576) = §3's "1.87 GB (1.74 GiB)" (loader_test.cpp:329-331).
- kv_global/token: INT4 4,160 = 13 x 2 x 2 x (64 codes + 16 scale/offset) (gguf_loader.hpp:647); INT8 6,760 =
  13 x 2 x 2 x (128 + 2) (:648); FP16 13,312 (:649) - §3's table and Q3's "INT4 default, INT8 setting".
- kv_local 39,936 B/token = 39 x 1,024; ring 82,427,904 = 39 x (2048+16) x 1,024 (:653-655) - §3's "39,936 / 82 MB
  fixed, window+16".
- drafter_kv 20,480 B/token = 5 x 4 x 8 x 128; ring 41,943,040 = x 2048; taps 66,560 = 5 x 6656 x 2 FP16 (:673-676)
  - §3's "20,480 / 42 MB fixed" and §7's DRAFT-3 taps.

The two fixes in f15c93096 are exactly as the report describes: `per_layer` was the sum over all layers, now
`layer_sum / n_layer` with a divisibility guard (gguf_loader.hpp:637-639); a type now maps only when the tree's table
both names it and has its block geometry (:89-97) - I verified the table's behavior the report claims: id 29 (IQ1_M)
has geometry 256/56 but no name (gguf_reader.hpp:201-204 vs :111-112 default "?"), Q8_K (15) and IQ1_S (19) are named
but have no geometry (:79-80, :87-88 vs the geometry switch's gaps) - so each is one named line, never an opaque
abort. The published range the plan names (Q4_K, Q4_K_M = Q4_K+Q6_K, Q8_0, BF16, UD IQ2_XXS..Q6_K_XL: ids 0, 1, 8,
10-14, 16-18, 20-23, 30) all have name + geometry and map (loader_test.cpp:352-367, test_loader.py:32-34).

## Findings by severity

### FIX-FIRST

None. Every item the plan requires is done and re-verified here (table below); nothing was deferred by the coder.

### Nits (no action required to merge)

**N1 - models/glimmer/CMakeLists.txt has no trailing newline at EOF.** Introduced by gl0-1 (637fb7113), carried
through f15c93096's registration edit (the `\ No newline at end of file` marker shows in that diff). Cosmetic; some
tools warn on it.

**N2 - REPORT-gl0-2-loader.md:83 (card obligation 6) is stale in its wording.** It says the real slice must be loaded
"once the manager fetches it", but MANAGER-NOTE.md (232accb06, which predates the report) records the slice as already
made and verified under /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/ (73 tensors, sha256-equal, block_count
5, pattern [T,T,T,F,T], N2 checked). The obligation itself stands - loading the real slice through this loader is a
manager action, the file being outside any agent's worktree - but "fetches" implies work still owed that is not.

### Info (for the record; nothing to fix)

**I1 - an absent drafter or mmproj is tolerated, visibly.** load_pack (gguf_loader.hpp:546-556) locates each beside
the model by name and proceeds without it; the JSON shows `"drafter": null` / `"mmproj": null` and the one-line
summary prints "none" (describe_main.cpp:68-69). The plan's pack is 3 files and the real pack has all three; the
tests cover the located-and-checked path plus the refusals (loader_test.cpp:252-292, test_loader.py:396-403). A
strict pack mode is a GL1 consideration, not a GL0.2 defect.

**I2 - split GGUFs are refused with a clear one-line error** (gguf_loader.hpp:415-416, "GL0.2 reads a single shard").
The plan's type coverage (IQ2_XXS..Q6_K_XL) is about tensor types and is complete; if a published unsloth file ever
ships as shards, this is where it would first surface - worth knowing for GL1.6/setup. Not a plan item today.

**I3 - describe()'s vision part declares capabilities, not a numeric stream buffer** (gguf_loader.hpp:809-810:
stream_weights, activation_peak_tokens 4096, encode_cpu, reservation "none - activations only"). That is the correct
GL0.2 scope: §7's "stream buffer" is sized from the mmproj tower, which this plan forbids loading ("not loaded: GL1.5
streams it", PLAN-gl0-2-loader.md:9), and §6's ~0.2 GiB is an ESTIMATE "measured in GL1.5". The peak (4,096), the
streaming flag and the CPU fallback the plan's describe() line names are all present and tested
(test_loader.py:277-279).

**I4 - the real-geometry table test's key set is the real header's key set, via gl0-1's record.** The synthetic
metadata in loader_test.cpp:106-160 and test_loader.py:95-141 uses exactly the keys tools/glimmer/geometry.py:39-54
and :63-83 recorded from the real headers (read r2, PLAN-glimmer §1), and exactly what
geometry_from_meta/dflash_geometry_from_meta read (gguf_loader.hpp:195-229, :246-274) - I compared them key by key.
The real file's byte-level proof is card obligation 1 (REPORT:70-73), the manager's.

**I5 - DFlashGeometry validation does not check vocab > 0** (the trunk's does, gguf_loader.hpp:280; :301-317 covers
embd/heads/head_dim/window/block/conv/selector/taps). A vocab-0 drafter would fail later at the tensor shape check
against the file. Immaterial for the published pack; noted for completeness.

## Checks the brief asks for, with file:line

- **Correctness bugs:** none found. Every §3 number recomputed by hand above and equal to the tests' pins; the
  D-054 path collects all offending tensors and throws them together, one named line each, never an abort
  (gguf_loader.hpp:429-459; describe_main.cpp:72-75 catches to stderr, rc 1); the mmproj size check reads magic +
  version + file size and never loads the tower (:512-528); taps are validated against the trunk's block_count, not
  the drafter's block_count (:320-325, called at :550) - per MANAGER-NOTE's N2, `dflash.target_layers` is read as an
  opaque array and never treated as per-layer (:266-267).
- **Feature OFF unchanged:** the job is purely additive. The only pre-existing file touched in the whole range is
  CMakeLists.txt (+2, CMakeLists.txt:3354-3355, `add_subdirectory(models/glimmer)` after nemochonk - additive, no
  existing target changed); models/glimmer/CMakeLists.txt is this job's own file, extended only with the new target +
  two test registrations (models/glimmer/CMakeLists.txt:9-10, :28-35). serve/, engines/, runtime/, include/ have
  empty diffs. No feature flag exists; nothing existing can change behavior.
- **Locks / threads / stdout interleaving:** none added. The loader and CLI are single-threaded, no locks anywhere in
  the new code; the CLI writes one block to stdout (describe_main.cpp:62-69) and errors to stderr (:73); the C++ test
  prints its summary once at the end (loader_test.cpp:438) and CHECK goes to stderr only on failure (:18-22). No
  nested acquire, no thread, no interleaving surface.
- **Generated file:** serve/qfn_engine.py untouched (empty diff across the range) - no generator run owed.
- **Tests really exercise the change:** yes. The C++ test drives the real loader over the sha256-pinned fixture GGUFs
  (tiny trunk, tiny drafter, 2-block slice: loader_test.cpp:182-249), the real-geometry table (real_table:295-348),
  the type lines (:351-382) and the refusals (:384-427); the Python test drives the real CLI binary end to end over
  synthetic real-geometry 731/81-tensor packs (test_loader.py:41-50, :81-92, :227-287) including the Q4_K+Q6_K mix
  (:332-342) and all four cannot-run types at 418 named lines each (:317-330). I re-ran all of them: green. No test
  changed from answered to refused; no assertion weakened (pure additions; the only edit to an existing file is the
  CMake registration).
- **No paths outside the repo, no secrets:** grep over the code hunks (models/glimmer, tools/glimmer, CMakeLists.txt)
  finds no `/data`, `/tmp`, `/opt`, `/usr/local` or `/home` path in any code line; the toolchain and slice paths
  appear only in REPORT/BLOCKED/MANAGER prose describing the manager's own commands (the plan itself names the HIP
  command at PLAN-gl0-2-loader.md:30-32). No credential, token or key in the diff (the fixtures are tiny synthetic
  weights; the synthetic packs are header-only, test_loader.py:53-92).
- **CFG-2 (no SAGUARO_* env knobs):** the only environment touch in tools/glimmer + models/glimmer is
  `os.environ.setdefault("OMP_NUM_THREADS", ...)` (tools/glimmer/goldens.py:286 - gl0-1's, reviewed at ea836c118).
  The new gl0-2 files read no environment at all.
- **One CMake target per library, tests in ctest:** glimmer_ref INTERFACE (models/glimmer/CMakeLists.txt:2-5),
  glimmer_describe the family's one executable (:9-10), four ctest registrations with the fixtures setup/required
  pair (:17-35).
- **D-043 LICENCE:** the loader is original code. It mirrors llama.cpp's (MIT) hparam key set and tensor layout as
  recorded by gl0-1 from the real headers (tools/glimmer/geometry.py) - facts and key names, not copied expression;
  no kernel or function body is lifted, so no LICENSES.md line is owed (none exists in the tree; same ground as the
  gl0-1 review's I2). Project Maya was not read; `maya_artifact` is this project's own library present at base
  (include/maya/artifact/gguf_reader.hpp, unchanged in this diff).
- **Commit hygiene:** b69c3a010 (3 files), f15c93096 (4 files), bae080ca0 (REPORT), plus the manager's housekeeping
  rename 3669a9fda - named paths only, no `git add -A` strays (no __pycache__, no scratch), no Co-Authored-By /
  Claude-Session / Assisted-by trailers (checked per commit), no upstream configured (not pushed).
- **No GPU:** everything I ran is CPU-only - host ctest binaries, nvcc compile-only, HIP `-fsyntax-only`. No engine,
  no GPU test binary, no nvidia-smi.

## Plan conformance

| # | PLAN-gl0-2-loader.md required item | Status | Commit | Note |
|---|---|---|---|---|
| 1 | models/glimmer/loader/ hparams: swa pattern, window, rope on the local layers only, logit_scale, softcap, the eps pair, head dims (:8-9) | done | b69c3a010 | gguf_loader.hpp:141-232; is_swa semantics :140, :151-162; eps pair :145 + :209 (post 1e-8 fixed, not a GGUF key); pattern length checked against block_count :227-229 |
| 2 | Tensor map for main + dflash GGUFs (:9) | done | b69c3a010 | main_specs :335-363 (731 specs = the real file's count), dflash_specs :365-398 (81 specs); shape + type checked per tensor :430-451 |
| 3 | mmproj located and size-checked, not loaded (:9) | done | b69c3a010 | locate_pack_file :499-510, size_check_gguf :512-528 (magic, version, bytes); never parsed further; tests loader_test.cpp:271-292, test_loader.py:396-403 |
| 4 | Every published type maps; a type we cannot run names tensor + type in one error line, never an abort (D-054) (:10-11) | done | b69c3a010 + f15c93096 | unsupported_type_line :89-97, collected + thrown together :452-459; name-AND-geometry rule matches the tree's table (id 29/Q8_K/IQ1_S verified); range covered: Q4_K, Q4_K_M mix, Q8_0, BF16, IQ2_XXS..IQ4_XS, Q2_K..Q6_K (test_loader.py:32-38, loader_test.cpp:351-382) |
| 5 | describe() = PLAN §7 ModelSpec: must bytes, state parts INT4 default 4,160 / INT8 6,760 (Q3), local ring, drafter K/V + taps, vision = activation peak + stream + encode_cpu, turbo {}, answer_reserve 32,768, reasoning xhigh (:12-14) | done | b69c3a010 + f15c93096 | describe :602-679, to_json :730-816; every number hand-recomputed above; caps/parallel/drafts :806-808; vision :809-810 (I3); must :779-780; state :781-805; Q3/Q9/Q13/Q14 honored |
| 6 | `--describe` JSON tool over the 3-file pack (:7) | done | b69c3a010 | describe_main.cpp:21-76 (glimmer_describe, the nemochonk_describe pattern); pack assembly load_pack :540-558; errors to stderr rc 1, usage rc 2 |
| 7 | ctest: the tiny and slice GGUFs load (:21-22) | done | f15c93096 | loader_test.cpp tiny_trunk :182-218, slice :237-249, pack :252-268; re-run green (113 checks 0 failures). The real 5-layer slice lives outside the worktree (gl0-1 F1, manager-made); the fixture slice is gl0-1's own tool's output - the real slice through the loader is card obligation 6 (N2) |
| 8 | ctest: describe() numbers equal PLAN §3 - table test: per-layer bytes, 13.89 GiB on the card, 4,160 / 6,760 / 39,936 / 20,480 B per token (:22-23) | done | f15c93096 | loader_test.cpp real_table :295-348 + test_loader.py :227-287; I recomputed every figure by hand (above) - equal byte for byte, including file_total 15,673,149,440 and drafter 1,870,369,792 |
| 9 | ctest: a synthetic header per published type maps or fails with the one-line error (:23-24) | done | f15c93096 | test_loader.py PublishedTypes :297-342 - 16 mapped types, 4 cannot-run types at 418 named lines each, the Q4_K+Q6_K mix; re-run green (12 tests OK) |
| 10 | CUDA sm_75 build with -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc must pass (:30-31) | done | b69c3a010 + f15c93096 | coder: 722/722 (scratch/cuda-sm75-build.log, MAYA_GGML_DIR at the pinned 3cf03257 checkout per third_party/ggml/VERSION.txt); I re-ran it: 5 stale units rebuilt rc 0, converged, all four glimmer tests green under that configuration |
| 11 | HIP syntax check (tools/hip_syntax_check.py --rocm .../rocm-7.1-syntax --ggml .../llama.cpp-3cf03257 --arch gfx1201) must pass (:31-32) | done | b69c3a010 + f15c93096 | coder: 91/91; I re-ran the plan's exact command: 91 of 91 clean for gfx1201, rc 0 (scratch/review-hip-check.log) |
| 12 | Rules: D-043 LICENCE; no GPU runs / no engine runs; one CMake target per library, tests in ctest; no SAGUARO_* knobs (CFG-2); minimal comments (:26-33) | done | all | verified above: original code (no lifted kernel), CPU-only throughout (my runs and the job's), CMake :2-35, no env reads in the new files, comments are header-docs only |
| 13 | Commit named paths only, plain message, no attribution lines, no push (:34) | done | b69c3a010, f15c93096, bae080ca0 | verified per commit: named paths, no trailers, no upstream |
| 14 | REPORT: what was built, tests run with results, what the card checks must prove later (:36) | done | bae080ca0 | REPORT-gl0-2-loader.md carries all three; the six card obligations are listed for the manager below; N2 is the one wording stale bit |

Binding inputs honored: ref/PLAN-glimmer.md §3 (every number the table test pins), §4 row GL0.2 (the loader's build
sources), §7 (the ModelSpec), ref/DECISIONS-ken-glimmer.md Q3 (INT4 g32 default / INT8 setting), Q9 (streamed tower,
activations-only loan, CPU fallback), Q13 (xhigh default, 32K answer reserve), Q14 (turbo {}) - all present in
describe()/to_json and pinned by the tests. The plan's "Read ..." lines are inputs, not deliverables; the code
reflects them (I4).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md and ref/SPEC-saguaro.md are absent from this worktree -
there is no plans/ directory; the job is an additive CPU-only loader, CLI and tests over a new family directory and
touches no runtime/engine/spec surface, no spec.lock, no shipped numerics, no kernel; the plan's own binding rules -
D-043 LICENCE, CFG-2, no-GPU, named-path commits - were verified directly and are listed above).

## GPU / out-of-worktree work owed to the manager (none run here)

The report's six card obligations (REPORT-gl0-2-loader.md:68-83), re-confirmed as still owed and all requiring the
real pack or a card: (1) the real 3-file pack through `glimmer_describe --describe` printing exactly the §3 table;
(2) on-card Q4_K kernel parity + the G2 KL check, which still needs the Q4_K dequantizer in tools/glimmer/gguf.py
(gl0-1's BLOCKED item, still open); (3) mmproj streaming - the streamed read matching the size-checked byte count,
the encode_cpu path agreeing with the reference; (4) runtime KV allocation matching describe()'s numbers under real
generation; (5) the 13.89 GiB on-card footprint measured on the card; (6) the real 5-layer slice (manager-made,
/opt/llm/models/.../slices/) loaded through this loader - wording per N2. Also standing from gl0-1: the llama.cpp CPU
reference logits on the real slice (mangonel, idle).

## Process note

REVIEW-RESULT.md is the only file written by this review (named-path `git add -f` past the shared exclude entry, the
house pattern). No code, plan, config, test or fixture was edited; the tree was clean before and after (my builds and
test runs wrote only under the gitignored scratch/: review-hip-check.log, review-cuda-rerun.log, and the two build
dirs' incremental state). No GPU, engine or nvidia-smi; no CUDA/HIP binary run; the only out-of-worktree paths read
are the toolchain arguments the plan and the task itself name for the HIP check and the nvcc build; relative paths
everywhere else; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; no Co-Authored-By /
Claude-Session / Assisted-by lines; no git add -A. tools/review_lint.py run on this file before committing.