# REPORT-int-p40-pr1923 - the PR #19-#23 P40 card batch test branch

Branch `saguaro/q1-int-p40-pr1923`, base `2b17107757` (int-1311b, v1.3.11-rc1). A test branch for the
manager's card run, not a release. All five reviewed PR ports are merged; every check the branch reports
names is CPU-only and passes. No GPU was run: no CUDA/HIP test binary, no engine, no nvidia-smi.

## 1. The merges (the merged SHAs)

| PR branch | branch tip | merge commit on this branch | conflicts |
|---|---|---|---|
| saguaro/q1-pr19-review (SAGUARO_HC_P40, SAGUARO_QKV_PACKED) | a02b1cc188 | 0e37a28d1b | none |
| saguaro/q1-pr20-review (SAGUARO_ATTN_P40 / SCORES_P40 / TOPK_P40) | 40aeb3d756 | 85360afa56 | none |
| saguaro/q1-pr21-review (SAGUARO_P40_SHGATE, SAGUARO_ROUTER_P40) | 453da181ef | 4b5fd37650 | none |
| saguaro/q1-pr22-review (SAGUARO_QSA_BESIDE) | 6d585525ea | 787f9488f8 | serve/env_switches.py |
| saguaro/q1-pr23-review (SAGUARO_GDN_P40) | 36422e2b20 | 25f874006c | none |

Branch tip after the five merges: `25f874006c` (this report's commit follows). All five branch tips are
ancestors of the tip (`git merge-base --is-ancestor` verified for each).

Provenance: the pr19-pr21 merges (0e37a28d1b, 85360afa56, 4b5fd37650) and the untracked MERGE-STATUS.md /
.merge-rc artifacts are from an earlier run of this same task; this run verified them (ancestors of HEAD,
no conflict markers in any tracked file, the shared lists carry their entries) and merged pr22 and pr23.
The pr22 merge's one conflict was the expected one, serve/env_switches.py (HEAD's SAGUARO_QKV_PACKED vs
the branch's SAGUARO_QSA_BESIDE at the same sorted position): resolved by regenerating the file with
`tools/gen_env_switch_table.py` per the plan, which keeps every PR's entry; `--check` passes on the
result. The pr23 merge was clean. CHANGELOG needed no entry: none of the five branches touches it (the
base's 1.3.11 section stands). docs/SETTINGS.md and tools/test_repeatable_switches.py auto-merged in both
merges carrying both sides; after pr23 all ten new list entries are present in each of the three shared
files (the nine plan switches plus pr21's SAGUARO_ROUTER_P40_DRY sub-switch).

The pr22/pr23 branches' own REPORT-pr22-review.md / REPORT-pr23-review.md / REVIEW-RESULT.md files were
resolved as removed in the two merge commits - the house state for agent working files and the same
resolution the pr19-pr21 merges on this branch took (their reports ride in the branches' history). Note:
an earlier attempt of this run's pr22/pr23 merges had carried those files in; the two merge commits were
redone (reset to 4b5fd37650, re-merged) so the branch's history is uniform. The pr19-pr21 merges were not
touched.

## 2. What changed (files)

`git diff 2b17107757 HEAD --stat`: 26 files, +1897/-128.

- Shared lists: docs/SETTINGS.md (+10 rows), serve/env_switches.py (+10 names, regenerated), tools/test_repeatable_switches.py (+10 pins).
- pr19: engines/qfn/include/strata/core/native_dense.hpp, include/strata/kernels/fused_gr.hpp, include/strata/kernels/native_mmvq.hpp, src/core/native_dense.cpp, src/kernels/cuda/fused_gr.cu, src/kernels/cuda/hc_p40.cuh (new), src/kernels/cuda/q8_sm60.cuh, src/kernels/cuda/native_mmvq.cu, src/program/generate.cpp (the expert-cache valve for the second copies).
- pr20: src/kernels/cuda/attn_p40.cuh, scores_p40.cuh, topk_p40.cuh (new), qsa_select.cu, qsa_decode_attn.cu, native_mmvq.cu.
- pr21: include/strata/core/verify.hpp, include/strata/kernels/native_router.hpp, src/core/verify.cpp, src/kernels/cuda/native_router.cu, router_p40.cuh, resident_plan_body.cuh (new), verify_kernels.cu, native_moe.cu.
- pr22: include/strata/kernels/native_mmvq.hpp, src/core/verify.cpp, src/kernels/cuda/native_mmvq.cu, q8_sm60.cuh.
- pr23: src/kernels/cuda/gdn_p40.cuh (new), verify_kernels.cu.

serve/qfn_engine.py: zero-line diff against the base (no server.py change in any of the five, so the
extract route is moot - and tools/saguaro/extract_qfn_engine.py is absent from this tree anyway).

## 3. Per-switch defaults on sm_61 and on sm_75 (from the code)

sm_61 = Paul's Tesla P40 (Pascal, cc 6.1); sm_75 = the T4 box (Turing, cc 7.5). All ten gates are CUDA-only
(`__HIPCC__` builds: every one of these is inert - hc_p40_pack returns nullptr, router_p40_on/q8_sm60_on
return false, the gdn_p40 dispatch and the beside setter sit under `#if !defined(__HIPCC__)`).

| switch | default on sm_61 | default on sm_75 | gate (code) |
|---|---|---|---|
| SAGUARO_HC_P40 | ON when the Qwen4 hc shape is loaded (kHcP40Shape N==2048/HC==4/LR==256, hc_q8_env true for kQwen4): a packed second copy per projection at load - given back at startup when the expert cache would fall below every expert (one load line says so; `1` forces, `0` off) | OFF (inert): the pack requires cc major == 6 | fused_gr.cu:2350-2372 (hc_p40_pack, `major != 6` -> nullptr), hc_p40.cuh:19, native_dense.cpp:535-558, generate.cpp:8808-8824 and 9405-9416 (the cache valve) |
| SAGUARO_QKV_PACKED | ON with SAGUARO_Q8_SM60 on (it is, by default on Pascal): merged attn_qkv/attn_gate views get packed planes, under the same expert-cache valve as HC_P40 (`0` off, `1` forces); inert if SAGUARO_Q8_SM60=0 | OFF (inert): nothing packs - q8_sm60_on() false (cc major != 6), pack_exact returns false | native_dense.cpp:625-646, native_mmvq.cu:2360-2366 (pack_exact), 2369-2399 (q8_sm60_pack_impl), 1993-2027 (q8_sm60_on, `cc_major_of(major) == 6`) |
| SAGUARO_ATTN_P40 | ON (Qwen4's eight query heads a key head, G==8; another layout keeps attn_chunk_kernel_pre75) | OFF (inert): maj == 6 gate | attn_p40.cuh:181-190 |
| SAGUARO_SCORES_P40 | ON (up to 8 queries, four a launch) | OFF (inert): maj == 6 gate | scores_p40.cuh:88-97 |
| SAGUARO_TOPK_P40 | ON | OFF (inert): maj == 6 gate | topk_p40.cuh:288-296 |
| SAGUARO_ROUTER_P40 | ON for Qwen4's shape (NE==256, K==8, N==2048), up to 8 rows, no router LoRA/prior/margin/profiling: router + q8_1 image + top-k + all-resident plan in one launch (`0` off; `8` = 8 warps a block) | OFF: router_p40_on() false (maj != 6), rp40_ never allocated, the four launches run as before | native_router.cu:411-420 (router_p40_on), :388 (=8), verify.cpp:1309-1314 (alloc), verify.cpp:2415-2419 (the fused-path gate) |
| SAGUARO_ROUTER_P40_DRY | ON (with SAGUARO_ROUTER_P40): one extra block brings the tail's code into the instruction cache (`0` off, same output) | OFF (inert, with the parent) | native_router.cu:389-390 |
| SAGUARO_P40_SHGATE | ON (with the P40 fused router path): the shared expert's gate row rides the router's launch, applied by the combine (`0`: the gate keeps its own launch) | OFF (inert): the fused path never runs on a non-Pascal card, so the switch has no read side | verify.cpp:2420-2423 |
| SAGUARO_QSA_BESIDE | 2 (with SAGUARO_SIDE_MIXER and SAGUARO_Q8_SM60): the query projection beside the indexer launches at most 2 blocks an SM (vs the usual 4, SAGUARO_Q8_SM60_BPS), leaving room for the indexer's small kernels; same rows either way (`0`: the usual number) | OFF (inert): q8sm60 never launches there; the setter only stores a value the Pascal kernel reads | verify.cpp:2166-2172, native_mmvq.cu:2413-2418, q8_sm60.cuh:86-100 (beside_bps / blocks_per_sm) |
| SAGUARO_GDN_P40 | ON (also sm_60/P100, which neither the author nor the review tested): the GDN decode step loads a window's inputs once (`0`: gdn_step_norm_multi_kernel); requires !xq and n_tok <= GP_MAXT | OFF (inert): maj == 6 gate; the original kernel launches exactly as before | gdn_p40.cuh:103-111, verify_kernels.cu:1278-1286 |

The docs/SETTINGS.md rows added by the merges match this reading ("on on sm_60 / sm_61", the cache-valve
caveat for HC_P40/QKV_PACKED, "2 (with SAGUARO_SIDE_MIXER and SAGUARO_Q8_SM60)" for QSA_BESIDE);
tools/test_settings_doc.py and tools/test_repeatable_switches.py pin the rows and the names.

## 4. Checks run (CPU-only, one at a time; logs under scratch/int-p40/)

The plan names no test modules ("Checks as usual"); the usual set for these merges is the six-check CPU
suite each PR branch's report names ("the plan's named modules and nothing else"), plus the env-table
currency test the generator's docstring names (serve/test_legacy_env_warn.py - env_switches.py was
regenerated in this merge). All with /opt/llm/saguaro/.venv/bin/python (3.13.5):

| check | result | log |
|---|---|---|
| `-m unittest tools.test_repeatable_switches` | PASS - Ran 5 tests, OK, rc 0 | scratch/int-p40/test_repeatable_switches.log |
| `-m unittest tools.test_settings_doc` | PASS - Ran 5 tests, OK, rc 0 | scratch/int-p40/test_settings_doc.log |
| `-m unittest tools.test_engine_env_names` | PASS - Ran 8 tests, OK, rc 0 | scratch/int-p40/test_engine_env_names.log |
| `tools/check_hip_compat.py` | PASS - exit 0; every CUDA name/header the HIP build compiles has a mapping. The log's SyntaxWarning is the checker's own `_eval_if` on an `__has_include` expression - pre-existing, documented in the pr22 review, file untouched | scratch/int-p40/check_hip_compat.log |
| `tools/check_pre75.py` | PASS - exit 0, 192 Pascal-tier CUDA sources (this tree's count; the PR-branch reports' 185/187/188 were their own tree states), no unguarded sm_70+ intrinsic, no raw __dp4a in the sm_60 pass | scratch/int-p40/check_pre75.log |
| `tools/gen_env_switch_table.py --check` | PASS - exit 0, run after each merge (1907 switches written); the merged serve/env_switches.py is exactly what the scan gives | (inline, both merges) |
| `-m unittest serve.test_legacy_env_warn` | PASS - Ran 13 tests, OK, rc 0 | scratch/int-p40/test_legacy_env_warn.log |

No build was run: this worktree has no nvcc and no third_party/llama.cpp (the pr19-pr23 reviews record the
same); the sm_61/sm_75 builds are the manager's. The full serve/tools suites are not run here - this plan
names none (unlike int-1311b's plan, which named them).

## 5. GPU work left to the manager (nothing GPU was run here)

Per PR, consolidated from the five branch reports (each branch's full list stands; the merged branch is the
same code):

- pr19 (HC_P40 / QKV_PACKED, Paul's P40 GPU 1): the real sm_61 build (CUDA 12.x; record `nvcc --version` -
  review flag F1, the contraction coupling); `mmvq_il_parity` on the card; the engine identity gate; the
  OFF / DEFAULT / FORCED / OFF-again greedy + decode tok/s runs at 4K and 60K, both quants (UD-Q4_K_XL,
  UD-Q6_K), acceptance: OFF == DEFAULT (when the copies stay) == FORCED byte-for-byte, the cache-valve load
  line exactly once and the slot count equal to OFF's on a card that cannot hold every expert, FORCED decode
  >= OFF, no OOM/crash; optionally pin the F3 combination (SAGUARO_SM61_Q8IL=1 + the new exact key, off by
  default on sm_61, untested on a card).
- pr20 (ATTN/SCORES/TOPK_P40, Paul's P40): bitwise greedy OFF (all three =0) vs ON (defaults), both quants;
  decode tok/s OFF vs ON at 4K/60K (PR: ~1.3% / ~3.5%, ~5% at 140K if testable); the PR's bench cases
  (60 scores / 400 top-k / 240 attention) if the bench tools are available.
- pr21 (ROUTER_P40 / SHGATE, Paul's P40): sm_61 build + first-load/build-stamp line; bitwise greedy
  SAGUARO_ROUTER_P40=0 vs default on UD-Q4_K_XL and UD-Q6_K; decode 4K/60K off vs on (PR: +1.6/+1.8% on
  UD-Q6_K with MTP); switch matrix SAGUARO_ROUTER_P40=8, SAGUARO_ROUTER_P40_DRY=0, SAGUARO_P40_SHGATE=0 -
  each same output as default, no crash.
- pr22 (QSA_BESIDE): T4 (sm_75) 2-card and 4-card, SAGUARO_SIDE_MIXER=2 (T4 default via nv_defaults.cpp),
  one vs two conversations, greedy bitwise vs the same build with SIDE_MIXER=0 / a pre-PR build (on T4
  QSA_BESIDE is inert - no q8sm60 - any gain there is the branches alone, unmeasured); Paul's P40
  SIDE_MIXER=2 off vs on, bitwise + decode 4K/60K (the author's +1.8% was P40-only, where QSA_BESIDE=2
  bites: the query projection's grid goes 4 -> 2 blocks/SM beside the indexer); sm_86 / sm_60 / sm_120 if
  the cards exist (the PR changed their batch path by default, the author tested none); the PR's own
  untested list (several conversations with this change alone, another quant alone, images, AMD builds).
- pr23 (GDN_P40, Paul's P40): CUDA 12.8 sm_61 build; Qwen4-35B-A3B UD-Q6_K, MTP, --mtp-q4 head, int8 K/V,
  layer split 22/18, all experts in VRAM, SAGUARO_SIDE_MIXER=2, greedy, GPU 1; SAGUARO_GDN_P40=0 vs on,
  4K and 60K, 5 interleaved reps per arm, pass = outputs bitwise identical across arms and reps AND the
  on-minus-off mean decode gain positive at both contexts and above the off arm's spread (the PR's +0.3%
  at 4K may be inside noise - per the author, closing is then acceptable); the gdn_parity harness
  (engines/qfn/src/kernels/gdn_parity.cpp) if it covers the window/commit paths on Pascal; one
  end-to-end smoke run.
- Integration level (this branch's own purpose, not named by any PR report - the manager's call): the
  combined batch on one P40, all ten new switches at their defaults vs all off (`=0`), greedy bitwise +
  decode at 4K/60K; and a T4 run to confirm the whole batch is inert there (every gate above says so from
  the code, untested on a card).

## 6. Open questions / observations

1. The plan says this REPORT is "untracked"; the run instruction says to commit it. Committed per the run
   instruction - the disclosed deviation the int-1311b and int-p5a reports took.
2. MERGE-STATUS.md and .merge-rc (untracked script artifacts of the earlier run) are stale: they list
   pr22/pr23 as not merged and record the pr22 conflict. Left untouched (script artifacts); this report is
   the final state: all five merged.
3. Inherited review nits, none blocking, all recorded in the branches' history: pr19 F1/F2 (FP-contraction
   couplings that hold under the tree's build flags and nvcc 13.1), F3 (the SM61_Q8IL=1 combination), F4
   (hc_p40_mid null guard), F5 (no in-tree parity test for the new exact kernels), F6 (the second copies'
   bytes stay out of the global accounting - pre-existing, the sizing gate tracks them in NativeDense);
   pr22 (the report's side2_ cell naming, the beside reset at verify.cpp:2162 not exception-safe -
   grid-only, output-same, the plan's "only one-conversation windows change" premise corrected for the GDN
   gates); pr23 (the header comment says "two barriers a token", the kernel has four __syncthreads like the
   original - cosmetic; sm_60/P100 takes GDN_P40 untested; register pressure may spill on sm_61's
   128-reg budget - the card tok/s will show; any value not starting with '0' reads as on).
4. The five branch reviews' verdicts: pr19/pr20/pr21/pr22 MERGE-WITH-NITS (pr23 has no REVIEW-RESULT.md;
   its report's verdict is the section-2 bitwise proof by inspection plus the card check above).
5. serve/qfn_engine.py byte-identical to the base; no path under serve/ except env_switches.py (the
   generated table) changed - the "never hand-edit qfn_engine.py" rule was not engaged.

## 7. Rules checked

- No GPU: no CUDA/HIP test binary, no engine, no nvidia-smi; all checks CPU-only Python or source scans.
- Stayed inside the worktree; relative paths only (plus /opt/llm/saguaro/.venv/bin/python); temp files and
  logs under scratch/int-p40/ only.
- No cd, no git stash, no pkill -f / pgrep -f; one `git reset --hard` back to this branch's own prior tip
  (4b5fd37650) to redo the two merge commits made minutes earlier in this run (section 1).
- Ran only the checks section 4 names (the PR reports' usual set plus the generator's named currency test),
  one at a time.
- Committed after each step with named-path `git add` (never -A); no Co-Authored-By / Claude-Session /
  Assisted-by lines; no sub-agents; unattended - no questions asked.