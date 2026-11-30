# A2 - DeepSeek-V4.1 + MiniMax-M3.1 on AMD, landed on dev (saguaro/q1-a2-amd-ds4-mm3-land)

Plan: `PLAN-a2-amd-ds4-mm3-land.md`. Brought the substance of the never-merged 11-23 branch
`saguaro/amd-ds4mm3` (its report `ref/REPORT-amd-ds4-mm3.md`, its FIX-FIRST review
`ref/REVIEW-amd-ds4mm3.md`) onto dev (`saguaro/qfn-first`, fast-forwarded to its tip b1c13472d at the
start), fixed the review's findings, kept NVIDIA's behaviour, ran the plan's checks, and wrote the
manager's rerun script.

## What changed, per plan step

### 1. The branch's commits, cherry-picked with `-x` (7e998686d..8188f5c95 + two extras)

| this branch | branch commit | what | resolution notes |
| --- | --- | --- | --- |
| f36918cd1 | 7e998686d | mm3: 16 GB RAM headroom beside the pinned pool (`SAGUARO_MM3_RAM_HEADROOM_GB`) | clean; `STRATA_USE_HIP` guard renamed to dev's `MAYA_USE_HIP` |
| 3eecd96cb | 09367e7ed | mm3: pool as mmap + cudaHostRegister (`SAGUARO_MM3_POOL_REGISTER`), file experts evicted once read (`SAGUARO_MM3_FILE_EVICT`) | clean; two `STRATA_USE_HIP` renames |
| 153e3874f | 6e747b976 | mm3: O_DIRECT expert reads, 8 readers (`SAGUARO_MM3_DIRECT`, `SAGUARO_MM3_FILE_READERS`) | clean; one `STRATA_USE_HIP` rename |
| 939d3fee6 | fbbf82c17 | setup: DeepSeek GGUF configs on AMD Linux get `--ssd-cache auto` (+ `test_hip_ram_store`) | conflict against dev's `--reserve-mib` rework (#1156) - dev's block kept, the `--ssd-cache` block lands after it |
| dc8a6ab24 | 8188f5c95 | docs: AMD_SAGUARO table + DeepSeek/MiniMax sections, SETUP lines, SETTINGS rows | conflicts: the table keeps dev's GLM/QFN/Hy4/Inkling rows (dev dropped the "experimental" label - the new DS4/MM3 rows follow that), the new sections slot between the QFN section and MI300X; SETTINGS keeps dev's `HOST_STAGE`/`LINK_PICK` rows and gains the five new ones; SETUP keeps dev's EXL3-wording and adds the measured GGUF facts |
| 3964eeea2 | 0c4b108f5 | docs: MiniMax measured ranges (1K 29-47 tok/s, 16K, decode 3.3-4.6) | clean |
| 88db3c0bd | 6c2ddef07 | CONTRIBUTING: AMD is a supported platform; the HIP syntax check beside the name scan | rerere had the resolution from an earlier attempt; checked |

Extras the plan did not list, same story, brought because they belong to the five: 0c4b108f5 (the
docs ranges as actually run) and 6c2ddef07 (dev has `tools/hip_syntax_check.py` since T8b but its
CONTRIBUTING never mentioned it).  Skip either at review if you disagree.

Skipped - dev already has them another way:
- 53b3fd4fe + eed11a966 (`tools/hip_syntax_check.py`, the `test_hip_compat` hook): reached dev as
  T8b 09b833e2b (the plan says so).
- d4f6eb1c7 (`test_exl3_on_amd` expecting the setup's one warning): dev rewrote that whole test in
  v1.2.1-D style (it now asserts the no-"experimental" wording); the fix is moot.
- a66e2560e (merge of main cf50443bd): a merge commit; dev is far past v1.1.75 (1.1.78 + 1.2.x) and
  the rename it carried (`MAYA_*`) is dev's reality - the picks above renamed the branch's
  `STRATA_USE_HIP` to `MAYA_USE_HIP` instead.
- `saguaro/amd-ds4mm3-xor` (#1164): not merged on the branch either (report open question 2) - left
  alone.

### 2. FIX-FIRST findings fixed (f5e45c66a)

1. **Windows HIP lost its pinned pool.** `pool_register()` now returns false off Linux outright
   (the env is read on Linux only), so Windows HIP keeps `cudaHostAlloc` exactly as before; the
   explicit `=1` there can no longer walk the alloc loop into "pinned pool: none".
2. **The CPU lane's documented unbuffered fallback never engaged.** `direct()` now registers only
   files whose `O_DIRECT` open succeeded (a failed open no longer counts as "direct", and `dread`
   has no handle for it, so its experts read through the mapping); `lane_direct` answers which
   experts it really read unbuffered and the lane's evict keys on that per expert - an expert the
   mapping served is evicted after the sums, one read unbuffered (never in the page cache) is not;
   the prefetch `willneed_src` is skipped per expert only when its pieces all have a handle
   (`direct_covers`).  The staging path already did this per expert.
3. Docs: the two new AMD_SAGUARO sections say RDNA 4 / measured on the RX 9070 XT (gfx1100 got the
   compiler check only).
4. SETTINGS: `FILE_READERS` says it is gated on `FILE_EVICT` too (as the code does); the
   `FILE_EVICT` row says what it really drives (the eviction, the readers, the prefetch) and what it
   does not touch (unbuffered reads).
5. `lane_direct` is capped at `file_readers()` threads at a time, as `stage_files` is.
6. Cheap nits: the registered-memory comment says what was measured (not VmPin-pinned on this
   ROCm), the superseded "a tenth of the RAM" comment is gone, the table row says 118-210 tok/s as
   its own detail table does.  Not taken: making `stage_files` void - its `CK` macro needs the
   `err` + `return false` shape, so the signature stays as the branch had it (the review's dead
   `return false` is actually the `CK` failure path).

### 3. NVIDIA unchanged - how checked

- Only one device translation unit is touched in all of `src/`: `src/mm3/mm3_model.cu`.  Its
  `compute_75` **PTX is byte-identical** between the base (b1c13472d) and this branch, generated
  with the exact build command (nvcc 13.1, `-O3 -DNDEBUG -std=c++20`, the build's defines and
  include order): every new function is host code; no `__global__`/device path changed.
- Both `saguaro-mm3` and `saguaro-ds4` build clean for sm_75 from both trees (MAYA_ENABLE_CUDA=ON,
  nvcc /usr/local/cuda-13.1/bin/nvcc, same flags, pinned ggml at the setup's 3cf03257).
- A SASS diff (the 11-23 report's method) is impossible on this box: the CUDA toolkit here has no
  `cuobjdump`/`nvdisasm`.  The host-side story is by inspection, and every new switch's CUDA
  default is the old code: `ram_headroom`'s `#else` is the tenth-of-RAM formula unchanged;
  `pool_register`/`direct_wanted`/`file_evict` are false unless the env says otherwise off HIP
  (`pool_register` false off Linux even then); `file_readers()` is 0 so the `stage_files` block
  never runs; `lane_direct` returns early on `!direct()`; the lane's evict loop walks
  `from_files`, populated only under `file_evict()`; the teardown falls back to `cudaFreeHost`
  with `pool_reg == 0`.  `saguaro.py`: the `--ssd-cache auto` line is gated
  `hip and not WIN and quant not in DS4_EXL3 and not user-set`.
- The 11-23 branch itself was SASS-checked on the T4 box (report); a re-run there after the merge
  would close this fully (open question 5).

### 4. Checks run here (one module at a time, `/opt/llm/saguaro/.venv/bin/python -m ...`)

| module | result |
| --- | --- |
| `tools.test_setup_ds4` | Ran 83, OK (first run FAILED 1: the picked `test_hip_ram_store` only cleared `maya-ds4-hip.json`; dev's fresh setup writes `saguaro-ds4-hip.json`, so the Windows arm read `--ssd-cache auto` back in as a kept arg - fixed the way `test_reserve_mib` does it, commit c55dbb18b) |
| `tools.test_setup_mm3` | Ran 31, OK |
| `tools.test_setup_amd` | Ran 35, OK |
| `tools.test_docs_new_engines` | Ran 7, OK (the only `test_docs*` in tools/) |
| `tools.test_hip_compat` | Ran 5, OK - syntax check skipped |
| CUDA build maya-mm3 + maya-ds4, sm_75, both trees | clean (logs `scratch/build-a2.log`, `scratch/build-base.log`) |

The plan's HIP syntax check did NOT run: its toolchain is
`/data/llm/toolchains/rocm-7.1-syntax`, outside this worktree, and this run may not touch paths
outside the worktree - so `SAGUARO_HIP_SYNTAX_ROCM` was not set.  mm3_model.cu gained HIP-guarded
`mmap`/`madvise`/`O_DIRECT` code that only that check or a HIP build will vet (open question 1).

### 5. The manager's rerun script (not run here, per the plan)

`tools/card_tests/amd_ds4mm3_rerun.sh` - park.sh's shape: test copies of the newest
`saguaro-ds4*.json` / `saguaro-mm3*.json` (or `CFG_DS4=`/`CFG_MM3=`) on ports 8091/8092, their own
session dirs and logs under `--out`, the install's files only read; one arm after the other on the
one AMD GPU (neither engine leaves room for the other's dense part); per arm the 2048/8192/32768
token reads (park_build.py measured; a size past the server's context is SKIPPED with the context
said - MiniMax's 16K on a 16 GB card) each answered with a 128-token streamed answer timed by the
client (send->first token = the read, first->last = the answer), and after the load and every step
one line of RSS / engine VmSwap / system swap / `rocm-smi` VRAM.  The kind comes from the config's
exe; other engines are refused politely; `SAGUARO_TEST_EXE=` runs a built engine; the header
carries the 11-23 figures to compare against.  `tools/card_tests/park_build.py` gained
`MAX_TOKENS=` (default 16, so park.sh/park_beside.sh are byte-identical in behaviour).
Checked without a card: `bash -n`, all five embedded python heredocs compile, the refusal path, the
config writer against fake configs, the dead-engine load-failure path, and the metrics/engine_pid
helpers on this box.

## Files

- `src/mm3/mm3_model.cu` - the three engine commits + the review fixes
- `saguaro.py` - the `--ssd-cache auto` line; `tools/test_setup_ds4.py` - `test_hip_ram_store`
- `docs/AMD_SAGUARO.md`, `docs/SETTINGS.md`, `docs/SETUP.md`, `CONTRIBUTING.md`
- `tools/card_tests/amd_ds4mm3_rerun.sh` (new), `tools/card_tests/park_build.py` (MAX_TOKENS=)

## Open questions

1. **Run `tools/hip_syntax_check.py` (or `tools.test_hip_compat` with `SAGUARO_HIP_SYNTAX_ROCM`)
   before merging on** - the ROCm syntax toolchain lives outside this worktree so the check was
   skipped here, and this is the only static gate the new Linux/HIP code got.  Same for the mm3
   GPU self-tests (`mm3_lane`, `mm3_kernels`, ...) and one smoke run on the 9070 XT.
2. SETUP's DeepSeek bullet keeps dev's "the whole model has had a smoke test only (EXL3_HIP.md)"
   for the EXL3 quants while this branch's docs say the EXL3 quants have not run on AMD; the two
   claims coexist now (dev's wording + the new GGUF facts).  Ken: which is the truth to keep?
3. The docs numbers are the 11-23 ones (RX 9070 XT + 91 GB, dated and build-marked).  The manager
   reruns with `amd_ds4mm3_rerun.sh` on mortar and updates them.
4. The two extra cherry-picks (0c4b108f5, 6c2ddef07) were not in the plan's list - said so above.
5. A SASS byte-for-byte re-check of ds4/mm3 for sm_75 (the report's method, on the T4 box with
   cuobjdump) would complete step 3; here only the PTX of the one touched TU could be compared.
6. `lane_blobs` still only ever grows (review finding 5's second half): its high water is the
   largest one-call lane set, which plan sizes bound at a few dozen experts - left as is.
7. `run`-vs-docs: the plan said "the MiniMax setup tests" generically; `tools.test_setup_mm3` is
   that module and is green.
