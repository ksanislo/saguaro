# REPORT-bl45-glm-prestage-prop

bl45: GLM: opt-in short-chunk prestage cap + configurable CPU base cost (upstream #1493, for 1.4).
Ported by hand from upstream `6c84efc66` (the PR #1493 commit; its merge `943b255ff` carries exactly this
change - `docs/SETTINGS.md` + `src/core/glm_prefill.cu`, +36/-25, no unrelated refactors - read with
`git show 6c84efc66` from this repo's own history) into this tree's layout and `SAGUARO_*` names. One commit:

| step | commit | what |
|---|---|---|
| port | `58945dd1a` | `SAGUARO_GLM_PRESTAGE_PROP` (off) + `SAGUARO_GLM_PREFILL_CPU_BASE` (2.0) in `prefill_half`, the two SETTINGS.md rows |

Both default to today's behaviour. Upstream added no test with the change (the commit touches the two files
above only), so nothing owed a port to `tests/`.

## What changed (`58945dd1a`)

`src/core/glm_prefill.cu` (all inside `Glm5Model::prefill_half`, :2164):

- The `pf_cpu` / `pf_cpu_gate` / `pf_cpu_dev` / `cpu_lane` block (:2475-2491) moved up from below the
  prestage lambda to above it - pure code motion, what upstream does too - because `prestage` now asks
  `cpu_lane(il)`.
- `prestage` (:2543-2554): `want` loses its `const`; after its computation,
  `SAGUARO_GLM_PRESTAGE_PROP=1` (off by default) scales it down -
  `want = min(want, max(min(cap, 24), (int64_t) cap * T / min<int64_t>(S->T, 12288)))` - when
  `!adapt && !ring_set && prestage_prop && S->T > T && cpu_lane(il)`: a short chunk on a run with the CPU
  lane active prestages proportionally fewer experts (floor 24), so the burst does not idle the CPU lane.
  The expression is upstream's verbatim. This tree's ring is single-GPU only (`ring_max = has_moe &&
  n_parts_ == 1 ? kPreSlots : 0`, :1247), so upstream's multi-GPU GLM-DSA branch
  (`g.arch == GlmArch::GlmDsa && n_parts_ > 1`) has no counterpart here - its `if/else if` collapses into
  the one condition. `ring_set` keeps upstream's rule: an explicit `SAGUARO_GLM_PRESTAGE` keeps its whole
  buffer every chunk, unscaled.
- The CPU lane's balance (:3168-3169, :3212): `cpu_base` = `SAGUARO_GLM_PREFILL_CPU_BASE` or `2.0`; the
  per-expert fixed cost `2.0 * F->cpu_c_ms` becomes `cpu_base * F->cpu_c_ms` (bit-identical at the
  default). Upstream's third site - the `glmpf::lane_first(...)` argument in the break condition - does not
  exist in this tree (it arrives with bl44's repeatable work, uncommitted at this writing), so two sites
  here, not three. The planning-cost comment gains upstream's EXL3 K4 Xeon w7-3465X ~0.016 ms/row note; the
  fixed-cost comment names the switch and carries upstream's EXL3 1.0x note.
- The row-cost learner (:4081): the same literal becomes `cpu_base` in `S->row_ms`'s update, so the learned
  per-row cost and the planner's stay in agreement whatever the base is.

`docs/SETTINGS.md` (:176-177): the two rows after `SAGUARO_GLM_PREFILL_CPU_GATE`, upstream's positions and
wording modulo the env prefix (the PROP row also notes the explicit-buffer rule); both keep upstream's
"can shift greedy tokens" warnings.

## No behaviour change at defaults (the plan's diff review)

- The moved block initialises the same function-local statics once; no statement between the old and the new
  position reads them (the prestage lambda was their first reader, and it moved up with them).
- `prestage_prop` is `false` unless the env is set and non-zero, so the new `if` never fires and `want`
  keeps its old value; dropping `const` changes nothing observable.
- `cpu_base` is exactly `2.0` with the env unset and `cpu_base * x` is the same double multiply as the old
  `2.0 * x` - bit-identical at both sites; the plan's splits and the learned `row_ms` do not move.
- The rest of the diff is comments and the two doc rows. A full-text search finds no remaining
  `2.0 * F->cpu_c_ms` in the tree and no other reader of the literal.

## Tests run and their results (CPU-only; no GPU touched, no engine run)

The plan names one test: build saguaro-glm; no behaviour change at defaults (diff review). Run on mangonel:

1. Configure + build of the touched target, new build dir, `nice -n 19`, CUDA 13.1, sm_75
   (`maya` = the `saguaro-glm` program, CMakeLists.txt:870; `glm_prefill.cu` rides `maya_engine`):

   ```
   nice -n 19 cmake -S . -B scratch/build-bl45 -G Ninja -DCMAKE_BUILD_TYPE=Release \
       -DMAYA_ENABLE_CUDA=ON -DMAYA_BUILD_TESTS=OFF \
       -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75
   nice -n 19 ninja -C scratch/build-bl45 maya
   ```

   Result: 130/130 steps, `scratch/build-bl45/saguaro-glm` linked (98 MB), 0 errors; a rerun answers
   "ninja: no work to do". 48 warning lines, all pre-existing (`weights.cpp` 9 - its `%llu` formats at :144,
   `glm_fast.cu` 8, `generate.cpp` 3, `glm_fast_path.cu` 3, `shared_expert.cu` 1, `glm_ffn.cu` 1); none from
   `glm_prefill.cu` (its object built at step 101/130, clean). The cache confirms `CMAKE_BUILD_TYPE=Release`,
   `CMAKE_CUDA_ARCHITECTURES=75`, the CUDA 13.1 nvcc; ggml at the pinned `3cf03257f`
   (third_party/ggml/VERSION.txt, fetched as the configure does with no `MAYA_GGML_DIR`).
2. The diff review above - the committed diff read line by line against upstream `6c84efc66`.

Not run, and why: the plan names no test module to execute, and no HIP build is named for this task (the
change is backend-agnostic host code - it adds no CUDA/HIP API call); the card batch below is the
manager's.

## The manager's card batch (the plan's; optional, est 1.5 h)

mortar (RX 9070 XT, gfx1201), GLM on one GPU with the CPU lane active, short-chunk reads,
`SAGUARO_GLM_PRESTAGE_PROP` 1 vs 0. No GPU was run here; the config path and the model are the manager's
(the run's `exe` must name the new build - `SAGUARO_TEST_EXE` per tools/card_tests/cardrun.py):

```
# mortar: the branch's engine (docs/AMD_RDNA4.md's recipe; a NEW build dir)
cmake -S . -B build-bl45 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMAYA_ENABLE_HIP=ON -DMAYA_ENABLE_CUDA=OFF \
  -DMAYA_NATIVE_EXPERTS=ON -DMAYA_PREFILL_MMQ=ON -DMAYA_BUILD_TESTS=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" -DCMAKE_PREFIX_PATH="$ROCM" \
  -DMAYA_GGML_DIR="$PWD/third_party/llama.cpp"
nice -n 19 ninja -C build-bl45 maya

# arm 0: the defaults (PROP off) - short chunks: a small --prefill (or SAGUARO_GLM_PREFILL_CHUNK)
# under the state's chunk (e.g. 2048 with the context sized for more), so S->T > T every chunk; the
# CPU lane must take experts for PROP to fire (SAGUARO_GLM_PREFILL_CPU_GATE low enough for the box -
# the live configs run 1, docs/DIVERGENCE.md item 4)
SAGUARO_TEST_EXE=$PWD/build-bl45/saguaro-glm \
  python -m serve.server --config <mortar GLM single-GPU config> --port 8091
# arm 1: PROP on - same config, same prompts
SAGUARO_TEST_EXE=$PWD/build-bl45/saguaro-glm \
  SAGUARO_GLM_PRESTAGE_PROP=1 \
  python -m serve.server --config <mortar GLM single-GPU config> --port 8092
```

Per arm, from the engine's own log: the `glm prefill: N tokens in ... ms (... tok/s), ... chunk(s)` line
(glm_prefill.cu:5242) for the short-chunk reads - PROP's claim is a faster short-chunk read where the
160-expert burst idled the CPU lane - and decode unchanged (the ring serves prompts only). Tokens may
differ between the arms on the short-chunk reads (the resident/CPU split moves - a planning choice, as the
SETTINGS row says); a full-chunk read (T >= min(S->T, 12288)) must be unchanged - the scale is a no-op
there. Optional second axis, the plan's other switch: `SAGUARO_GLM_PREFILL_CPU_BASE=1.0` (with
`SAGUARO_GLM_PREFILL_CPU_ROW_MS` at the box's known per-row cost) on the same reads.

## Open questions

1. bl44 (glm-cpu-row-timed) was to precede this on the same lines, but its branch
   `saguaro/q1-bl44-glm-cpu-row-timed` carried no commits at this writing (it points at the base
   `ee8f483c3`). If bl44 lands first with upstream's `(rep ? 1.0 : S->kappa)` / `glmpf::lane_first` shape,
   the two `cpu_base` sites here need the same treatment on the new lines (upstream's diff has three
   sites; this tree has two).
2. PROP fires only where `cpu_lane(il)` is true - on mortar that needs the gate to pass
   (`SAGUARO_GLM_PREFILL_CPU_GATE`, default 2; the live configs run 1). With the lane shut, PROP is inert
   by design (there is no CPU lane to idle).
3. Whether the floor 24 and the 12288 denominator suit mortar's shapes is the card batch's number; upstream
   measured none in the PR (opt-in, default-off).
4. CHANGELOG: the plan names only the two SETTINGS rows, so no CHANGELOG line was added - the 1.4 release
   notes can carry it at merge (as with bl42).

## House notes

- Committed per the plan (`58945dd1a`), `git add` naming the files only; no attribution lines.
- This report force-added past the shared `info/exclude` that names `REPORT-*.md` (the house way for the
  task's report, per the run's instructions, which win over the plan's "never commit REPORT/PLAN" rule);
  the PLAN file stays uncommitted per the plan's rule.
- `scratch/` holds the build (`scratch/build-bl45`), the upstream diff (`upstream-6c84efc66.diff`), the
  configure/build logs and the bl42 report reference - all gitignored, none committed.
- No GPU run, no engine run, no path outside the worktree touched (the one exception the plan's rules
  name: `/usr/local/cuda-13.1/bin/nvcc` for the compiler).