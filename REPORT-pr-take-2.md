# PR-TAKE-2 (1.2.5): the seven upstream PRs pr-eval-2 marked TAKE NOW, ported to dev

Base: `saguaro/qfn-first` @ `fba6d7e02` (the tip fetched before the work - dev did **not** move during this pass,
`git fetch saguaro saguaro/qfn-first` said so, so the plan's s8/g12 "merge dev in" case never arose; their branches
exist upstream of dev but are not in it). Upstream = `origin` (mw00/project-maya); every `git fetch origin pull/<n>/head:pr-<n>`
was run (the refs were already current, each fetch a no-op). Nothing was pushed. One commit per PR, in the report's
apply order, message `upstream #<n>: <what> (port)`:

| # | PR | Commit | How it landed |
|---|----|--------|---------------|
| 1 | #1241 CMake CUDA-arch order | `bf182cc8b` | `git apply` clean; the default now set before `enable_language(CUDA)` at `CMakeLists.txt:87` |
| 2 | #1355 hy4 streamed_pipe lane lock | `fcd1b389b` | `git apply` clean (10 lines); the `pp_lane_mu`/`pp_live` pair dev already carries at `hy4_model.cu:812-813` now guards all three lane calls (`:8138`, `:8192` new, `:8476`) |
| 3 | #1382 ds4 staging-copy wait order | `d3ae3f5b8` | manual 6-line port at `ds4_model.cu:6654-6660` (context moved +412): `cudaEventSynchronize(c.filled[half])` now before `cudaStreamWaitEvent(c.cs, c.freed[half])`, the combined conditions split into `reuse`/`use_stage` exactly as upstream |
| 4 | #1371 second half | `90f9c1d8d` | `git apply --reject`: hunks 1,3,4,5,8,9,10 landed clean (offsets +86..+673); hunk 2 (`kv_load_mu` decl) and 6/7 (the `caches` locks) by hand - see below. `tests/hy4_tp_summer_test.cpp` taken whole, its CMake block added by hand after `hy4_snap_test` (`CMakeLists.txt:288-294`), the `.github/workflows/tests.yml` step applied clean. The `hy4_tp.cpp` hunks were NOT re-applied - dev carries them (`78520a49a`) |
| 5 | #1381 ik2 skip pinning GPU-1 experts | `611567283` | manual port at `ik2_main.cu:10120-10136` - see below |
| 6 | #1395 serve tool-call ids/names | `70285712b` | adapted to our `frontend.py` (our adapters have no `glm_dsa` parameter - upstream's GLM-5.3 id wiring never came to dev): an `inkling` keyword alone passes a call's `id`, a result's `tool_call_id` and a tool message's `name`; the five `server.py` call sites pass `inkling=getattr(svc.template, "inkling", False)`; our `inkling_messages` already keeps the keys through (plain dict copies); our `tools/ik2/chat_template.jinja:51-64` already consumes them. Tests: upstream's `ToolRoundTrip` + `ToolRoundTripHttp` classes, with the GLM-5.3 paragraph of `test_other_models_as_before` dropped (no `glm_dsa` here). `docs/INKLING2.md` hunk applied clean |
| 7 | #1386 pack_gguf `--engram` | `b342d17ab` | `git apply` clean - tool + new `tools/test_ds4_pack_gguf.py` |

**#1307** (`--pin-experts`): pr-eval-2's verdict is **LATER**, so per the plan it is left alone.

## The manual ports, in the detail a reviewer needs

**#1371** (hunk 2, 6/7): hunk 2 is the one line `std::mutex kv_load_mu;` after `bool kv_said` (`hy4_model.cu:1693`) -
upstream lands it at fuzz 2 because our G3 comment block sits between `kv_host` and `kv_said`; the line itself is the
whole change. Hunk 6: `std::lock_guard` at the head of our elastic `kv_host_rows` (`:4090`) - its G3 body (arena open,
the NOTE info push) is now all under the lock, which is what upstream's comment ("guards kv_host / kv_said / spill
setup and info pushes during parallel layer load") asks for. Hunk 7: our `kv_said` INFO block moved out of
`kv_host_rows` into `caches` (`:4338-4361`) in the G3 rework - the upstream nesting is NOT a nested lock (hunk 6 is
`kv_host_rows`, hunk 7 is `caches`, verified against `pr-1371`'s file at `:3671`/`:3690`); it wraps our G3
lazy/eager version of the line, re-indented, lock held for the `kv_arena` scan too. The moved `x16_*` fields read as
one block: `Gpu::x16_multi/x16_made/x16_ld/x16_T/x16_k` at `:565-568` beside the `xh16` they describe, the
`Model::Impl` members gone, every use `gp.`-prefixed (`:5631-5638`, `:5673-5678`) - each TP member's thread now keeps
its own last-F16-rows bookkeeping.

**#1381**: at the head of the `if (g_off_want && d == 0)` block (`ik2_main.cu:10120`): the `tab_blob`/`tab_sc` loop
moved up from the old site after the dense-matrix check (so `two_setup`'s `off_tables` has tables to write), then
`if (pin_later && g_two.want) { two_setup(M, EC, off_value); two_early_done = true; }` before the pin pass, and the
nopin line gained `|| (g_two.on && g_two.own[...])` (our name for upstream's `g_held`; ours is a 0/1 per expert,
which is what the pin pass needs). The late site became `g_two.want && (two_early_done ? g_two.on : two_setup(...))`.
`pfx_reserve` does not exist in dev (it is v1.1.86 machinery u84a/u84c never carried) - there was nothing to move
with it. Checked before porting: the early `two_setup` reads only the tier plan (`EC.loc`, final by `:10119`), copies
GPU 1's experts through `EC.copy_in`, which with every `nopin` still 1 (`:9438`) reads the files' mapping - works
before any pinning; its `off_tables` snapshot uses the now-allocated tables and makes the later `off_tables` at
`:10305` a no-op with identical content; GPU 1's room figure is unchanged (GPU 0's few MiB of tables do not move
GPU 1's `mem_info`); nothing between the old and new sites keys on `g_two.on` (the lane and `lend_init` gate on
`g_two.want` and stay off exactly as before); the p125u give-way (`kv_take`) and elastic start (`:8703`) run on
`g_two.want`, not `.on`, and are untouched. The runtime never reads the now-unpinned host slots: the tables say
`kHeldElsewhere` and `two_send`/`two_take(_win)` answer those picks on GPU 1 - verified for the token path
(`:4108`, `:4253`) and the window path (`:5288`, `:5315`); the lane fetch sites (`:4115`, `:4140`, `:4699`) and the
dynamic-cache ones (`:5255`) are gated off under `g_two.want`.

## Files changed (vs base)

`CMakeLists.txt`, `.github/workflows/tests.yml`, `src/hy4/hy4_model.cu`, `src/ds4/ds4_model.cu`,
`src/ik2/ik2_main.cu`, `serve/frontend.py`, `serve/server.py`, `serve/test_inkling2_frontend.py`,
`docs/INKLING2.md`, `tests/hy4_tp_summer_test.cpp` (new), `tools/ds4/pack_gguf.py`,
`tools/test_ds4_pack_gguf.py` (new). `serve/qfn_engine.py` untouched and verified: the extractor re-run
(`tools/saguaro/extract_qfn_engine.py`, 153 definitions) leaves it byte-identical - `serve/server.py` is the shared
server, not the QFN engine's source. No hand commit to any generated file.

## Build (new dir `scratch/take2-sm75`, CUDA 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`)

- configure rc=0 (with `-DMAYA_BUILD_TESTS=ON`; the default is off here because `tests/CMakeLists.txt` does not exist)
- `saguaro-ik2` rc=0, `saguaro-hy4` rc=0, `saguaro-ds4` rc=0; zero errors; the only warnings in the touched files are
  pre-existing (`hy4_model.cu` "control reaches end" at `:8222` / unused `ffe` at `:8294` - untouched streamed_pipe
  and TP code shifted +4 lines; `ik2_main.cu` unused `g_apu`/`Shards::num` - older lines). `ds4_model.cu`: none.
- HIP syntax check: **not possible in this fence** - no ROCm/hipcc here (`/opt/rocm` absent), and a stub-header pass
  only pays for new HIP-only code: none of the seven ports adds any (a mutex guard, a wait reorder, two reorderings
  and a nopin condition, all plain C++/CUDA-HIP-portable calls already used at those sites). The eval pass ran no
  build either; the HIP build lands with the s8/g12 merges on the card box.

## Tests, run one at a time

| module | result |
|---|---|
| serve.test_inkling2_frontend | **34 OK** (was 23; the +11 are #1395's `ToolRoundTrip` 8 + `ToolRoundTripHttp` 3, incl. the three-API HTTP round trips asserting `<\|message_tool\|>get_weather` reaches the engine) |
| serve.test_server | **213 OK** |
| serve.test_tools | **29 run, 1 ERROR - pre-existing**: `JsonMode.test_schema_reaches_the_model (template='tools/ds4/chat_template.jinja')` fails identically at the base `fba6d7e02` (verified in a throwaway worktree at the base, then removed) - not this branch's |
| hy4_tp_summer_test | PASS (also compiled+run CI-style standalone before the commit) |
| hy4_plan_test / hy4_ring_test / hy4_elastic_test / hy4_pstream_test / hy4_snap_test / hy4_populate_test | all ok |
| ik2_plan_test / ik2_tier_test | ok / ok |
| ds4_pcie_test / ds4_engram_reader_test | passed / all checks passed |
| tools.test_ds4_pack_gguf (#1386's test) | **8 OK** |

Card checks were not run (no GPU in this fence) - they are the report's listed follow-ups, restated below.

## What can change answers (the KL question)

- **#1395 - yes, on purpose**: tool-loop turns get a different prompt (the tool result's header now carries the
  tool's name), so Inkling answers to follow-up turns change - the fix. The card must first render a two-call round
  through the GGUF's OWN template (below).
- **#1371 - removes answer instability**: under `--tp 4` the shared `x16_*` bookkeeping could let one member's thread
  feed another's F16 rows to cuBLAS mid-load - an answer-corrupting race; after it the answers are the deterministic
  ones. No deterministic answer moves.
- **#1241, #1355, #1382, #1381, #1386 - no**: build-time-only / inert-unless-flagged / wait reorder ("exact" upstream,
  and our staged CPU-lane copies read the same bytes) / same bytes pinned differently / a packer used only when
  repacking. One caveat on #1381: `--gpus 2` is refused on HIP by default (`ik2_main.cu:7995`); if someone forces it
  there (`SAGUARO_IK2_RUN_ANYWAY`-style), the HIP short-prompt `rg_off` path (`:7215`) gathers every pick from
  `g_offs.host[l]` with no held check and would now read GPU-1-held slots that are no longer committed - upstream has
  the same shape; noted below rather than fixed, to keep this a clean port.
- Host-memory rule (P125z2): nothing unregisters or frees a range a queued GPU copy may still use. #1382 moves a
  host-side WAIT earlier (the same class of hazard, fixed in upstream's direction); #1381 stops pinning pages that
  nothing ever queued a copy from.

## Open questions

1. **#1395, the GGUF's own template** (pr-eval-2's open question 3, still open): the repo copy
   (`tools/ik2/chat_template.jinja`) consumes `name`/`tool_call_id` and the new tests prove the plumbing, but the
   card's Inkling GGUF carries the conversion's template, which "differs" (docs). Before claiming the gain, render a
   two-call round through the GGUF's template and check the result header gains the name.
2. **#1382 card test owed**: a long prefill with the CPU lane on the 9070 XT - no `copy_ahead` minute-waits, answers
   unchanged (the author's notes say a long wait can still recur from another cause; the buffer-dependency fix
   stands).
3. **#1381 card test owed**: `--gpus 2` load on two T4s - the pin pass shrinks, the "experts in pinned memory" line
   drops by GPU 1's share, answers identical; note the "the %.1f GiB the tier holds not in RAM" clause now also folds
   GPU 1's share into the delta (upstream wording kept).
4. **#1371 card test owed**: repeated `--tp 4` starts + first-prompt answers (the Summer test covers its mechanism
   on CPU; `kv_load_mu`'s load race only shows on the card).
5. **serve.test_tools' pre-existing failure**: `test_schema_reaches_the_model` with `tools/ds4/chat_template.jinja`
   - broken at the base `fba6d7e02` already; which of the recent serve rounds broke it is for dev to bisect.
6. **#1381 on forced HIP `--gpus 2`**: the `rg_off` short-prompt gather reading unpinned slots (above) - leave,
   guard, or wait for the HIP two-GPU preview to exist at all?
7. **CI coverage**: `tests/CMakeLists.txt` does not exist in dev, so `MAYA_BUILD_TESTS` defaults OFF in a plain
   `cmake -S . -B build` - the new `hy4_tp_summer_test` needs the flag on (the workflows build steps compile it
   directly, as upstream's does).
