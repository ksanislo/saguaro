# REPORT-gh8-glm-elastic-grow - GitHub issue #8: GLM on 2x P40 fails "glm elastic: CUDA0 context budget (109 MB) is used up" on a 35-37K prompt

Base: dev at 39e2655b4f (1.3.6-dev), branch `saguaro/q1-gh8-glm-elastic-grow`. No GPU was run, no engine started,
no `nvidia-smi`: the cards serve other work. Everything below was verified by reading and by CPU-only builds and
checks; the card runs are listed in §5 for the manager.

## 1. The issue, verified against the code

Issue #8 (read with `gh issue view 8 -R ksanislo/saguaro`; #10/#11 for the workaround numbers): Saguaro 1.3.4
(commit 372b3e413), 2x Tesla P40 24 GB, GLM-5.3-Flash Maya-S24 and Maya-L, `--gpus 0,1 --context 131072
--no-vision`, the setup's config defaults (`--expert-cache auto`, `--kv-streaming on`, `--vram-reserve-mib 1024`).
Both load and pass `--bench` (short prompts); every 35-37K-token prompt fails ~84 s into reading with

    the engine reported an error: glm elastic: CUDA0 context budget (109 MB) is used up
    done: 0 tokens in 84 s (0.0 tok/s) (error, cancel=False)

with no hand-over logged, while the load line said "the state reserves 131072 tokens: 0.22 GB fixed, the context
caches backed as written out of 0.12 GB" (CUDA0) and the expert pool was 17.86 GB on CUDA0. The workaround that
worked: `SAGUARO_GLM_ELASTIC_KV_GB=1.5` + `--vram-reserve-mib 2560` (all eight 35-37K prompts then completed on
both quants, #10/#11: decode 19.5 -> 19.3 (S24) / 12.2 -> 11.9 (L), prompts 2K 123 -> 121 / 8K 179 -> 179 - no
measurable cost).

The reporter's reading checked out, line for line (the file is `src/core/glm_multi.cu`, not `src/glm/`):

- `seq_reserve_all` (then at :619-639) asked the pool before growing:
  `if (el_backed_ + more > el_budget_ && !pool_give(el_backed_ + more - el_budget_, err)) ...` - the up-front
  reservation (the scheduler's `ctx_reserve`, generate.cpp:3905-3924, after `multi_drain()`) extends the budget
  from the expert pool when it runs short.
- `seq_grow` (then at :841-890) did not: its per-granule loop (:871-876) refused with
  "glm elastic: CUDA%d context budget (%d MB) is used up" the moment `el_backed_ + e.gran > el_budget_` - the
  exact string of the issue, and the only place that string existed (grepped: nothing else in src/, docs/,
  serve/, engines/, tests/, tools/ names it).
- The pool is on by default: `elp_on = elp_env == nullptr || atoi(elp_env) != 0` (glm_model.cu:3936), and the
  elastic pool is allocated whenever elastic is on and the switch is not 0 (glm_fast_path.cu:1977-1985).
- The budget is a base by design: `el_budget_ = kv ? atof(kv)*1e9 : elp_on ? min(whole, 250 MiB) : whole`
  (glm_model.cu:3937), the comment above it (:3931-3932) reading "with the elastic expert pool (default) a
  little - the contexts take expert slots beyond it". docs/SETTINGS.md's `SAGUARO_GLM_ELASTIC_POOL` row promises
  "when the budget is short the coldest layer tops give their slots to the contexts" - on the grow path that
  promise was not kept: the grow every prompt read (`prefill_begin`'s whole-prompt back, glm_prefill.cu:4597;
  `prefill_half`'s per chunk, :2198) and every decode step (`fast_layers`, glm_fast_path.cu:8081/:8451) runs
  through `seq_grow`, which refused instead of borrowing.

The two quoted figures are one number: the load line prints `el_budget_ / 1e9` with `%.2f` ("0.12 GB") and the
error prints `el_budget_ >> 20` ("109 MB"); both hold only for `el_budget_` in [115.0, 115.34) MB (109.7-110.0
MiB). The error's figure being the BASE budget (not a larger one) also confirms the bug's shape: `pool_give`
never ran before the failure - had it, `el_budget_` would have stood above the base (it only ever grows there,
glm_multi.cu:545) and the error would have named a bigger number.

## 2. Why the budget is ~115 MB on this setup ("why 109 MB")

- `SAGUARO_GLM_ELASTIC_KV_GB` unset and `SAGUARO_GLM_ELASTIC_POOL` unset (the setup writes neither -
  saguaro.py's GLM config is `--glm-pack ... --max-context 131072 --expert-cache auto --prefill auto
  --kv-streaming on`, plus `--vram-reserve-mib`; write_config, saguaro.py:5593-5598) -> pool ON ->
  `el_budget_ = min(whole, 250 MiB)` (glm_model.cu:3937).
- `whole = floats * sizeof(float) - state_bytes_` (glm_model.cu:3935) = the static layout's bytes minus the
  elastic layout's fixed bytes = what the reservation grows: the per-DSA-layer latent regions (the fixed parts
  common to both layouts - the residual pair, the indexer key/gate rings at `ik_ring` = 8256, the KDA states, the
  snapshot, the open-pool block - cancel; the indexer-pool grow region is NOT counted, because the static fast
  layout carries the pooled keys in a side arena, `pool_side`, glm_model.cu:3837-3838).
- `--kv-streaming on` (the setup's default; generate.cpp:6040-6042 -> `SAGUARO_GLM_KV_RESIDENT=32768`) makes
  the latent regions the resident RING, not the whole context: `kv_resident_cells` = 32768 positions
  (glm_model.cu:882-889; a context of 32768-or-fewer is not streamed), so each latent region's capacity is
  `kv_lora * 2 bytes * 32768` = 32 MiB a DSA layer at the default geometry (kv_lora 512, fp16), not the
  131072-position whole. `whole` is therefore the ring's capacity minus the snapshot block - ~115 MB on the
  reporter's CUDA0, under the 250 MiB cap, which never engaged: the budget IS the part's whole context-cache
  capacity here.
- The design intent (glm_model.cu:3931-3932's comment, SETTINGS.md's row): with the pool on the base is "a
  little" and the pool extends it on demand. The fix (§3) makes that true on every grow path. The workaround
  worked by raising the base itself (`SAGUARO_GLM_ELASTIC_KV_GB=1.5` -> 1.5 GB, more than a 35-37K prompt and
  its answer need, so the grow never hit the ceiling).
- NOT reproduced to the byte: the exact per-part layer split behind ~115 MB. The split is the engine's auto one
  (priced by memory bandwidth, free VRAM, the pool's floor and a prompt chunk - glm_model.cu:2130-2249), and the
  released GGUF's real metadata (the `attention.head_count_kv` layer pattern included) decides the DSA/KDA counts
  per part; the issue's attached `saguaro-report-s24.txt` (which carries the split and the load lines) could not
  be fetched here (`curl` is refused in this session; `gh issue view` works and the issue body carries the
  figures above). An open question for the manager, who has the report file and the cards (§6.1).

## 3. What changed

One helper both grow paths call, the pool giving exactly what the reservation would have:

- `src/core/glm_memory.hpp:445-453` - `glmfast::el_pool_short(backed, more, budget)`: the rule's pure
  arithmetic - the exact shortfall `backed + more - budget` when that passes the budget, 0 when it does not
  (the pool is not asked, and the size_t difference can never underflow: the guard is the 0). Mirrors the bytes
  `seq_reserve_all` already asked `pool_give` for (`el_backed_ + more - el_budget_`).
- `include/maya/core/glm_model.hpp:1008-1011` - `Glm5Model::el_grow_room(size_t more, std::string& err)`
  declared beside `pool_give`.
- `src/core/glm_multi.cu:553-563` - `el_grow_room` defined (VMM branch, after `pool_give`): the budget covers
  `more` more bytes, else `pool_give(short)`. `pool_give`'s existing "glm elastic: CUDA%d layer %d gives %d
  expert slots (%.0f MB) to the contexts: %d left" line (:547-548) is the logged hand-over the issue found
  missing - it now fires on the grow paths too. No new log line was added: the hand-over names device, layer,
  slots and MB already, and a second line per borrow would only add noise.
- `src/core/glm_multi.cu:640` - `seq_reserve_all` asks through the helper (the same bytes it asked before;
  `pool_give` is still asked only when short, `err` untouched when the budget covers).
- `src/core/glm_multi.cu:883-887` - `seq_grow`'s per-granule refusal becomes the same ask: where the budget has
  no room for the granule, the pool gives it; the refusal stands only where `pool_give` could not give, whose
  errors now end the request instead - "no expert slots left to give a context" (:536, the layer tops at the
  floor: `n_exp_used + kSpares + 2`) or "the contexts' budget is used up (no elastic expert pool)" (:504,
  `SAGUARO_GLM_ELASTIC_POOL=0` or no pool). The pool-off budget is the whole context cache
  (glm_model.cu:3937), so its ceiling is rare (several sequences sharing it, or the indexer-pool region growing
  past `whole` - §6.2); the new message says there is nothing to borrow, where the old one said only the size.

Behaviour preserved: with the budget covering, no pool call and no `err` touch (both paths, as before);
`pool_give`'s preconditions, locking and give amounts unchanged (one caller now, the helper); the non-VMM build
untouched (`seq_grow` returns true early, `seq_reserve_all` delegates; `el_grow_room` is defined and called only
under `GLM_VMM_HERE`, so no stub is owed). The load-time ring-floor grow (glm_model.cu:3951) runs before the
elastic pool exists (`elp_` null) - if its ~4 MiB-a-layer floor ever exceeded the budget the error is now
"no elastic expert pool" instead of "is used up"; unreachable in practice (§6.3).

### Safety of lending from `seq_grow` (the precondition question)

`pool_give`'s comment ("the caller has nothing in flight on this part; a prompt is not being read beside it")
describes `seq_reserve_all`'s drained callers. `lend_slots` (glm_prefill.cu:1906+) is what makes a lend safe
anywhere, and it is already run at every read's start (`prefill_lend` -> `lend_tail`, :1791/:1836): it holds
background moves, retires the tier's copies and metadata (`cudaStreamSynchronize(F->copy)` + `fast_boundary`,
which also syncs the read's stream `F->pf_cs` = `S->cs` while a background read holds `pf_bg`,
glm_prefill.cu:6861-6866), waits the routes, requires `bg`/`draining` empty, moves the lent slots' experts out
under `F->mu`, and updates the device tables (synced) before `pool_give` unmaps the granules (:543-545). The new
callers run on the threads that own those paths:

- the decode thread: `fast_layers`' per-token grow (the previous token's work retired - `multi_take` waited its
  `ev_done`), `prefill_begin`'s whole-prompt back ("the caller's thread, nothing else on the parts",
  glm_prefill.cu:4518), and a foreground read's per-chunk grow (the next chunk's `embed` syncs `S->cs` first,
  :4934, retiring the part's prior chunk);
- the Reader thread: `prefill_half`'s per-chunk grow during a background read - `pf_bg` is set for it
  (glm_prefill.cu:4672), so `fast_boundary` syncs the read's stream; a split's pipelined parts work on their own
  devices and streams.

`el_grow_room` under `seq_grow`'s `el_mu_` adds no lock cycle: `el_mu_` is taken by `seq_activate` / `seq_grow` /
`seq_release` alone (glm_multi.cu:810/:865/:1041), and nothing takes it under `F->mu` (grepped). `pool_give`'s
unlocked `el_budget_` writes are as they were (`pool_give` / `pool_take_back` never held `el_mu_`; the grow's
read of it under `el_mu_` is unchanged). The one residual window - a background read lending while a concurrent
decode (SAGUARO_GLM_SEQS>1) queues `F->cs` work between `fast_boundary`'s sync and the table update's - is the
shipped code's own (`prefill_lend` runs the same lend at every read's start with a decode beside it); this fix
does not widen it, and the decode-path caller lends on the decode thread itself, where no new decode work can be
queued mid-lend. Card confirmation is the manager's (§5).

## 4. Files, tests run, results

Changed (committed): `src/core/glm_memory.hpp`, `include/maya/core/glm_model.hpp`, `src/core/glm_multi.cu`,
`tests/glm_memory_test.cpp` (2cd4542a86); `CHANGELOG.md` (e109eb862f, one bullet under the first 1.3.6 section,
the issue credited in the title; the pre-existing duplicate empty 1.3.6 header left as it is, per the earlier
notes). This report: force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way; the
PLAN stays uncommitted per the plan's rule.

The plan's "unit/CPU test of the budget rule if one exists": no test of the rule existed (the grow lives behind
CUDA/HIP VMM in glm_multi.cu); the rule's arithmetic now has one - `tests/glm_memory_test.cpp`'s
`check_el_pool_short` (:178-200, called from main :293): it fits / exactly the budget / one granule over / a big
ask over a full budget / the zeros / the reporter's 109 MiB shape / large real values / a walk of `backed` x
`more` against a 2 GiB budget (the shortfall is exactly `backed + more - budget`, 0 or short, and never more
than the grow owes while the budget covers).

Run, CPU only, one at a time, final tree:

- `glm_memory_test` - `g++ -std=c++20 -Wall -Wextra -I include tests/glm_memory_test.cpp` (the CMake target's
  own shape, CMakeLists.txt:1956-1958, plus the house's stricter warnings): "GLM memory policy checks passed
  (CPU only)", rc 0, the new block included. (First draft caught my own wrong expectation - `109M + 1 > 109M`
  is short by 1, not 0 - fixed before the commit; the committed tree passes.)
- `glm_multi.cu` compiled: `nvcc 13.1 -c -arch=sm_75 -std=c++20 -I include -I src/core -I scratch/synchk`, rc 0
  (the house stub `ggml.h` under `scratch/synchk/`, uncommitted - the tree has no vendored ggml at HEAD; CUDA
  13.1 dropped `compute_61`, so the P40's sm_61 compile is the manager's, §5). Compile only - no device code ran.
- `tools/check_hip_compat.py`: rc 0 ("every CUDA name and header the HIP build compiles has a mapping, no
  inline PTX, and no void* arithmetic"). `tools/check_pre75.py`: rc 0 (181 sources).

Not run (not the plan's named modules, or not runnable here): the full ctest suite; `test_settings_doc` (no
switch or SETTINGS.md row changed - the `SAGUARO_GLM_ELASTIC_POOL` row already describes the behaviour the fix
makes true); `mtp_rows_test` (untouched); the HIP compile of the VMM branch (no ROCm on this host -
`check_hip_compat`'s source scan passes and the change adds no CUDA-only names; the real compile is the
manager's, §5).

## 5. Left to the manager (GPU)

1. The issue's reproduction on the 2x P40: Maya-S24 and Maya-L, 131072, the setup's own config (no workaround
   env): the 35-37K prompts should complete, with the "glm elastic: CUDA%d layer %d gives %d expert slots
   (%.0f MB) to the contexts" hand-over logged before each completes (the issue's "No such hand-over is logged
   before the error" answered), and `--bench` unchanged (the workaround measured free there, #8/#10/#11).
2. The sm_61 (P40) build - CUDA 12.x here (13.1 dropped `compute_61`); `check_pre75`'s source scan passes and
   the change is host-only C++ (no new device code), as the X7.2 commit's note said of its own.
3. The HIP build with `SAGUARO_GLM_HIP_VMM` (the VMM branch under the HIP shim) and a HIP card run.
4. The refusals that remain: `SAGUARO_GLM_ELASTIC_POOL=0` at the ceiling ("no elastic expert pool"), and the
   pool at its floor ("no expert slots left to give a context") - both still end the request, by design.
5. The give-back after a conversation ends (`pool_take_back` / `idle_trim`, glm_multi.cu:566+, generate.cpp's
   `idle_trim`): the budgets that grew by borrowing now have slack to return - unchanged code, newly exercised.
6. `SAGUARO_GLM_SEQS>1` with a background read beside a decode: the lend's retirement window (§3's last
   paragraph) - the shipped `prefill_lend` exposure, worth one card check.
7. The exact-109-MB reproduction (§6.1) from the attached report.

## 6. Open questions

1. The exact composition of CUDA0's ~115 MB budget (the auto-split's layer bounds and the released GGUF's real
   metadata - the issue's attached `saguaro-report-s24.txt` carries both; not fetchable here, §2).
2. `whole` excludes the indexer-pool grow region (the static fast layout keeps the pooled keys in a side arena,
   glm_model.cu:3837-3838): with `SAGUARO_GLM_ELASTIC_POOL=0` a single long conversation can still exhaust the
   base budget (the region grows at `idx_key * 4 / idx_kpool` = 128 bytes a position a DSA layer past it). Out
   of this plan's scope (it asked to check the budget, not reshape it); with the pool on - the default, and the
   issue's setup - the pool now covers it on every path.
3. The load-time ring-floor grow (glm_model.cu:3951) precedes the pool's allocation, so its (unreachable in
   practice) refusal names "no elastic expert pool" rather than the budget's size (§3).
4. Whether the manager wants the hand-over echoed once per `seq_grow` call (it is logged per pool give today,
   which is per borrow in practice - `pool_give`'s first give covers the ask and rounds up to a granule); no
   line was added, to keep the log as the issue's own quotes read it.
5. The pre-existing duplicate empty "### Saguaro 1.3.6 (unreleased)" header (CHANGELOG.md:22 and :26 at base,
   :22 and :27 now) is still there - the new bullet is under the first, as the earlier notes disclosed.

## 7. Compliance

No GPU: no CUDA/HIP test binary, no engine, no `nvidia-smi` (the nvcc invocation is `-c`, a compile; the cards
were not touched). Worktree only: every path relative; temp files under `scratch/` (the ggml stub, the test
binary - both gitignored); nothing outside read, listed or written (`gh issue view` for #8/#10/#11 is the plan's
own instruction; `curl` was refused and not retried). No sub-agents; one request at a time. `serve/qfn_engine.py`
untouched (the generated-file rule not engaged). Commits: 2cd4542a86 (fix + test), e109eb862f (CHANGELOG), this
report force-added; no Co-Authored-By / Claude-Session / Assisted-by lines.