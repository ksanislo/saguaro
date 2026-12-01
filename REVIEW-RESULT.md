# REVIEW-RESULT - E2 (1.2.6) ERNIE-5.5 to 1M context on elastic caches

**MERGE-WITH-NITS** - the engine change is correct and the OFF paths are byte-identical, the
`el_add_mu` guards the one concurrent `Pool::add` with no nested/non-reentrant acquire and no new
stdout interleaving, the generated file is respected (`serve/qfn_engine.py` is out of the diff and
`engines/` untouched), the CUDA sm_75 artifact builds `ds4_model.cu` with zero diagnostics and the
HIP syntax check is rc=0, and all eight plan-named CPU modules re-run here one at a time match the
report (8 / 213 / 43 / 8 / 22 OK; the three `test_docs_new_engines` failures are README-only and
pre-existing since `README.md` is unchanged, and its former 4th - link resolution - now passes on
the CHANGELOG `MODELS.md` link this step fixed). What is left are NITs and the engine's inherent
fact that no CPU test can exercise `ds4_model.cu`: the card run stays the real test, as designed.

Reviewed: `git diff d11115314..HEAD` (6 commits: step 1 `4ca254476`, step 2 `a1ddf92f8` +
`fe3517954`, step 3 `324d70a05`, the comment-only `04026c9d3`, the report `5b11d0e3c`). Every line
re-checked against HEAD, not against the report's words.

## Correctness - verified, no bug

- **Elastic MLA reservations vs the whole-context buffer are the same bytes.** `mla_cache_alloc`
  reserves `m_cache` at row 1152 B ((`m_kv_lora` 512 + `m_rope` 64) x 2) and `m_ik` at 256 B
  (`ix_hd` 128 x 2), `max_rows = max_context + 64` (`ds4_model.cu:24424-24426`); the fallback's
  `dalloc(... cap*(m_kv_lora+m_rope) ...)` and `dalloc(... cap*ix_hd ...)` with `n` in *elements*
  (`dalloc` at :2934-2938 does `n*sizeof(T)` = `cap*1152` / `cap*256` B) match those row bytes, and
  match the pre-change lines byte for byte. `Pool::add` reserves address space and `grow` maps + zeroes
  granules on demand (`ds4_elastic.hpp:113-123,152-183`); `bytes_for` (ratio 1) caps at `cap`, so a
  grow never writes past the reservation.
- **The OFF path is unchanged.** `DS4_ELASTIC_CONV=0`, no virtual memory, or a card with no
  lendable tail all land on `pool == nullptr` and run the two `dalloc` calls with the original
  arguments and order; `load_layer_ernie`'s `else` branch (`:24468-24476`) short-circuits the same
  way, so nothing about the ERNIE load moved relative to `d11115314`.
- **`el_layers_ok` / `el_take_refusal` are no-ops for DeepSeek.** The only place a non-MTP layer's
  `n_exp` is zeroed is the `g.ernie` branch (`:4592-4594`), so the new `l.n_exp == 0` skip
  (`:1858`) and `l.n_exp > 0` clause (`:10808`) can only fire for ERNIE's dense layer 0 - which is
  exactly what lets ERNIE open the pool; V4.1 behaviour is untouched.
- **`bm_stride()` (`:12306-12308`) is safe both ways.** It returns the old context-wide mask when
  `g.cand_src >= 0`; the `64` floor applies only to a pack with no candidate source, where
  `cand_blocks` (the sole writer of `d.bm`/`c.bm`, `:20378`, `:23809`) is gated by `l.cand_src`
  (`= il == g.cand_src`, `:4599`) and never runs; allocation (`:4953`), the chunk layout
  (`:5886`) and the checkpoint `put` all key off the same `bm_stride()`, so they agree.
- **The no-lendable fallback covers the MLA caches too.** After `el.reset()` the reservations are
  gone, so `mla_cache_alloc(..., whole=true)` re-`dalloc`s them whole (`:5402-5403`), and the loop
  is a no-op for V4.1 (`l.mla` false everywhere outside ERNIE). The `d.caches` accounting is right:
  `el_fill` has not run in that branch (`made==0`), so subtracting `made*gran` is a no-op and the
  full whole-cache `dalloc`s restore the charge.
- **Conversation 0's own reservations are correct** because `ernie_supported` refuses `--parallel`
  (`:24300-24304`), so `o.seqs == 1`; the write guards `el_cover(sq_bound, ...)` (`:11997`
  slot_load, `:22686`, `:23397`) back *all* of conversation 0's buffers - now including the MLA
  rows - before a step writes them, and `slot_load` covers `n_pos` before `mla_slot` copies back in
  (`:11996-11997`, `:12141`), while `seq_release`'s `Pool::release(0)` gives the MLA granules back
  with the rest.

## Locks / threads / stdout - clean

- `el_add_mu` (`:1841`) wraps only the two `Pool::add` calls (`:24422-24427`); `Pool::add` reaches
  no other mutex, so there is no nested/non-reentrant acquire and no lock-order cycle. It is the
  only concurrent `Pool::add`: the source rows are added in the serial device loop (`:5031-5052`)
  before the per-device `load_dense` threads spawn (`:5170-5177`).
- No new stdout/stderr from the threaded path: `mla_cache_alloc` only sets `err` (returned, printed
  serially), and `el_open`'s one message (`:1875`) runs in that serial loop.

## Build / generated file - corroborated

- `ds4_model.cu` compiled with **zero diagnostics** at sm_75: `grep 'ds4_model.cu(' scratch/fix/e2-build.log`
  is empty (all warnings are the pre-existing #177-D of other libs); `scratch/fix/e2-build2.log`
  shows `ds4_model.cu.o` + `saguaro-ds4` relinked clean after the comment-only `04026c9d3`.
- `bash scratch/fix/hip_syntax_check.sh` -> **rc=0** here (re-run). It parses `ds4_ernie_rx.cu`
  (untouched by E2), not `ds4_model.cu`; E2's engine edits are HIP-neutral by construction (the HIP
  `Pool` stub refuses `init`, so `mla_cache_alloc` takes the whole-buffer path and `add` is dead
  but compiles) - the engine-wide HIP compile stays a ROCm box's job.
- `serve/qfn_engine.py` is not in the diff and nothing under `engines/` changed, so the generated
  file is untouched as required.

## Tests (re-run here, one at a time, on `/opt/llm/saguaro/.venv/bin/python`)

- `serve.test_ernie55` 8 OK; `serve.test_server` 213 OK; `tools.test_mem_vs_ctx` 43 OK;
  `tools.test_ds4_pack` 8 OK; `tools.test_config_names` 22 OK; `ds4_cpu_prepare_stub_test` and
  `ds4_iq_host_test` (CPU-only: `maya_kernels_cpu`) both OK / ALL OK, rc=0.
- `tools.test_docs_new_engines`: 7 run, **3 fail** - all three read `README.md` (Inkling/Hy4 wording,
  the `32` speed), and `README.md` is unchanged in the diff, so they are pre-existing at `d11115314`;
  the former 4th failure (`test_links_resolve`, the CHANGELOG `](MODELS.md)` link this step retargets
  to `docs/MODELS.md`) now passes.
- The two C++ host tests compile `ds4_iq_cpu.cpp`, not `ds4_model.cu`, so they do not exercise this
  change - their pass is regression-only (see NIT 4).

## Nits / observations (none a merge blocker)

1. **LOW (robustness) - `el_open()` is called inside `mla_cache_alloc` outside `el_add_mu`**
   (`:24420`). It is safe today because the serial source loop at `:5040` opens the pool before the
   `load_dense` threads spawn (`:5170`), and ERNIE always carries at least one compressed
   (`kv_src`) layer (a non-MLA ERNIE layer without a source is refused at `:24456`). If that
   invariant ever broke (an all-MLA pack), the first `el_open()` from two `load_dense` threads would
   race on the non-atomic `el_tried`/`el`. Cheap hardening: open the pool (or take the mutex) before
   the threads.
2. **NIT - `dense_bytes` still books whole-context MLA bytes** (`:4639`, value unchanged) for the
   layer-split estimate even though with the pool open those bytes are address space at load.
   Harmless on the single-GPU path (one GPU a layer; it only feeds a placement heuristic and the
   expert-room estimate, and over-reserving is conservative), but on a multi-GPU ERNIE at 1M it
   over-counts each MLA layer by ~1.2 GB against the split budget.
3. **NIT - `set_up_ernie`'s extrapolation note keys on a hardcoded `131072`** (`saguaro.py:7454`)
   while the menu is the `ERNIE_CONTEXTS` list; fine now, a magic number if the list changes.
4. **NIT - no test covers the changed Python surface.** No test file references `ERNIE_CONTEXTS`,
   `ernie_kv_gb`, `ernie_recommended_context` or `set_up_ernie`, and `tools.test_ds4_pack` does not
   touch `geometry()`, so nothing asserts the menu reaches 1M, the worst-case fit rule, or that
   `pack_ernie55.py` writes `max_position_embeddings`. `serve/test_dashboard.py:111-116` covers
   `trained_context_ds4` reading ds4.txt but is not in the plan's run set. `trained_context_ds4`
   (`serve/models.py:277-282`) reads the new key correctly (returns `None` for a missing/`0`/float
   value, so the slider keeps its fallback range).
5. **INFO - `serve/models.py:51` aliases `ERNIE_CONTEXTS = DS4_CONTEXTS`** (shared object), matching
   the `MM3_CONTEXTS` precedent; safe while the menus stay read-only.
6. **INFO - `CONTEXT_TESTED["ds4"] = 1048576` is per engine** (`serve/models.py:71`), so the
   dashboard's "tested" reads 1M for ERNIE where 128K was measured - the report records this
   (UI wording only).
7. **NIT - the report's closing "Commits:" list omits `04026c9d3`** (the comment-only polish commit).

## For the manager's card run (this fence could not do these - as the report lists)

1. `python3 tools/mem_vs_ctx.py saguaro-ernie55.json --contexts 32768,1048576`: RSS / pinned / GPU
   used equal within max(2%, 256 MiB) and the "a shared pool of Y MB" line equal. The pool line is
   context-independent (`el_fill` sizes it from `DS4_ELASTIC_BUDGET_MB` plus a fixed per-buffer
   slack, `:11312-11339`); the check's real crux is the context-stride **score slabs** which stay
   whole by design - `d.scores` (W x cap) plus `c.scores` (AI x cap, `AI` floored to 32 past ~512K,
   `:6013`) move ~65 MB + ~117 MB 32K->1M, i.e. ~180 MB: under the 256 MiB floor but **not** under
   2% of a 12 GB card (~240 MB), so the 256 MiB floor is what carries the PASS. Confirm the actual
   delta and that the log prints the elastic line, not "no card's expert tail can give the pool
   granules ... caches allocated whole".
2. A 1M ERNIE start (READY + VRAM equal to the 32K start), then a long conversation past the pool:
   the "elastic ... takes X MB" / "experts give X MB" lines, give-back at request end, and a kept
   conversation resuming its MLA rows through `slot_load`/`seq_release`.
3. The 1M needle beside 128K (first plain-RoPE-past-trained-length run for the MLA layers; the pack's
   YaRN factor is whatever the card's `config.json` carried).
4. `ds4_gguf_test` (GPU) and the engine-wide HIP build + hipcc device pass of the rx objects - both
   inherited from E1; the host side shares the new `load_layer_ernie` lines.
