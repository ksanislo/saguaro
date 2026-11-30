# REVIEW-RESULT - E1 (1.2.6) ERNIE-5.5-Flash on saguaro-ds4

**FIX-FIRST** - the merge does not compile: `nvcc` (the build's own sm_75 flags) fails on `src/ds4/ds4_model.cu`
with 5 errors at 4 sites, and the build the plan's step 5 asked for never happened. The Python half is good work and
passes; the C++ half needs one round of fixes. Nothing here is a design problem - all four break sites are conflict
resolutions that dropped a line or kept an upstream line our fork has no backing for.

Reviewed: `git diff fba6d7e02..HEAD` (4 commits: `1aacefe26` step 1, `24a6decc6` the merge of `pr-1360`=`ed83c7f91`
as second parent, `35cc69a3e` step 2b, `60b855b12` step 3).

## BLOCKER - the engine does not build (plan step 5 unmet)

1. **`src/ds4/ds4_model.cu:3873-3879` - `read_mx_file`'s loop lost its closing brace.** Both parents end the loop
   before `return true;` (`fba6d7e02:src/ds4/ds4_model.cu:3686`, `ed83c7f91:src/ds4/ds4_model.cu:3517`); the merge
   kept dev's brace-less loop body and the PR's braced one, leaving the file one `{` short (my checker: base net 0 →
   HEAD net +1; every other changed C/C++ file balanced). Compiling HEAD's file as committed (`scratch/review/head_src/`,
   the flags from `scratch/c-sm75-e1/build.ninja`) gives `error: qualified name is not allowed` from :25832 to the end -
   everything after the function falls inside `read_mx_file`. Had it compiled as written it would also have been wrong
   at run time: `return true;` sits *inside* the `for (r = 0; r < 3)` loop, so an expert read from the file would pull
   matrix 0 only and leave gate/up stale - and this function is not gated on `g.ernie`; it is the DS4 mover, prefetch,
   restore and verify path for every pack.
2. **`src/ds4/ds4_model.cu:7942` - `layer_state()` called, never defined.** The PR adds it just above `load_dense`
   (`ed83c7f91:src/ds4/ds4_model.cu:7209`); the conflict there kept our inline state block (:8025-8035: the window
   ring, `ring_bak`/`c_snap`/`c_rows`, `vram_tab`) and dropped the PR's function, while the ERNIE branch still calls
   it. Fix: keep the helper (it is what the ERNIE branch needs, since `continue` skips the inline block).
3. **`src/ds4/ds4_model.cu:24279` - `o.remote_part` / `o.part_from` do not exist in our fork.** Those are upstream's
   pool/two-PC options (`ed83c7f91:src/ds4/ds4_main.cpp:3857-3858`); the merge message says the part-rig "stays out",
   but `ernie_supported()`'s guard for it landed. Drop the clause.
4. **`src/ds4/ds4_model.cu:24373-24374` - `f32_to_bf16` undefined.** Upstream's private static
   (`ed83c7f91:src/ds4/ds4_model.cu:346`); our fork carries `maya::kernels::bf16_from_f32`
   (`include/maya/kernels/bf16_bits.hpp:31`, same round-to-nearest-even) and only the reverse direction here
   (`ds4_model.cu:342`). Use ours.
    With findings 2-4 patched **in a scratch copy only** (on top of the brace fix:
    `scratch/review/patched/ds4_model.cu` → `patched.o`, 4 min, no diagnostics), the file compiles clean for
    `compute_75,sm_75` - so these are the only breaks, and after them the merged engine is self-consistent.
5. **No evidence the step-5 build ever ran.** `scratch/c-sm75-e1/` has the libs but no `saguaro-ds4`, no
   `ds4_model.cu.o` - `ninja -n saguaro-ds4` still lists it as to-build. No HIP syntax check either (no hipcc in
   this environment, and nothing under `scratch/` suggests one). `REPORT-e1-ernie55.md` stops at line 80 ("appended
   below as they land"): there are no step 2b / 3 / 4 / 5 sections, so the report also does not record the plan's
   step 4 ("what 1M would take on the ernie path - the MLA layers' latent cache, the indexer keys"). That note is
   worth writing: the ERNIE caches are whole-context buffers a layer (`ds4_model.cu:24422-24423`, `dalloc`'d into
   `d.caches`), not the elastic pool's per-conversation reservations (:1836-1850) - exactly the agreement the
   report's own step-1 map (:48-55) says must be checked, and it is not addressed anywhere in the diff.

## HIGH

6. **`saguaro.py:7373` writes `--tp min(2, gpus)`; the engine refuses ERNIE with tp > 1**
   (`ds4_model.cu:7939-7941`, "one GPU a layer: `--tp 1`"). Every two-GPU PC's ERNIE setup writes a config that dies
   mid-load, and `Options::tp` defaults to 2 (`ds4_model.hpp:62`), so a hand-written or migrated config without
   `--tp` fails the same way. `ernie_supported()` (`ds4_model.cu:24274-24295`) checks `--parallel` and the geometry
   but never `tp`, so the refusal is late (per layer, after weights load) instead of at the preflight. Write
   `--tp 1` and check `o.tp` in `ernie_supported`.
7. **`saguaro.py:7374-7377` writes `--threads on` ("what makes ERNIE's prompts fast") and `--prefill-chunk 2048`,
   which the engine does not honour for ERNIE:** `ds4_model.cu:24295` forces `o.threads = false`, and :24101 says the
   chunked prompt path is "not in this build yet - a prompt goes in windows". `docs/ERNIE55.md:40` agrees (--threads
   and tp off for this model) while :42-50 and :77-79 document `DS4_ERNIE_CHUNKS` / `--prefill-chunk` with numbers.
   Either the config stops writing them or the docs say which of the two is real.
8. **The AMD claim is unverified.** `saguaro.py:7239-7241` ("read by saguaro-ds4 on any NVIDIA GPU from Volta (V100)
   on and on AMD") and `set_up_ernie`'s own words (:7430) offer ERNIE on an AMD PC (it reuses `check_pc(a,
   "deepseek", ...)` and writes `"backend": "hip"`, :7391), while `docs/MODELS.md`'s row says "NVIDIA (CUDA), Linux;
   one GPU" and `docs/ERNIE55.md:52-61` describes AMD only as the helper card. Nothing in this fence compiles the
   new device code under `MAYA_USE_HIP` (`src/ds4/ds4_ernie_rx.cu` is in no CMake target at all - only
   `tools/ds4/build_ernie_rx.sh:8` with `${ROCM_PATH:-/opt/rocm}`), so the HIP half is taken on faith. Pick one story
   and, if AMD stays in the UI text, at least the HIP syntax check the plan asked for.

## MEDIUM

9. **`docs/ERNIE55.md:44` names `MAYA_DS4_SLOT_KEEP=1`** - our engine reads `SAGUARO_DS4_SLOT_KEEP`
   (`src/ds4/ds4_main.cpp:883`) and it is already on by default (`docs/SETTINGS.md:1821`). The upstream name in our
   doc does nothing.
10. **Coverage.** Run here, one at a time: `serve.test_ernie55` **8 OK**, `serve.test_server` **213 OK** (matches the
    merge message), `ds4_iq_host_test` **ALL OK**, `ds4_cpu_prepare_stub_test` **OK** - the ds4 unit tests that build
    merge-touched code without a GPU (`src/ds4/ds4_iq_cpu.cpp`); neither reaches the new SiTU branch (`IqCpu::act`
    stays 0, `src/ds4/ds4_gguf_cpu.hpp:30-35`). `ds4_gguf_test` (which compiles `ds4_gguf.cu` / `ds4_iq.cu`,
    `CMakeLists.txt:756-758`) needs a GPU and was not run. No C++ test touches the ERNIE path (the PR adds no test
    under `tests/`), and nothing covers `ErnieRewriter`'s held-across-deltas tags or non-string parameters
    (`serve/frontend.py:1355-1358, 1389`), `opens_thinking` for ernie (`serve/frontend.py:100-104`), or the setup half
    (`tools/maya_quants.py:157-176`, `saguaro.py:7207-7462`).
11. **The working tree is dirty at handoff:** the one-line fix for finding 1 (`+ }` at `src/ds4/ds4_model.cu:3878`)
    is uncommitted. Merging HEAD as it stands ships the broken file.

## LOW / INFO

12. `serve/server.py:6699-6702`: `token_only_end` lists `qfn, glm, minimax, hy4` but not ds4-ernie, though ERNIE's
    thinking end *is* a vocabulary token (`:3622` sets `think_end_id` from `</ernie:think>`). It works as merged
    (`ErnieRewriter` emits the text mark, `test_reasoning` passes), but the comment's "a quote of the tag is text,
    not its end" rule does not hold for ERNIE.
13. `src/ds4/ds4_kernels.cu:1035-1036`: `compress_kernel` now stores `score + (ape ? ape[..] : 0.0f)` for every
    pack, so a `-0.0f` in the persisted compressor state becomes `+0.0f`. Values otherwise identical (softmax
    unaffected); worth a line in the report since it touches V4.1 state bytes.
14. `src/ds4/ds4_gguf.cu:1662`: `view()` offsets an FP8 matrix's scale pointer assuming `c0 % 128 == 0` (the
    comment) - nothing enforces the assumption; an unaligned FP8 slice would silently use a neighbour block's scale.
15. `src/ds4/ds4_model.cu:3498-3499`: dense `F8_E4M3` now routes to the new `mat_f8` for *any* pack. OFF-path change
    only for packs that were refused before (there was no `kFmtF8` at `fba6d7e02`).
16. `src/ds4/ds4_model.cu:11841, 11919-11925`: the slot's new MLA section is `8 + (l.mla ? pos*row : 0)` a layer -
    V4.1 slots grow by 8 bytes a layer too (self-consistent with `slot_load:12118`; slots never cross versions).
    `mla_layer_ids` is new (`:628`, absent at base), so `l.mla` is false for every existing pack.
17. Side card reviewed for the brief's locks/threads/stdout items: `ds4_model.cu:24113-24172` and the call site
    `:24597-24744` - one job in flight, `rx_req` release → `rx_done` acquire, the worker joined by `RxStop` before the
    contexts it uses go (`:24258-24265`), entry only when `g.ernie` (`:5751`). No new mutex, no nested acquire, every
    new line printed whole to stderr (`:24236, 24246, 24267, 24659`).
18. `src/ds4/ds4_main.cpp:4598, 4820`: the serve eos default moved from `"1"` to the pack's `m.eos()`, which returns
    `"1"` for every non-ernie pack (`ds4_model.cu:26031`) - OFF path identical.
19. Generated-file rule holds: `serve/qfn_engine.py` is not in the diff, and re-running
    `tools/saguaro/extract_qfn_engine.py` leaves it byte-identical (153 definitions, `git status` clean).
20. Report anchors are stale where the merge moved lines: `serve/frontend.py:282` → :299; the slot trio
    `:11569/:11578/:11697` → :11837/:11847/:11973; the third server hunk ":6681" → :6688-6704; the elastic pool
    ":1733-1769" → ~:1836-1850. Still exact: `CMakeLists.txt:665-668`, `ds4_main.cpp:883, 993, 1091`.
21. Step 3 is done as ordered: no "experimental" wording anywhere in the new docs/UI; `DS4_ERNIE_RX` is "opt-in" with
    the measured figures (`docs/ERNIE55.md:52-61, 105`, `CHANGELOG.md`, `saguaro.py:7460-7461`). Upstream's eight new
    files land byte-identical (`git diff pr-1360..HEAD` = 0 lines each); only `docs/ERNIE55.md` was re-worded.
    `docs/ERNIE55.md:5` and the changelog cite "#1232" (upstream's own commit trailer) while the branch says #1360.
    No logo upstream, so `serve/web/lib.js:149-150` correctly gains no ERNIE entry (name word added at :155).
22. No secrets and no paths outside the repo in the diff (the only absolute path is `${ROCM_PATH:-/opt/rocm}` in
    `tools/ds4/build_ernie_rx.sh`). The `api_key` lines at `saguaro.py:7396-7417` only carry a user's existing value
    into the new config, as the other families do; the names, never the value, are printed.

## OFF-path check (feature off) - clean, apart from 1, 13, 15, 16

`g.edim()` returns `dim` unless ernie (`:592`); `mxf/mxo` fall back to the old `mx_file/mx_off/mx_stride` and the
per-expert tables are only filled when `g.ernie` (`:1070-1072, 3765-3778`); `ex0()` is `L[0]` for every existing pack
(`:12276`); `store` skips only layers with per-expert offsets (`:9307-9309`); `set_expert_act`/`g_act` default to the
clamped SwiGLU and are set only in `ernie_supported` (`ds4_gguf.cu:1570, 1575, 1969, 2105`); `iq_args`' mixed gate/up
needs the new `two_pass` argument, default false; `act_out`/`act_split` keep their old defaults
(`ds4_iq.cu:832-840`); `Mat::sc`, `SetArgs::graw`, `IqCpu::act*` are additive fields; the FP8 dispatch is a new `f`
family (`ds4_gguf.cu:1637, 1707`) with no collision with Q8_0. Python: every new branch is behind `template.ernie` /
`maya_quants.ernie_key`, and `OutputParser`'s rewriter chain keeps the old order (`serve/frontend.py:1430-1431`).

## Run log (one at a time, all inside the worktree)

- `serve.test_ernie55` 8 OK; `serve.test_server` 213 OK.
- `ds4_iq_host_test` ALL OK; `ds4_cpu_prepare_stub_test` OK (built in the existing `scratch/c-sm75-e1`).
- nvcc sm_75 syntax/compile probes on copies under `scratch/review/`: HEAD fails (finding 1-4); working tree + the
  three scratch patches compiles (4 min, `scratch/review/patched.o`). No GPU, no servers, no downloads.
- `tools/saguaro/extract_qfn_engine.py` re-run: generated file byte-identical.
- `scratch/review/balance.py`: brace/paren deltas base → HEAD across all changed C/C++ files: one hit, finding 1.
