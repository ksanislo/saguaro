# U85 - upstream Project Maya v1.1.85 + v1.1.86 intake

Coder role, 2026-11-30. Branch saguaro/q1-u85-merge, base dev at fba6d7e02 (u84c), upstream tag v1.1.86
(100 commits, 68 files since v1.1.84; merge-base de96dcbf6 = v1.1.84). Commits: `8e8a9178d` (the merge),
`e8e1eb720` (sm_75 build fixes), `21b44c198` (serve fixes + tests green). VERSION stays `1.2.5-dev`: the
upstream Inkling-2-Small setup entry is 1.2.6 work (below), so the intake did not "land clean" as the whole of it.
Rename gate `tools/saguaro/rename_upstream.py --check`: OK after the merge (its settings/logprefix/names passes
ran over the merged files; the bare `IK2_*` engine settings of the new upstream code were swept to
`SAGUARO_IK2_*` in `src/ik2` first - the gate does not rename those itself).

## What came in (upstream side)

- **Inkling 2 Mini's engine** (the bulk: `src/ik2/ik2_main.cu` +3139 lines against our HEAD):
  `--gpus N` for three to eight GPUs (`kMaxPeers = 7`: every card takes the next experts of the profile's
  order, a token's MoE goes to every card at once, `kHeldElsewhere`/`k::HeldBy` marks, one take per peer,
  `g_hold_d`); the split's misses served over every card's own link (`SAGUARO_IK2_SPLIT_FETCH`, per-peer
  `ftab`/`fl`); the part mode's window groups (`SAGUARO_IK2_PART_WIN`: `part_win_plan`, `two_send_win_part`,
  `part_win_gu`, `two_send_win_part2`, `part_win_down`, `k::part_take_win`); the prompt's prefix passes
  (`SAGUARO_IK2_PFX`, `pfx_reserve`/`pfx_init`, the layer-major reads for the 594B model - Mini's prompts are
  not layer-major and stay on GPU 0); the drafter borrow (`SAGUARO_IK2_BORROW`); the prompt pass size from
  GPU 0's measured room (`T_sup` doubling, `SAGUARO_IK2_SUP`); the hot expert cache (`SAGUARO_IK2_HOT*`,
  `hot_round`/`hot_idle`/`hot_save`); per-card caps `SAGUARO_IK2_VRAM_GB1..8`; the pin cap path
  (`SAGUARO_IK2_PIN_CAP_GB`, pinned in pieces where the system will not lock everything);
  `ik2::tier::layer_order` (`ik2_tier.hpp`) in the split's cand-sort; the two-GPU link timed at load stays
  ours (`SAGUARO_LINK_PICK`, upstream's `MAYA_LINK_PICK` name accepted as an alias - said in docs/SETTINGS.md).
- **Inkling 2 Small's data layer**: `tools/ik2/download.json`'s `small` block (IQ2_XXS-mix 150 GB, IQ1_S-mix
  129.7 GB), its names/ids in `tools/maya_quants.py` (`IK2_SMALL*`, `ik2_small_key`, `ik2_fit_size`,
  `is_ik2_mini` - the last one used by the merged serve code), `data/expert-profile-ik2small.bin`, the
  IQ2/IQ1_S kernels (`ik2_kernels.cu`, `ik2_iq_tables.h`), `ik2_draft.cu`'s `verbatim` GGUF drafter
  (`inkling2-mtp` arch), `SAGUARO_GLMD_MLA_DEC`'s `any_device` (the AMD build header fix).
- **glm-dsa**: `glm_dsa_indexer.cuh`, `glm_prompt_dsa*.cuh` + the `glm_fast.cu`/`glm_prompt_dsa_engine.cuh`
  wiring, one-pass score+select - gated per device at runtime `major >= 8` and shared-memory size, CUDA-only
  (`#if !defined(MAYA_USE_HIP)`), compile traps below sm_80: it never runs on sm_75, gfx1201 or sm_61
  (confirmed by reading `device_ok()` and the gates; the sm_75 build compiles it to traps).
- **DeepSeek**: `SAGUARO_DS4_LANE_JOBS` (#1336, off by default) and `SAGUARO_DS4_CPU_LANE_CPUS`
  (`docs/DS4_CPU_LANE_ORDER.md` arrived; both read through the tree's `ds4_env` helper).
- **Hy4**: `HY4_KV_GROW` (opt-in, opt out by unset; documented in `docs/HY4-FLASH.md`'s switch list with its
  answers-can-differ note - our `docs/SETTINGS.md` carries no Hy4 rows, upstream's does, so its row could not
  simply move; fix round); upstream's reverts came in with the merge (attn_combine,
  HC_SPLIT/RMS_SPLIT, DS4 #1375, GLM spare-wait/prestage/Windows-pin - the base->v1.1.86 diff is net-zero
  there, so they took themselves).
- **Server**: the thinking-note rewriter and streaming tool-call fixes (`serve/frontend.py`, `inkling_note`,
  `IK2_NOTE_MAX`), `IK2_HIDDEN_THINK` + `IK2_TEXT_PREFILL` in the config/prepare path, the #827 answer-cut
  error semantics (`EngineFault`), `serve/test_inkling2_nothink.py`, `tools/test_inkling2v_patch.py`,
  the inkling2v vision patch. (Round 3: the note half came in and the streaming half had not - the class kept
  upstream's docstring and scan state while `_text`'s call mode still returned `""`, so a call went out whole
  at its end as ours always did. `_stream` / `_end_call` and upstream's five tests are in now, the class byte
  for byte upstream's; the report line is true from that commit on, not at the merge. `FIX-REPORT.md`.)

## Kept ours deliberately

- **The offload lane**: our B4 dynamic-offload fast block (`g_off_dynamic`, `off_cache_plan`, `cls_moe`
  split/`g_cap_ev` fork, the look-ahead) - the window/part grafts sit inside it, not on upstream's older plan
  chain. `docs/INKLING2.md` keeps our mode-A/elastic paragraphs. Its merged upstream paragraphs arrived with
  the bare `IK2_*` names our engine never reads (the rename tool only rewrites `MAYA_`/`STRATA_`, so `--check`
  passed over them); the fix round prefixed all 29 bare occurrences (28 of them from the merged paragraphs,
  one our own leftover at the drafter-couple line) with `SAGUARO_` - the names `saguaro-ik2` reads -
  and dropped the `docs/SETTINGS.md` pointer beside `SAGUARO_IK2_PIN_CAP_GB` (our SETTINGS.md has no Inkling
  table). Said in docs/DIVERGENCE.md's rename list.
- **Two of upstream's own names, kept ours in round 3 where the merge had taken upstream's**: the engine's
  `INFO` line ends `path=%s\n` as ours always did - upstream appends `starts=1 think=1`, and this tree has
  neither the GEN `starts=` opening those words advertise nor a reader for `think=` (dev's Inkling serve
  implementation came first; upstream's serve pieces stayed deferred at U84a) - and the offload lane's
  calibration file is `~/.saguaro/ik2-offload-calib.txt` again, `~/.maya/` only read as a fallback, where the
  merge had taken upstream's `~/.maya` default (its own comment two lines from the reader still said
  `.saguaro`). Both with their reasons in `FIX-REPORT.md`, findings 1 and 4.
- **serve/models.py and serve/model_pull.py: OURS whole** - our one-server catalog; upstream's reads their
  `maya.py` tables (`maya_names`, the hy4 dfly2 sizes, `hy4_ram_gb`, `machine_gpus`), which we do not have.
  Consequence: the dashboard row carries no `ik2_size`/`ik2_verdict`/`ik2_max_gpus` fields - so the Models
  row's `ik2Fields` is OURS (models.js, restored in the fix round): upstream's reads nothing but those
  fields and went single-select for our Mini configs, dropping the two-card GPU row, `--chunk`, `--threads`
  and the `SAGUARO_IK2_KV` name, and saying "FP8, the default" (ours is f16). Its Small-aware parts come back
  with the Small entry - 1.2.6.
- **tools/ik2_fit.py: OURS whole** (byte-identical to our HEAD): our experts_gib-parameterized fit for the
  Strata packs and the T4 quant vs upstream's `model=`/`plan_gpus`/`verdict_gpus` redesign - incompatible
  APIs; the merged call sites in serve/models.py use ours.
- **saguaro.py: OURS at all 27 hunks** (+ the `--bench --compare` docstring line and `MB.other_root` call
  merged: upstream's `round_order` alternation is in the merged `tools/maya_bench.py`); then four
  upstream-reference helpers restored into the auto-merged Small-aware vision step (`ik2_small` - always
  False for now, `ik2_cfg_shown`, `ik2_man`, `IK2_SMALL_SHOWN`, `ik2_vision_model(small)`), so the setup
  compiles and refuses nothing.
- **Qwen/QFN stays ours**: upstream's qwen family rows (FAMILIES, MODEL_DEFAULTS, README speed pitch)
  did not come; our qfn entry stayed where upstream replaced it.
- **README.md, docs/MODELS.md: OURS at every hunk** (upstream's header/language links, the Ling+Small pitch,
  the maya-l file table, the community speed rows for hardware we did not run - stay out, as planned; the
  users' rows may land in docs/BENCHMARKS.md later, labelled).
- The elastic/give-way/PAUSE work (p125u/g9), GLM elastic default, per-request read progress and per-key
  priority: untouched by the resolutions that kept our regions; the merged engine kept our
  `draft_snap_on()` clause beside upstream's hot block.

## Upstream changes set aside (for 1.2.6)

- **Peer-direct signal mail ring** (`SAGUARO_IK2_PEER_DIRECT_SIGNAL`): as with U84c - the kernels
  (`mail_send`/`mail_wait`, `k::MailLayout`) stay in `ik2_kernels.cu/.cuh` as dead code that links, the
  `TwoGpu` mail fields are declared but `g_peer[p].mail` is never set, and no setup uses it; the one place
  that mentioned it - upstream's multi-card paragraph in `docs/INKLING2.md`, which offered
  `IK2_PEER_DIRECT_SIGNAL=1` as a working switch - now names it only to say it arms nothing here (fix round).
- **Session cache** (`SAGUARO_IK2_SESSION_CACHE_GB` / `_MIN`, the RTX-3090-measured conversation put-aside):
  upstream added it inside an `ik2_main.cu` serve region whose resolution kept ours; the env is read
  nowhere now. An env-name inventory (`getenv` of v1.1.86 vs the merged `src/ik2`) lists exactly these as
  gone, plus the opt-ins `IK2_ATTN_RDNA`, `IK2_ATTN_S8`, `IK2_BATCH_PREFILL`, `IK2_BLOCK_ROWS`,
  `IK2_DRAFT_PART`, `IK2_DRAFT_SPLIT`, `IK2_PAR_DECODE_PCT` and `IK2_TIER_ORDER` (the tier-order opt-in
  goes with the mode-A drafting layout below - kept out with it, our `EC.init` tier order unchanged).
- **Mode-A offload-path drafting** (`off_layout`/`off_why`/tier order/`off_our_row`/`g_off_measure`): our
  HEAD removed `plan_context_rows` and the `ik2_draft.hpp` helpers it calls; our B4 `g_off_dynamic` covers
  offload drafting; `g_off_draft` stays `false`.
- **Inkling-2-Small's setup entry** (plan step 2): the data (download table, names, profile, kernels,
  drafter `verbatim`) is in and inert; the entry itself needs upstream's `ik2_fit` model=/`plan_gpus`/
  `max_gpus` tables and their catalog fields in our one-server `serve/models.py` - 1.2.6, like Ling's wiring.
  `saguaro.py` offers Mini (UD-Q4_K_XL, our file - not maya-l) and the Strata packs, as before; maya-l as
  the setup's default file is also not taken. Its test `tools/test_setup_ik2_small.py` stays out with it
  (taken at the merge, dropped in the fix round): it does `import maya` - no such module here - and pins the
  entry's upstream API (`IK2_KV`/`IK2_WARM` env, `ik2_fit` "small"/`model=`), so CI's
  `unittest discover -s tools` could not even import it; 1.2.6 brings it back with the entry,
  `import saguaro as maya` like its sibling `tools/test_setup_ik2.py`.
- **Upstream's maya_bench "facts"** and their `GLM_LOG`/round fixtures: our bench has no `layout_fits`
  (dropped at U84a); `tools/test_bench.py` keeps our GLM_LOG, adds upstream's `deepseek_served` and
  `round_order` tests whose subjects the merged code has.
- Upstream's `maya.py`/`maya.sh` whole-file renames, multilingual READMEs, `docs/MEMORY.md`,
  `tools/test_setup_ling.py` (gone by path, as before), glm-dsa's setup/serve wiring (path-stays-off).

## Half-ported upstream files no build names (a trap if 1.2.6 wires them)

- `tools/maya_quants.py` now carries `IK2_SMALL_*` and `ik2_fit_size` while `tools/ik2_fit.py` has no
  `model=` parameter - any caller of `ik2_fit_size` must pass the result to upstream's numbers, not ours.
- `serve/web/models.js`: `ik2Fields` (theirs') reads row fields our `serve/models.py` never sets (guarded,
  degrades); their second `hy4Fields` was removed as a duplicate (ours kept - it matches our row fields).
- `src/ik2/ik2_kernels.cu`: the mail kernels compile and link on CUDA but nothing calls them; on HIP they
  are `#ifndef`'d out (the mail blocks are NVIDIA-only upstream too).
- `src/ling/ling_model.cu`: its `+7` is the new trailing `any_device` argument to `glmd::mla_dec` (`:2136-2137`,
  `:4122-4124` - Ling takes `mla_dec` on every AMD arch it fits, having no other decode attention there). No
  CMake target names `src/ling` (its test went by path at U84a, `tools/test_setup_ling.py` above), so nothing
  compiles it here: the call is right against `include/maya/kernels/glmd_dec.hpp` and unproven by a build until
  a target carries the file. (`src/kernels/cuda/glmd_dec.cu`, the kernel it calls, is in the same case: no
  target of the sm_75 configs or of CI's compiles it - its names appear only in `cmake/glm_dsa.d/`.)
- `data/expert-profile-ik2small.bin` is never read until the Small setup entry lands.

## Changes that can alter answers (KL check on the card - the manager runs it)

- **T_sup prompt pass sizing** (IN, on by default): a layer-major prompt pass is 4096 tokens, doubled to
  8192/16384 where the scratch fits a ninth of the measured room - prompt chunk boundaries move, so a long
  prompt's tokens can differ as with any `--prefill`/chunk change. Decodes unchanged. Mini's prompts are
  not layer-major passes (`PFX` note), so this bites the 594B model and the `--gpus 3+` reads; one-card
  Mini's `--bench` prompts keep the old order.
- **`--gpus 3..8`** (new): same greedy tokens as `--gpus 2`/one card where the cards are of one kind
  (upstream's claim: same kernels, same sums, rows filled by the holds-map); a card of another kind leaves
  its share to GPU 0. Two-card behavior unchanged. One order note with it: dev's early split plans the experts'
  room before the prompt scratch is reserved (`ik2_main.cu:12637-12639`, `pfx_reserve` at `:13041`), where
  upstream reserves the scratch first and plans each peer's experts from what is left - so a peer with little
  room keeps its experts here and leaves that GPU's prompt pass to GPU 0 (`:4424`'s line), where upstream would
  shrink its expert share instead. On such a rig the two builds put the same experts on different cards, which
  is the risk this bullet is about; one-card and two-card rigs are outside it.
- **`SAGUARO_IK2_SPLIT_FETCH`** (default ON where the split leaves experts in RAM and the cards are of one
  kind - `ik2_main.cu:5346, 5827-5833`; missing from this list until the fix round): each such miss is
  fetched by one card over its own PCIe link and run there, so which card's staging and CPU lane hold an
  expert changes between starts. Copies only - the same bytes through the same kernels as GPU 0 fetching
  them all (`=0`), bits equal per expert as with the hot-cache entry - but it is on by default on a two-card
  Mini rig with experts in RAM, so the KL card checks it there rather than assuming `=0`.
- **`SAGUARO_IK2_PART_WIN`** (on with `SAGUARO_IK2_PART`): the verify window's misses split on every card -
  mode A's answers by construction (same rows, same sums); only runs with the split's part mode on.
- **Pinned-in-pieces + `PIN_CAP_GB`** (on when the OS refuses the lock): which experts are pinned changes,
  so a Windows rig under lock pressure can evict/fetch differently - same arithmetic per expert, prompt
  reads can differ as always when VRAM contents differ.
- **glm-dsa one-pass indexer** (new, default on sm_80+ where it fits): upstream measured it cell-identical
  to score+select; on our rigs it must never run (sm_75/sm_61 compile to traps, HIP excludes it) - KL check
  on sm_80+ hardware belongs to whoever enables the glm-dsa path; until its Saguaro wiring lands the env
  (`SAGUARO_GLM_PROMPT_DSA=0`) and the gates keep it out.
- **`q6k_cols` / `mv_blocks_rows_kernel`** (Q6_K fast paths, on where the shape fits): upstream: the row
  dots' sums to the bit; the kernels came in, their Small inputs (the 8-token window) are Mini-compatible.
- **Server #827** (`EngineFault`): a non-finite cut mid-answer now ends as an error, not `"length"` - no
  answer text changes, the client-visible finish semantics do (our test updated to upstream's).
- Hot cache, borrow, VRAM_GB caps, DS4 lane jobs/CPU order, HY4_KV_GROW: memory/affinity choices, claimed
  and checked bit-equal per expert; all default-off or off-by-hardware on our rigs except the hot cache
  (on, changes only which experts sit in VRAM).

## Tests

- CUDA sm_75 build, NEW dir `scratch/u85-sm75-cuda` (`cmake -S . -B ... -DMAYA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_QFN=OFF`, nvcc 13.1): all five engine targets - `saguaro-glm`,
  `saguaro-ds4`, `saguaro-hy4`, `saguaro-mm3`, `saguaro-ik2` - compiled and linked (rc=0, zero errors; the
  known warnings: exl3 #177-D, mm3 #128-D/#225-D, glm_fast_path #549-D/#177-D, ik2_kernels #177-D). This
  build is what found the merge-resolution breakage (fixes in `e8e1eb720`: `ik2_off.cu`'s lost brace and the
  early namespace close from the deleted `off_fetch_plan_win`, `ik2_kernels.cu`'s missing
  `mv_blocks_rows_kernel`/q6k forward decls/IQ ids, `ik2_main.cu`'s stray brace in the fast block and the
  `ik2_tier.hpp`/`kOffWin`/`win_experts`-const/`TwoGpu` mail fields/`OffState` wstage-flw/`hot_idle` brace/
  stray `g_cpu.reset()`, `ik2_draft.cu`'s `verbatim` field; fixes in `21b44c198`: the `EngineFault` class,
  the NonFiniteRetry tests, the models.js duplicate).
- `python -m py_compile` over every changed Python source: clean. JSON: `tools/ik2/download.json` loads.
- `serve/test_server`: **OK (213)**. `serve/test_priority`: **OK (95)**. `serve/test_dashboard`: **OK (99)**.
  `tools/run_qfn_serve_tests.py`: **OK (13)**. `serve/test_tools`: 29 ran, **1 error** -
  `JsonMode.test_schema_reaches_the_model (tools/ds4/chat_template.jinja)`, the pre-existing case the U84a
  report names: re-verified here by running that single test in a temporary detached worktree of the
  pre-merge parent `fba6d7e02` under scratch/ (identical failure there; worktree removed). Neither the test
  file nor that template changed in this merge.
- `tools/saguaro/rename_upstream.py --check`: OK (exceptions/kept aside).
- HIP syntax check: **not possible in this sandbox - no ROCm, no hipcc** (same finding as the U84a report;
  CI gate). The sm_75 CUDA build does exercise the `MAYA_USE_HIP`-guarded `#else` branches' compile-out.
- The plan's named tests were the five above, run one at a time; no GPU, no servers.
- **Fix round (the review's findings, FIX-REPORT.md): the same five, one at a time, on the fixed
   branch** - `serve/test_server` **OK (213)**, `serve/test_priority` **OK (95)**, `serve/test_dashboard`
   **OK (99)** (its node run loads `serve/web/models.js` - `serve/test_dashboard.py:1797`'s version-string test
   imports it - so the restored `ik2Fields` is exercised at module load and no further: no test here calls
   `fieldsOf`/`ik2Fields` (corrected in round 3; the function is byte-identical to dev's, one `hy4Fields`,
   dispatched at `serve/web/models.js:302`), `tools/run_qfn_serve_tests.py`
   **OK (13)**, `serve/test_tools` 29 ran, the same **1 error** (the pre-existing ds4-template case).
   `rename_upstream.py --check` OK again after the doc renames; `serve/qfn_engine.py` still byte-unchanged
   (nothing touched `engines/qfn/serve/server.py`); `serve/web/models.js` parses (`node --check`).
   `serve/test_inkling2_nothink.py` / `serve/test_inkling2_frontend.py` were NOT run here (the run names only
   the plan's five modules; CI's serve discovery runs both) - they compile, every `server.`/`frontend.` name
   they touch exists, and the two assertions that could not pass on our tree are fixed (finding 6).
 - **Round 3 (the review of this branch, REVIEW-RESULT.md; findings and fixes in `FIX-REPORT.md`): the plan's
   five again, one at a time** - `serve/test_server` **OK (213)**, `serve/test_priority` **OK (95)**,
   `serve/test_tools` **OK (29)**, `serve/test_dashboard` **OK (99)**, `tools/run_qfn_serve_tests.py`
   **OK (13)**; `serve/test_tools`'s ds4-template case the two rounds above carried as the pre-existing error
   **passes** now (it came and went with the template work, not with this round's - nothing here touched
   `tools/ds4/chat_template.jinja`). Plus the CI-discovered modules the review listed as never run here, and
   the ones covering what this round changed: `serve/test_new_engines_ui` **OK (39)** (the INFO pin, the
   round's blocker), `serve/test_inkling2_frontend` **OK (45)**, `serve/test_inkling2_nothink` **OK (17)**,
   `tools/test_bench` **OK (51)**, `tools/test_inkling2v_patch` **OK (6, 1 skip)** - its mtmd half needs
   `third_party/llama.cpp`, which CI checks out and this worktree has not, so it skips here - and
   `tools/test_rename_upstream` **OK (37)**. `saguaro-ik2` rebuilt clean in `scratch/u85dev-sm75-cuda` after
   the INFO line, the calibration path and the NOTE names; `rename_upstream.py --check` OK; `check_hip_compat.py`
   OK (the ROCm compile stays CI's gate: no hipcc here). Logs `scratch/fixr*-*.log`.

## Open questions

- Small's setup entry + fit port (1.2.6): also decides whether maya-l becomes the mini default file here.
- Do we want the session cache as its own card (it is self-contained upstream code; it landed in a region
  kept ours - a clean re-port is one plan-sized card)?
- The glm-dsa path's Saguaro wiring (path-stays-off since U84a): when it lands, the KL check of the one-pass
  indexer on sm_80+ hardware should be part of it.
- Upstream's community speed rows (README H4): may go into docs/BENCHMARKS.md's users' section, labelled,
  at the manager's word.
