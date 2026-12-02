# L9 - Ling-3.2-air: several conversations at once (`--parallel`) - REPORT

Saguaro 1.2.8-dev line (the plan's 1.2.7 goal shipped into the 1.2.8 draft). Plan:
`PLAN-l9-ling-parallel.md`, steps in `PLAN-l9.md`, brief: `ref/REPORT-a2-parity-127.md` section 5
(items 2 and 4 - the last NVIDIA engine without `--parallel`, and the missing PP-line pair).
No GPU was touched on this box (no CUDA test binary was ever run, no engine started, no nvidia-smi);
the CUDA sources were only *compiled*. Every numbered step has its commit.

## What changed, by commit

- **2a2955e28** - `PLAN-l9.md`: the ten steps.
- **15641e2da** (steps 1+2, the host-testable rules) -
  `src/ling/ling_serve_wire.hpp`: `STOP` / `STOP <rid>` / `PAUSE` / `PAUSE keep` / `PAUSE <rid> [keep]` /
  `WRAP` classify into one `ControlHit{kind, keep, rid}` (rid 0 = "the line named none": solo's in-flight
  request, multi's every request; the server numbers rids from 1 so 0 never collides; `STOP <other text>`
  keeps the old all-stop leniency).
  `src/ling/ling_elastic.hpp`: `reserve_span_multi` lays out one whole span a conversation - two ctx-row
  regions a MLA layer *and the drafter's pair per conversation*, concatenated - with `MultiSpan`'s
  `base / lat_of / drafter_of`; `n_conv 1` is exactly `reserve_span`'s layout (pinned, incl. the LF1
  granule invariants). `Region` gained `operator==` for the pin.
  `tests/ling_unit_test.cpp`: section 9 reworked for the rid forms, a new
  `test_elastic_kv_reservation_per_conversation`.
- **202e8aea3** (step 3, the model) - `ling_model.hpp/.cu`: `Options::parallel`; `kv_reserve_gpu` reserves
  through `reserve_span_multi` (every `ElasticRegion` names its conversation, `Gpu::kv_rpc` the span width,
  conversation *s*'s same-layer regions at `el_kv + s * kv_rpc`); the backing (`kv_back_gpu`,
  `kv_unback_gpu`, `kv_conv_advance`, the restore's back, `kv_backed` now a vector a conversation) follows
  the BOUND conversation - what is not read is not backed, and one conversation's growth never moves
  another's rows; `conv_init` gives conversations 1..N-1 their own zeroed KDA state / conv-history buffers
  and their own drafter hidden ring; `conv_bind(s)` swaps the host-side state (rope level/delta, rows
  high-water, mrope flag, the drafter's `mtp_tokens_`/`mtp_done_`/prompt-hidden ring, the pictures - moves)
  and repoints every per-conversation device pointer, then re-applies each card's rope level; the CUDA
  graphs live a `GraphSet` a conversation (they bake the bound one's pointers; solo is `gsets[0]`, the same
  fields in a vector; a pool give-way kills every set, as `graphs_off` did before); `--parallel > 1`
  refuses (with said lines) without the elastic cache, with `--tp`, or over a layer split. `reset()`,
  `save_/restore_kda_snapshot` act on the bound conversation unchanged - their pointers are its own - which
  is why the whole keep/restore mechanism came along for free. Solo binds conversation 0 once and never
  swaps; `nvcc` TU compile here.
- **f1d5c0d81** (steps 4+5, serve) - `ling_main.cu`: `--parallel N` (usage line included); READY built as
  `stop pause[ multi=<n>][ keepread]` (keepread still only where restore points exist - no word lies; the
  solo output string is what it always printed); the solo PP lines (progress + the guaranteed final one)
  carry `new_read=` / `read_ms=` (a2 section 5 item 4, QFN's meaning - the read's own tokens over its own
  running time); `ServeLines` grew the multi routing (per-rid cut flags armed by the reader's thread,
  `STOP <rid>` / `PAUSE <rid> [keep]` / bare forms = every request, `forget(rid)`, `stop_all_and_arm()`)
  with the solo flags byte-identical; `ServeReq.rid` parses `rid=<id>` off the GEN keys. The multi loop
  (DS4's shape, `src/ds4/ds4_main.cpp:2213`, the first cut *interleaved* rather than kernel-batched -
  see Open questions): a GEN binds the idle conversation whose state its prompt reuses the most, else an
  empty one, else the LRU (set aside with a stderr line); reads go piece by piece (the solo cut marks, the
  16K grid, plus `SAGUARO_LING_READ_PIECE` (4096) - a piece always ends at a committed prefill-segment
  state, so mid-air switches need no new state machine), every turn one decode step or drafter round per
  answering request (the solo bodies, on the bound conversation's buffers), own lines tagged `<rid>`,
  per-request PAUSE/STOP with the solo keep rule, `STAT` shared, QUIT arming every cut and draining DONEs
  (the server's `close()` reads them), a GEN without `rid` refused with a line, the engine-wide fault
  still exit 3. `--parallel 1` never enters the block. `nvcc` TU compile here.
- **71333e1ee** (step 6, planner + Models page) - `tools/ling_fit.py`: `conv_gib`, `max_parallel`
  (PARALLEL_CONV_SHARE = 1/3 of the single plan's pool budget buys the extra full-context caches,
  PARALLEL_POOL_MIN_GIB 0.5 floor, PARALLEL_MAX 8, one GPU else 1). `serve/models.py`: `ling` left
  `ONE_AT_A_TIME`, `LING_KEYS` + `parallel`, `settings_of` reads the flag, `apply` writes it (and refuses
  >1 on a multi-GPU config); header lists Ling's field set.
- **4c535bc86** (step 7, setup/docs/tests) - `saguaro.py`: `ling` in `PARALLEL_FAMILIES` (+ the refusal
  line's model list), the new `ling_parallel` gate (given now / kept from the config before; one GPU,
  `max_parallel` room, refused with the number that fits), `set_up_ling` says the choice and
  `write_config_ling` writes `--parallel N`; `ling_about`'s row. `serve/server.py` needed no change (it
  drives multi engines generically from the READY words - the M1 precedent), `engines/qfn/serve/server.py`
  untouched, so **`serve/qfn_engine.py` owes no re-extract**. Docs: `docs/LING.md` (a `--parallel` bullet,
  the `SAGUARO_LING_READ_PIECE` knob, and the "Not there yet" line rewritten to what actually remains),
  `docs/MODELS.md` (both Ling wordings), the `CHANGELOG.md` 1.2.8 draft entry. Tests:
  `tools/test_setup_ling.py` (the family-row part, `test_several_answers_at_once`),
  `serve/test_server.py` (`MayaOwnReadFields`: docstring notes Ling + a source-pin for the three PP format
  strings), `serve/test_new_engines_ui.py` (the READY pin now reads the built line, `multi=` cases added).
- **f0a171e93** (step 0, ref) - the a2 parity re-audit restored into `ref/` from this branch's own history
  (3e1c64609; the shared 9f7b54390 had dropped it): the other worktree itself stayed unread, as this run's
  rules require. `PLAN-l9.md`'s step-0 note says the same.
- **849f35b91** - `scratch/card-test-l9-ling-parallel.sh` for the manager (bash -n clean, never run here).

## Files

Changed: `src/ling/ling_serve_wire.hpp`, `src/ling/ling_elastic.hpp`, `src/ling/ling_model.hpp`,
`src/ling/ling_model.cu`, `src/ling/ling_main.cu`, `tools/ling_fit.py`, `serve/models.py`, `saguaro.py`,
`docs/LING.md`, `docs/MODELS.md`, `CHANGELOG.md`, `tests/ling_unit_test.cpp`, `tools/test_ling_fit.py`,
`tools/test_setup_ling.py`, `serve/test_server.py`, `serve/test_new_engines_ui.py`.
Added: `PLAN-l9.md`, `ref/REPORT-a2-parity-127.md`, `scratch/card-test-l9-ling-parallel.sh`, this report.
Untouched on purpose: `serve/server.py`, `serve/qfn_engine.py`, `engines/qfn/serve/server.py`
(no re-extract owed), `tools/ling_fit.py`'s CONTEXTS menu (l8-ling-1m edits it now - the plan's note).

## Tests run (CPU only, one module at a time; no GPU, no server)

| run | result |
|---|---|
| `c++ -std=c++20 ... -Werror tests/ling_unit_test.cpp` (the CI line) + run | **ALL ling_unit_test PASSED** (17 sections, the wire and per-conversation-span ones new/rewritten) |
| `nvcc -std=c++20 -c src/ling/ling_model.cu` / `ling_main.cu` / `ling_vision.cu` / `ling_ds4_compat.cu`, `-fsyntax-only ling_parity.cpp` | **rc=0** for the four CUDA TUs (compile only; `ling_parity.cpp` needs the llama.cpp ggml checkout this worktree has no copy of - pre-existing, untouched by these changes) |
| `tools/check_pre75.py` | OK (152 sources; nothing new left the guards) |
| `tools/check_hip_compat.py` | OK (no unmapped CUDA name added) |
| `tools.test_ling_fit` | **13 OK** |
| `tools.test_setup_ling` | **35 OK** |
| `tools.test_maya_parallel` | **11 OK** |
| `serve.test_server` | **217 OK** (MayaOwnReadFields 7 OK incl. the new Ling pin) |
| `serve.test_priority` | **OK** |
| `serve.test_multi` | **15 OK** |
| `serve.test_fair` | **OK** |
| `serve.test_lost_read` | **OK** |
| `serve.test_new_engines_ui` | **OK** (LingPauseWords re-pinned to the new source, multi= cases added) |
| `serve.test_models` | **64 OK** |
| `tools.test_models_doc`, `tools.test_settings_doc`, `tools.test_api_doc`, `tools.test_docs_new_engines` | **OK** |
| `py_compile saguaro.py serve/models.py tools/ling_fit.py` | clean |

## GPU work for the manager (nothing here could run any of it)

1. The builds: `cmake --build <build> --target saguaro-ling` (CUDA; the HIP build too - the multi code is
   backend-neutral but `check_hip_compat` only reads names; confirm the HIP compile) + full ctest.
2. `scratch/card-test-l9-ling-parallel.sh` (sections 1-8 above; fill `IDS_A/IDS_B` from the tokenizer):
   solo regression + the PP pair, `multi=2` tagged lines, **greedy parity alone vs beside a second
   conversation** (the per-conversation graphs are the thing to watch), drafting under `--parallel`,
   the fairness check (a short answer landing inside a ~24K read), `PAUSE <rid> keep` + a resumed read
   reporting `reused>0`, the three refusals, QUIT draining DONEs.
3. Through the server: `--setup --model ling-3.2-air --parallel 2` (the gate's "answers at once" line,
   the flag in the config), start, two concurrent chats: two places in the FIFO, the monitor's parallel
   figure, fair slices cutting reads with PAUSE, `new_read=` driving the read-rate rows, no watchdog
   false positives, no `END`/exit-3 lines.
4. Memory shapes: conversations at deep contexts (the elastic give-way under load, an over-committed
   grow ending in the RouteError ERR line failing only its request), an idle engine after several
   conversations (their backing stays - confirm the VRAM line's figure is acceptable), 8 conversations.
5. The edge paths no CPU test could reach: elastic YaRN crossing `ctx_train` with two conversations
   (per-conversation re-rotation on bind), pictures (`GENI rid=`) beside a text conversation,
   `SAGUARO_LING_READ_PIECE` tuned small, a STOP landing mid-drafter-round.

## Open questions / taken decisions

- **Interleaved, not batched.** The plan's words were "a batched decode step over the live conversations"
  (DS4's `step_multi`). Batching N rows through Ling's MLA/KDA kernels, its CUDA graphs and its expert
  cache is a kernel project this box (no card, and no engine run ever) could not responsibly write. What
  landed is the same wire and the same conversation model with per-turn context switching: DS4's
  interactivity win (no head-of-line blocking, per-request PAUSE/STOP/keep) without a byte moved per
  switch; the per-token cost is today's solo cost. Batching is the follow-up - the graphs are already a
  set a conversation, which is what its step_multi would build on. Said plainly: **throughput is not yet
  parity with DS4; latency fairness is.**
- One GPU, elastic KV, no `--tp` (said lines). ik2 took exactly this first-cut shape too before enabling
  its multi-GPU parallel later.
- `max_parallel` bounds conversations to a third of the pool budget (MiniMax's rule). The right share for
  a 128B MoE on T4-class cards wants the manager's measured numbers.
- An idle conversation keeps its backing (DS4's `DS4_ELASTIC_HOLD_S` idle-give-back is not ported); the
  expert pool giving way under growth is the only pressure relief. Follow-up if the VRAM line bothers.
- A bare `STOP`/`PAUSE` while `--parallel` stops/pauses every request and `stop_all` sticks (the engine
  ends right after, as in DS4's close path); the server only writes bare forms on stop/restart paths.
- Multi `DONE`'s `prompt_ms` is the read's own accumulated clock (DS4's `P.read_ms`), so beside a busy
  conversation it is smaller than the solo wall figure - the read-rate rows use it as their own time.
- L8-ling-1m is editing `ling_fit.py`'s menu and `saguaro.py`'s context flow now; the merge will want to
  re-run `tools.test_ling_fit` / `test_setup_ling` / `test_models_doc` once both lines are in.
