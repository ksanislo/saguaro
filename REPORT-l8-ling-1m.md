# L8 - Ling-3.2-air: the menu offers 512K and 1M past its trained 262144 (Saguaro 1.2.7)

Ken's rule: every engine offers 1M context with elastic memory. Ling's engine already carried a past-trained
conversation on elastic YaRN (`SAGUARO_LING_YARN_ELASTIC`, default on, src/ling/ling_model.cu:1221-1222) and its
K/V is elastic (whole-context VMM reservations backed as a conversation writes, :1197-1220) - but the setup's
menu stopped at the trained 262,144 (tools/ling_fit.py:27). The menu now runs 8192 to 1048576, says the
extrapolation the way ERNIE's setup says it, and the fit planner's memory sums count what the engine really
allocates at the start: a big ceiling costs a short chat nothing.

Step 0 of the plan said to copy `/data/llm/saguaro-q1-a2-parity-127/REPORT-a2-parity-127.md` into `ref/`; that
path is off-limits from this worktree, so the report was re-extracted from this repo's own git history at
ea56ad97d into `ref/REPORT-a2-parity-127.md` (commit ae2581992) - the same trick that report itself used for
the a1 audit.

## What changed (commits ae2581992, 0645c9d42, a31608e2e)

**tools/ling_fit.py** - the offer and its sums:

- `CONTEXTS` grows to `[8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576]`; new `CTX_TRAINED = 262144`
  (the engine's `ctx_train`, its GGUF's `bailingmoe.context_length`, ling_model.cu:202) and `KV_START = 4096`
  (the positions a start backs when the K/V is elastic - the engine's `std::min(o_.ctx, 4096)` at
  ling_model.cu:1323, halved only where a card has no room).
- `kv_committed(ctx)` (the ik2_fit.py `KV_START` pattern) and `plan(..., elastic=True)`: the load charge is the
  KV of `kv_committed(ctx)` positions per card, so a 1M ceiling loads with exactly the same bytes as a 32K one
  (`need_non_exp_gib` and `vram_slots` identical at 24 GB: 5.78 GiB / 6680 slots) - what the engine's own
  MemGetInfo-based budget does on a VMM card (its comment at ling_model.cu:1664: "the budget above already saw
  the start-backed K/V as used"; the full-ctx number it prints is INFO only). `elastic=False` (AMD/HIP has no
  VMM at all - src/ling/ling_vmm.hpp stubs every call and the engine keeps the static ctx-sized caches;
  `SAGUARO_LING_ELASTIC_KV=0`; an APU) charges the whole ceiling at the load, as before.
- The plan reports `kv_gib` (the ceiling written full - the worst case a conversation can reach), the new
  `kv_start_gib` (what the load really allocates), `kv_committed` and `elastic`. The two "fits" verdict lines
  say which is which ("F16 KV 7.88 GiB written full - 0.03 GiB of it at the load, the rest taken from the
  experts' room as a conversation writes").
- `verdict()` / `smaller_quant_hint()` take `elastic` too; with elastic the hints stop recommending a shorter
  `--context` (it moves no load sum), and the static path keeps its old words.

**saguaro.py set_up_ling** - the offer's words, the ERNIE way (set_up_ernie's :7587-7590 pattern and its
"past the model's trained reach the answer is extrapolation" phrase):

- A new step-2 line `ok("context: {ctx} tokens" ...)`; past 262,144 it adds: the conversation rides the
  engine's elastic YaRN - past the model's trained reach the answer is extrapolation - plus, on NVIDIA, that
  the elastic K/V costs a start only 4,096 positions' cache and a growing conversation takes its room from the
  experts as it writes; on AMD, that the HIP engine's K/V is not elastic yet and the ceiling's cache stands in
  VRAM from the start (verified true: the elastic gate reads `vmm::available`, which is hard-false under
  `MAYA_USE_HIP`). No config flag is written: the engine re-derives `yarn_factor = ctx / ctx_train` at load, so
  `write_config_ling` needed nothing.
- The fit call passes `elastic=not amd`, and the "does not fit" advice stops telling an NVIDIA PC to pick a
  shorter `--context` (with the K/V elastic the ceiling is not what failed).

**serve/models.py** - comment only. The Models page's `LING_CONTEXTS` stays at the trained reach (its slider cap
is the GGUF's `context_length` and `CONTEXT_TESTED["ling"]=262144`); the comment now says where the setup menu
grew and why the page waits (no card run past 262,144 yet). Behaviour untouched, so the dashboard tests the
plan does not name see no change.

**docs/LING.md** - the Context row, the §4 context bullet (elastic YaRN + elastic K/V + the HIP static-cache
difference + the extrapolation sentence), and a §8 line owing the past-262,144 card run.
**docs/MODELS.md** - the Ling section's "Its context menu: 8192 to 1048576 tokens" (the exact phrase
tools/test_models_doc.py checks against `ling_fit.CONTEXTS`, once per section - it passes on this wording, but
see "not run" below) and the running text's "up to a **256K** context" becoming "up to a **1M** context (262K
trained, past it extrapolation on the elastic YaRN)".

## Tests run (CPU only, one at a time, exactly the modules the plan names)

- `python tools/test_ling_fit.py` - **13 OK** (added `test_menu_offers_512k_and_1m_past_the_trained`: the menu,
  `kv_committed`, equal 32K/1M load sums, the verdict's two-number line, and the static HIP sums refusing 1M on
  8 GB / accepting it on 24 GB; the old 8 GB zero-expert case now runs with `elastic=False` - the static caches
  it actually models - plus an elastic assertion that the same card keeps slots at 131K).
- `python tools/test_setup_ling.py` - **37 OK** (added `test_the_context_offer_and_its_words`: 1M on NVIDIA
  says YaRN/extrapolation/elastic-KV and not the HIP clause, 512K on an AMD card says extrapolation + the
  static-cache clause, 262144 says neither; `test_the_config_takes_a_1m_ceiling`: `--max-context 1048576`
  lands in the config).
- No other test module was run (the plan names only these two) and nothing was built or started; no GPU
  touched, nothing outside the worktree read or written.

## Left to the manager (GPU)

- The card check the plan announces: a Ling run past 262,144 with elastic YaRN on a real card (the
  `ling elastic: kv=on yarn=on` INFO pair and the crossing re-rotation at ling_model.cu:595-613), on NVIDIA;
  ideally one answer or read that crosses 262,144 (a 300K-class prompt) so the menu's first measured row past
  the trained reach exists.
- The 1M menu on AMD deserves the same before anyone chats there: the HIP engine's K/V is static, so a 1M
  config puts ~7.9 GiB of f16 KV in VRAM at the load (the planner now says so in the verdict; an 8 GB card is
  refused at setup).
- After a measured row: grow `serve/models.py`'s `LING_CONTEXTS`/`CONTEXT_TESTED["ling"]` (a `yarn_above`-style
  slider treatment like QFN's) so the Models page offers what the setup does.
- The standing L5/L6 items are unchanged by this card (P40 smoke, drafter-on speed, the CI suites).

## Open questions

1. The menu offers 524288/1048576 to AMD cards too (they pass `unsupported()`), where the static cache really
   pays the ceiling: the fit words and the does-not-fit refusal handle it, but should the HIP menu stop at
   262144 (or price the sizes per quant) until a HIP 1M run exists? Left open on purpose - the plan said offer
   it the way ERNIE's setup does, and ERNIE's menu does not differ per backend.
2. Nothing past 262,144 has ever been measured, so `CONTEXT_TESTED["ling"]` stays 262144 and the dashboard
   still caps its slider at the trained reach (a config written at 1M shows and stays; the page just cannot
   pick it). Flip that with the manager's measured row (above).
3. tools/test_models_doc.py pins "Its context menu: N to M tokens" to `ling_fit.CONTEXTS` and is written in the
   commit messages, but the plan named only the two fit/setup modules to run - the models-doc run should join
   the next CI pass.
4. A conversation that grows past what the yielded expert pool plus free VRAM can back hits the granule-map
   error (ling_model.cu:410) mid-chat rather than a soft stop; the fit line warns about the give-way but does
   not promise a per-card deepest position. Fine for an unmeasured extrapolation offer; worth a look after the
   card run.
