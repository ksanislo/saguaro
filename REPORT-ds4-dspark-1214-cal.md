# ds4-dspark-1214-cal - the 1214 dflash drafter is ready for its card arm (the config keys verified, the measure path confirmed, the VRAM cost bounded, the arm script written)

Plan: `./PLAN-ds4-dspark-1214-cal.md` (untracked, the house way). Base: `int-1310d` (`aaf9e5805a`). Branch
`saguaro/q1-ds4-dspark-1214-cal`, five commits, one per plan item plus this report:

| step | commit | what |
|---|---|---|
| 1 | `dfaaa63a95` | the drafter's geometry chain pinned to the plan's numbers (5 tests) + the `--trunk` path's latent bug fixed |
| 2 | `8523bf0d1a` | the `--drafting` measure path verified for 1214 end to end and pinned (2 tests; the answer is yes, no code change owed) |
| 3 | `b2211a408a` | `tools/ds4/drafter_vram.py` - the drafter's VRAM budget from `dspark.json`, CPU only (4 tests) - and the 4x T4 + EP answer it feeds |
| 4 | `f364a3a096` | `tools/card_tests/dspark1214_arms.py` - the manager's arm: 1/2/4 chats, drafting off vs on, acceptance from the engine log (12 tests) |
| report | (this one) | force-added past the shared `info/exclude` that names it, the house way (`int-1310d`'s `47e250a4d7` / `aaf9e5805a`) |

Worked **CPU only and inside the worktree**: no GPU, no engine, no CUDA/HIP test binary, no `nvidia-smi` load (the
one test module that shells out ran with `scratch/bin/nvidia-smi` stubbed, the house way; `TMPDIR=scratch` on every
run so even the tests' own temp files stay in-tree). The real 1214 dflash file, the real pack and the cards are the
manager's, so every figure that needs them is bounded from the worktree's own anchors here and turned into a tool
the manager runs on the box (§3, §4).

## 1. The config keys a drafting arm needs (plan item 1)

The arm's keys, where each is read, and what the pack carries instead:

| key | shape | where the engine reads it | the arm's value |
|---|---|---|---|
| `--dspark on` | engine arg | `ds4_main.cpp:5628` (the refusal when the pack has no `mtp.*` blocks); the drafter loads from the pack's `mtp.*` tensors | `on` (the stock config writes `none` until measured - `saguaro.py:9448`) |
| `SAGUARO_DS4_DRAFT_VRAM` | env (read as `SAGUARO_DS4_DRAFT_VRAM` only - `saguaro_env` has no bare `DS4_*` fallback, `include/maya/platform/saguaro_env.hpp:10-12`; the engine's comment at `ds4_model.cu:8799` says "or DS4_DRAFT_VRAM", but the read at `:8807` takes the prefixed name only) | `ds4_model.cu:8799-8844` (`draft_caps`), the load's per-block line `:9593`, each request's CPU-lane line `ds4_main.cpp:2584` | `32` - 1017's GSQ pack's precedent (the plan's header: solo +12..40 %); 0 .. 128 (a block's experts) |
| `SAGUARO_DS4_DRAFT_COST` | env | `ds4_main.cpp:5637-5642`, the window by the measured cost of its rows; `docs/SETTINGS.md:1110` | `1` - 1017's precedent; opt-in until measured on GPUs |
| `SAGUARO_DS4_MARKOV_Q8` | env, optional | `ds4_model.cu:4685-4692` - the markov head as Q8_0: half its bytes and VRAM (132.6 -> ~66 MB), the drafts may change, the verified answers do not | the arm's optional A/B |
| `SAGUARO_DS4_DRAFT_DEV` / `SAGUARO_DS4_DRAFT_GPU` | env, optional | `ds4_model.cu:8724-8790` - the blocks spread over the cards' members instead of the lead's room alone | the arm's optional shape on 4x T4 |
| `SAGUARO_DS4_ROUND_LOG=<file>` | env, optional | `ds4_main.cpp:4133`, `docs/SETTINGS.md:1810` - a line per drafting round (made / verified / kept + confidences): acceptance under any floor after the fact | the arm's optional detail |

**The window/block sizes are not arm keys - they are the pack's own `dspark_*` geometry**: block 5 (`dspark_block_size`,
the drafts a round verifies), noise token 128799, markov rank 256, 128 routed experts top 3, target layers 37-39 -
`ref/dspark-README.md`'s numbers (its `--spec-draft-n-max` clamps to the trained block size 5) and the map report's
shapes (`fc.weight [15360, 5120]` = 3 target layers x 5120; `conf_proj [5376, 1]` = 5120 + rank 256; the markov pair
`[256, 129280]`). The chain that carries them to the engine, now tested at every seam (step 1):

1. the dflash GGUF's own `dflash.dspark.*` keys, else the trunk's `deepseek41.dspark.*` keys with `--trunk`, else
   `DSPARK_V41_FLASH`'s fallback - `drafter_pack_gguf.py`'s `geometry()` (1214's trunk IS that model's, 5120 / 40 /
   384, so the fallback is the same numbers either way) -> `dspark.json`'s `"config"`;
2. at pack time `pack_gguf.py`'s `dspark_fill` takes the trunk GGUF's keys, filled from the drafter's `.json` where
   the trunk lacks them (the manifest's 1214 drafter note lists all but `noise_token_id`) -> the pack's `ds4.txt`
   (`pack_gguf.py:673-679`);
3. the engine reads the six keys at `ds4_model.cu:614-616` (`d_block` 0 + no `mtp.0.attn.wq_a` = the drafter not
   loaded); the drafter's tensors ride `tensors.txt` as `t mtp.*` lines (`pack_gguf.py:645-654`, `:684-688`) - the
   line `tools/calibrate_ds4.py`'s `has_drafter` reads.

**The bug step 1's tests caught**: `geometry()`'s trunk path read `next(sorted(trunk.glob("*.gguf")))` - `next()` on
a list, a `TypeError` on any conversion that passed `--trunk` with a dflash file carrying no `dspark.*` keys. No
test had ever run that path (the setup's `ds4_1214_drafter_step` converts without `--trunk` and takes the fallback,
so the manager's own path never hit it); fixed to `sorted(...)[0]` (`tools/ds4/drafter_pack_gguf.py:142`).

## 2. The measure path handles the 1214 drafter (plan item 2 - the answer is yes)

The path is family-based and model-blind; nothing in it knows or cares that the pack is 1214's:

* `set_up_ds4` (`saguaro.py:9619-9631`): 1214's dflash GGUF is converted into the model folder's own `dspark/`
  (`ds4_1214_drafter_step`, step 1's converter), and the pack is built with `--drafter <model>/dspark/dspark.json`
  named explicitly (the pack's default is the parent's `dspark/`, not the model's own);
* `write_config_ds4:9448`: `CDS.has_drafter` sees the pack's `t mtp.` lines -> the config gets `--dspark none`
  ("until the speed calibration finds that drafting pays here");
* `needs_speed_calibration:6463-6476`: family + `has_drafter` + no calibration recorded - the `--parallel` gate is
  MiniMax's alone, so the live box's `--parallel 4` 1214 config still measures;
* `speed_calibration:6505` dispatches deepseek -> `speed_calibration_ds4:6626` -> `CDS.run` (`tools/calibrate_ds4.py`):
  two engine starts, `--dspark none` vs `on`, the expert profile copied so the calibration's answers do not lead the
  next start's placement, the sustained speeds compared, `CDS.with_dspark` keeps the faster (MIN_GAIN) and records
  `installer.speed_calibration`; `keep_drafting:6827` writes the user's on/off choice the same way;
* the acceptance figures the calibration records (`drafts_accepted` / `drafts_offered`) come from the DONE lines'
  counters (`serve/server.py:2359-2364`), which the 1214 engine writes in the same shape (`ds4_main.cpp:2566`).

Pinned by step 2's two tests in `tools/test_setup_ds4.py`: `Config.test_dspark_none_when_the_pack_has_a_drafter`
(a 1214-identity config - `model_name deepseek-v4.1-flash-1214`, `installer.quant DeepSeek-V4.1-Flash-1214` - whose
pack has a `t mtp.` line gets `--dspark none` exactly once; a pack without one gets no `--dspark` at all) and
`Drafting.test_1214_config_enters_the_speed_calibration` (a 1214 config with `--parallel 4` needs the calibration,
`speed_calibration()` dispatches it to `speed_calibration_ds4`, a recorded calibration ends the need).

## 3. The drafter's VRAM cost on 4x T4 with EP (plan item 3)

The drafter's side, exactly and by bounded estimate, from the worktree's own anchors (the Q8_0 GGUF's
7,976,914,912 B and the BF16 variant's 8.51 GB - `ref/dspark-README.md` + `download_gguf.json`'s 1214 / drafter;
the map report's exact shapes):

| part | bytes | where it lives |
|---|---|---|
| markov head, two factors (BF16 [129280, 256] x 2) | 132.6 MB exact | VRAM whenever the drafter loads (`MARKOV_Q8=1` halves it) |
| seed `fc.weight` (Q8_0 [15360, 5120]) | 83.6 MB exact | VRAM |
| the 25 Q8_0 projections' rest (attn, shared experts) + F32 norms / conf | ~0.6 GB (the BF16-Q8_0 file delta over 0.9375 B/param) | VRAM |
| routed experts (MXFP4, 3 blocks x 128 x {w1,w2,w3}) | ~7.2 GB (the residual) - ~18.9 MB an expert, ~2.4 GB a block | **read from the pack file**; VRAM keeps at most `DRAFT_VRAM` of each block's 128, the rest on the CPU lane |

**At 1017's GSQ precedent cap 32** (`SAGUARO_DS4_DRAFT_VRAM=32`): the drafter's VRAM is ~2.5 GB (experts 1.8 GB +
dense 0.7 GB) of a 4x T4's ~60 GB, with ~5.4 GB of its experts on the CPU lane. So at that cap the drafter does not
need the trunk's VRAM expert pool - but the 1214 trunk (UD-IQ2_XXS, ~166 GB) already puts most experts on the CPU
lane and the EP hot pools on the cards, and how much of the ~60 GB is free after trunk dense + KV + the EP pools is
the box's own placement. **The engine's own lines are the measure, per request**: the load's "DSpark block N: M of
its 128 experts' slots in VRAM, at most ... (DS4_DRAFT_VRAM)" line (`ds4_model.cu:9593`) and the single path's
"drafter experts: X picks, Y of them on the CPU lane" line (`ds4_main.cpp:2584`, with `SAGUARO_DS4_DRAFT_VRAM`
set) - both the engine's stderr, so both in `engine.log` - and the per-device `drafter=` VRAM bytes, which the
engine prints on its stdout (never in the log: `serve/server.py`'s `_pump` consumes the panel in-process), so the
arm reads them from `GET /metrics`' `gpu_map` - the server's own copy of the panel; all three the arm script (§4)
records. The precedent on this very box class: 1017's GSQ pack ran the
same-class 8 GB drafter (its `dspark.bin` is 7,967,616,768 B) at cap 32 / `DRAFT_COST=1` for solo +12..40 %.

**The tool** (step 3): `python tools/ds4/drafter_vram.py --dspark <model>/dspark/dspark.json [--vram-cap N] [--json]`
splits the real converted drafter's bytes the way the engine places them (the experts' cap arithmetic included) and
prints the geometry with them - the exact drafter side of the question, on the box, before the arm runs. The
estimate above is what it will show within its residual's width; its own figures on the real `dspark.json` are the
ones to quote.

## 4. The arm script (plan item 4)

`./tools/card_tests/dspark1214_arms.py CONFIG --port 8091 [--max-tokens 256] [--parallel-list 1,2,4]
[--drafting-list none,on] [--draft-env K=V ...] [--out scratch/dspark1214-arms]` - on the `cardrun` helper the other
card checks share (test copy of the run config: its own log and slot folder, no api_key, the TEST build's exe via
`SAGUARO_TEST_EXE`; the config itself only ever read).

* **One arm = one server start** (the engine's `--parallel` and `--dspark` are read at start): a test copy with
  `--parallel N` and `--dspark off|none|on` set, asked **N concurrent single-turn greedy chats** (the conversations
  the engine's `--parallel` serves at once), stopped. The default schedule is the plan's six arms: 1/2/4 x none/on.
* **The baseline arm is `none`, not `off`** (REVIEW-RESULT's MEDIUM-1): the engine tells the two apart -
  `--dspark none` does not load the drafter at all (`ds4_main.cpp:5389`, "none: not even loaded"), while `off`
  loads the mtp blocks and their VRAM with speculation off (`ds4_model.cu:4959`, `:4884-4888`) - so `none` is the
  plan's "without it" (the -28 %-vs-1017 reference) and the engine's own speed calibration's baseline
  (`tools/calibrate_ds4.py:111` compares none vs on); an `off` baseline would carry the ~2.5 GB drafter footprint
  of §3 and underestimate the drafter's gain by its own VRAM pressure. `--drafting-list off,on` still runs the
  loaded-but-idle baseline when that is what the manager wants to see; `grade` reads the list's own modes (NIT-1).
* **`--draft-env` puts the drafter's keys on BOTH arms of a pair** (`SAGUARO_DS4_DRAFT_VRAM=32
  SAGUARO_DS4_DRAFT_COST=1` - 1017's GSQ precedent), so the pair differs by `--dspark` alone. The geometry is the
  pack's own (§1), not an arm key.
* **The figures come out of the lines that really reach `engine.log`** - the engine's stderr (`ds4_main.cpp`): the
  single path's serve line (`:2571`: generated / decode ms) and its kept line's "drafts X of Y kept (DSpark A of B)"
  split (`:2579`), the multi path's per-request line (`:2925`: the same plus the DSpark split), the `DRAFT_VRAM` cap
  and CPU-lane lines, and the no-drafter refusal (`:5628`) watched for; the DONE / DP lines and the VRAM panel are
  the engine's **stdout**, consumed in-process by `serve/server.py`'s `_pump` and never written to the log (the arm's
  first version parsed them - REVIEW-RESULT's HIGH-1, fixed), so the drafter's `drafter=` VRAM bytes come from
  `GET /metrics`' `gpu_map` (the server's own copy of the panel) and the natural-stop gate is the HTTP answers'
  `finish_reason`.
* **PASS gates on soundness only**: every arm answered to a natural stop; every ON arm loaded and drafted (DSpark
  offered > 0, no refusal); every other arm (off / none) offered no DSpark drafts (the prompt lookup's own drafts,
  `--suffix-draft`, are told apart via the splits). The tok/s, the acceptance (DSpark accepted/offered), the pairs'
  answer agreement
  (a near-tie can differ - the DeepSeek drafter's own note, `ref/dspark-README.md` - reported, never gated) and the
  drafter's VRAM / CPU-lane figures ride along as the evidence; **whether the drafter wins is the manager's read** -
  that is the -28 %-vs-1017 question the plan exists for.

## Files changed

| file | change | commit |
|---|---|---|
| `tools/ds4/drafter_pack_gguf.py` | `geometry()`'s trunk path: `next(sorted(...))` -> `sorted(...)[0]` (the TypeError) | `dfaaa63a95` |
| `tools/test_drafter_pack_gguf.py` | `write_dflash` takes an `arch` (a synthetic trunk file's is `deepseek41`); three geometry tests (the trunk's keys taken, the file's own winning over a trunk's, an incomplete trunk falling back) | `dfaaa63a95` |
| `tools/test_ds4_drafter.py` | two 1214 seam tests (`dspark_fill`: the trunk carrying all but noise - the drafter's `.json` fills it to exactly `DSPARK_V41_FLASH`; a whole trunk needing no fill, the plan's numbers pinned) | `dfaaa63a95` |
| `tools/test_setup_ds4.py` | two measure-path tests (the `--dspark none` line on a 1214-identity config; `needs_speed_calibration` + the dispatch for a 1214 config with `--parallel 4`) | `8523bf0d1a` |
| `tools/ds4/drafter_vram.py` | new: the drafter's VRAM budget from `dspark.json` (CPU only) | `b2211a408a` |
| `tools/test_drafter_vram.py` | new: 4 checks (the split, the cap's arithmetic, the geometry, `main`'s report + `--json`) | `b2211a408a` |
| `tools/card_tests/dspark1214_arms.py` | new: the manager's arm script (§4) | `f364a3a096` |
| `tools/card_tests/test_dspark1214_arms.py` | new: 12 checks (the args' surgery, `parse_facts` on recorded logs both paths, the grade's PASS / four FAILs / differ-not-gated) | `f364a3a096` |

## Tests run (CPU only, one module at a time, `TMPDIR=scratch`)

| module | result |
|---|---|
| `python3 -m unittest tools.test_drafter_pack_gguf -v` | **Ran 13 tests, OK** (the 10 prior + 3 new) |
| `python3 -m unittest tools.test_ds4_drafter -v` | **Ran 13 tests, OK** (the 11 prior + 2 new) |
| `PATH=scratch/bin:... python3 -m unittest tools.test_setup_ds4` (the `nvidia-smi` stubbed) | **Ran 128 tests, OK** (the 126 prior + 2 new) |
| `python3 -m unittest tools.test_drafter_vram -v` | **Ran 4 tests, OK** |
| `python3 tools/card_tests/test_dspark1214_arms.py -v` | **Ran 12 tests, OK**; `--help` rc 0; `py_compile` clean on all four new/changed tool files |

Two test-construction fixes were made mid-run (the `--dspark none` assertion is position-independent - the setup
appends `--expert-profile` after it; the recorded-log answer counts match the DONE lines) - no product code changed
on account of them beyond the `--trunk` fix above.

## Left to the manager (the GPU list)

Everything below needs the real file / pack / cards; none was run or needed here:

1. **The real conversion** (the map report's list, unchanged): `python tools/ds4/drafter_pack_gguf.py --dflash
   <the real dflash gguf> --list` - expect 0 UNMAPPED - then the real conversion (`--out <model folder>/dspark`;
   the setup's `ds4_1214_drafter_step` does it at setup) and the pack build (setup does that with `--drafter` too).
2. **The embed/head order confirmation** (the map report's open question 1, still open): `python tools/ds4/
   dspark_ref.py --dump <dump> --shards <the 1017 drafter shards> --pack <the pack> --head` - its greedy-chain
   agreement over the real engine's drafts settles the `markov_w1`/`markov_w2` pair. The first real drafter run is
   the first that reads the six mapped tensors through `ds4_model.cu`'s loader.
3. **The exact VRAM budget**: `python tools/ds4/drafter_vram.py --dspark <model>/dspark/dspark.json --vram-cap 32`
   on the box - the tool's figures replace §3's residual estimate.
4. **The arm itself** (§4), on the 4x T4 box with the 1214 config:
   `./tools/card_tests/dspark1214_arms.py <config> --port 8091 --draft-env SAGUARO_DS4_DRAFT_VRAM=32
   SAGUARO_DS4_DRAFT_COST=1` - the six arms (1/2/4 x none/on, the default), the acceptance and the tok/s per arm,
   the drafter's VRAM bytes and CPU-lane picks; then the same without `--draft-env` (the engine's own default
   placement: the profile's 99 % rule) to see what the cap buys. The speed calibration (`./saguaro.sh --config <cfg>
   --speed-calibration`) measures the solo none-vs-on figure the plan's -28 % context asks about; the arm generalises
   it to 1/2/4 chats and records the acceptance.
5. **Optional A/Bs** the arm's `--draft-env` carries: `SAGUARO_DS4_MARKOV_Q8=1` (half the markov bytes),
   `SAGUARO_DS4_DRAFT_DEV`/`SAGUARO_DS4_DRAFT_GPU` (the blocks spread over the cards), `SAGUARO_DS4_ROUND_LOG`
   (per-round acceptance detail).
6. The first CUDA sm_75 build of whatever the manager's box runs is the standing precondition (the int-1310d report's
   build record covers the merge; this branch changes no engine source).

## Open questions

1. **The markov pair's order** (carried from the map report): w1 -> embed, w2 -> head is inferred from
   `ik2_draft.hpp`'s convention, not from the 1214 file itself; manager item 2 settles it. If swapped, the fix is two
   lines in `TOP` - and the arm's OFF/ON answer-agreement line is where a scramble would show first (drafts that
   never stick: acceptance near 0 with the ON arms loaded).
2. **The exact expert bytes** of the 1214 drafter: §3's ~18.9 MB an expert is the file-size residual (the Q8_0
   projections' size is itself bounded via the BF16 variant's delta); `drafter_vram.py` on the real `dspark.json`
   gives the exact figure.
3. **Whether the dflash GGUF carries its own `dspark.*` keys**: the manifest's 1214 drafter note says the geometry
   comes from the trunk's `deepseek41.dspark.*` keys; the converter's fallback gives the same numbers either way, so
   the arm is unaffected - but which path the real file takes is the manager's `--list` to see.
4. **Whether the drafter pushes the EP pools off the cards** at cap 32 on the live box: §3 bounds the drafter's side
   (~2.5 GB); the free-VRAM-after-trunk side is the engine's placement, which the arm's log figures measure per
   request (the CPU-lane picks line is the direct answer: picks on the CPU lane = the trunk's experts staying put).
5. **Drafting under concurrency** (the plan's 2/4 chats): the engine plans the windows of a step's requests together
   with `DRAFT_COST` (`docs/SETTINGS.md:1110`), but 1214's acceptance at 2/4 concurrent chats is unmeasured - the
   arm's per-par figures are the measurement, and the pairs' answer agreement is its quality witness.
6. The arm's three chat prompts are short and my own (`dspark1214_arms.py`'s `CHATS`); the manager can swap them for
   the box's usual load - the acceptance is over whatever is asked.

## Disclosed

* The plan's four items are this report's §1-§4; the plan names no test modules, so the run ran the modules its own
  changes touch (the table above), one at a time, CPU only.
* `scratch/` holds the `nvidia-smi` stub and this run's temp files - gitignored, uncommitted. `PLAN-ds4-dspark-1214-cal.md`
  stays untracked (the shared exclude names it, the house way); this REPORT is force-added past the shared exclude
  that names it, the `int-1310d` precedent.
* No engine source changed; no build was needed or run. No GPU test was run or needed for any step: the geometry,
  the measure path and the log parsing are all CPU-side facts of the tree, and every card-side figure is bounded
  here and turned into a tool (§3, §4) or a manager item (the list above).