# REPORT - bl52: the image encoder on a card of your choice ("vision": {"gpu": <n>})

Upstream #1050 (merge 3943eb8cb = c62afbd66: maya.py +20, serve/server.py +23, tools/test_maya_glm53_setup.py +25),
hand-ported into our layout per PLAN-bl52-vision-encoder-card.md.  Branch saguaro/q1-bl52-vision-encoder-card,
base 22a0c5500 (the plan's base 787351163 is an ancestor; 305 commits of drift, the plan's line references re-found
by grep).  Three commits, one per plan step, plus this report.  No GPU was run anywhere here: no CUDA/HIP binary,
no engine, no nvidia-smi; the card batch below is the manager's.  Python only, no build - as the plan says.

The feature: `"vision": {"gpu": true}` is the engine's first card as before (the on-demand encoder lends the tail
of its expert pool); `"gpu": <n>` (nvidia-smi's number, HIP's on AMD) pins the encoder process to card n - its
~2 GB come off that card instead of the model's own, so a 2-model 2+2 box or a host with a spare small card can
hold it - and a pinned encoder is resident (the VLEND lending frees the pool on the engine's own card, which the
encoder does not run on there); pinned to the engine's first card it still lends.

## What changed

### Step 1 - the server (commit 9b2eb7ac0)

serve/server.py:
- `Vision.__init__` (:2888): `--gpu` goes to the encoder process for `"gpu": true` AND for an int card (`"gpu": 0`
  counted - 0 is falsy in Python; the old `if cfg.get("gpu"):` dropped it).
- `vision_plan` (:3200): the pin.  `vgpu` = the entry's "gpu", `vdev` = it when it is an int that is not a bool
  (the plan's note).  The encoder's environment gets the card: `CUDA_VISIBLE_DEVICES`, and `HIP_VISIBLE_DEVICES`
  on hip - the old code excluded hip and metal here; metal stays excluded (one shared memory), hip is included per
  upstream #1050's own shape (see "the hip question" below).  `"gpu": true` narrows to the engine's first card as
  before (the old code required a non-empty gpu list for that; a pin works with or without one).
- `on_demand` (:3221): a pinned encoder is resident unless pinned to the engine's FIRST card
  (`vdev == (gpu_list(cfg) or [None])[0]`), which still lends exactly as before.
- Both "loading the vision encoder ..." lines (start_qfn :11120, main :11653) say `(GPU N, resident)` for a pin.
- The "could not be measured ... runs on the CPU" message (:11655) now counts an int gpu and keys on the plan's
  own demotion (`vcfg.get("gpu") is False`), so `"gpu": 0` gets the message when the measurement fails and a
  resident pin never gets it by accident (`not 0` is True).

serve/qfn_engine.py (the QFN start's reader environment - the plan's card batch is a QFN config, so the pin has
to reach it):
- `vision_env` (:4268): reads `"gpu": <n>` as the pin; QFN's own older name `"cuda_device": N` (issue #408, Efs-O)
  still works and loses to `"gpu"` when both are present; `"gpu": true` pins nothing, as before.  The iGPU-avoidance
  line now names `"vision": {"gpu": N}`.
- `Vision.reader_args` / `Vision.token_limit` (:3314-3327): an int card is a GPU reader - `--gpu` to the process,
  the GPU's default 1024 image-token cap (not the CPU's 300).
- The #1322 repair path in `engine_args` (:3805): the `--vram-reserve-mib 700` it adds for a GPU encoder counts an
  int card too.

engines/qfn/strata_control/vision_reader.py:
- `cpu_fallback` (:154): the AMD CPU-reader fallback counts an int card (with `"gpu": 0` it was dropped).

**The bool-is-int deviation from upstream's literal text.**  Upstream wrote the `--gpu` check as
`cfg.get("gpu") is True or isinstance(cfg.get("gpu"), int)` - but `isinstance(False, int)` is True, so that form
counts `"gpu": false` as a GPU: it would put `--gpu` on the CPU-fallback encoders (vision_plan's demotion builds
them, main()'s cannot-lend path builds them, and QFN's own test test_qfn_vision_token_limit pins gpu:false -> the
CPU's 300-token default, which upstream's form would answer 1024).  The plan's note ("bool is an int in Python:
`isinstance(v, int) and not isinstance(v, bool)`") prescribes the corrected reading, so every read in this port is
`is True or (isinstance(int) and not isinstance(bool))` - nine sites, listed in the step-1 commit.  Upstream main
still carries the literal form (checked: origin/main serve/server.py:2309); this port does not copy the bug.

**The hip question the plan asked.**  Our `vision_plan` excluded hip from the CUDA_VISIBLE_DEVICES narrowing; the
exclusion came in with upstream v1.1.78 (36356a5d2) and is not ours.  It never protected vision-qfn-hip: the QFN
start does not go through `vision_plan` at all - it uses `serve/qfn_engine.py`'s `vision_env` (+ `vision_card_off_igpu`
for the iGPU-topology case), which has handled hip through HIP_VISIBLE_DEVICES since #408.  On the GLM-hip path the
encoder inherited child_env's HIP_VISIBLE_DEVICES=<the config's cards> and ran on the first of them, so narrowing
to the first card keeps the same card.  Including hip (upstream #1050's shape) is therefore both safe and needed
for the pin on AMD; it is tested (serve/test_server.py test_hip_pins_through_HIP_VISIBLE_DEVICES).

**serve/qfn_engine.py is edited directly.**  The run instructions ("never edit serve/qfn_engine.py by hand: change
engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py") predate 3b064de7d, which deleted
engines/qfn/serve and the generator and made the generated file the source - its own docstring says "This file is
the source: edit it directly."  Nothing under engines/qfn/serve/ or tools/saguaro/extract_qfn_engine.py exists at
this HEAD (checked with git ls-tree).

### Step 2 - the setup (commit 3d19b5efc)

saguaro.py:
- `--vision-gpu N` (argparse, next to --no-vision; help text in step 3): writes `"gpu": N` into the config's
  `"vision"` entry.  Validated against the PC's cards before it is written - S.amd_gpus() on hip, S.gpus()
  otherwise, the numbering serve/server.py's vision_plan and serve/qfn_engine.py's vision_env read - refused with
  the card list when it is not one (a PC whose cards cannot be listed - Metal, no ROCm - says so plainly).
- `VISION_KEEP` + `vision_keep` (upstream's maya.py half, ported): the entry's encoder settings - gpu, threads,
  max_tokens, no_flash_attn, resident - survive a setup again from the config before's "vision" or "vision_off"
  (the Models page moves the entry whole between the two, so an Images toggle keeps the pin, and a re-setup does
  not undo it; "gpu": 0 among them, the falsy number).  Upstream's tuple as-is; the elastic keys are not kept -
  they are the setup's own layout tuning (QFN_VISION + write_config_qfn's lend-path adjustment), see open questions.
- `vision_entry(a, old, fresh, pc)` - keep, then the flag over it - is the one call the five writers' entries go
  through: GLM's write_config (its vision assignment moved below the config path's legacy rename, so the config
  before that is read is the one read), QFN's write_config_qfn, Qwen4's write_config_qwen4, the Mac's
  set_up_qwen4_compiled_metal (Metal: no card to pin - the flag is refused there by the card check, the keep
  applies), IK2's write_config_ik2.

### Step 3 - the docs (commit 6cf016da6)

- docs/SETTINGS.md: the `"vision"` config-key row's `"gpu"` - true / a card number (the pin, resident, no lending,
  kept by a setup again, `--vision-gpu N` writes it) / false.
- docs/SETUP.md: a `--vision-gpu N` row in the setup flag table by `--no-vision`, keeping the two `--vision-gpu`
  names apart (the setup flag writes the config's "vision" entry; DeepSeek's / MiniMax's tower runs in the engine
  and takes the engine's own `--vision-gpu` in the config's args - documented at SETTINGS.md:2057, untouched).
- docs/FEATURES.md's vision-keys summary and docs/USING.md's Pictures bullet follow.
- saguaro.py --help: the flag's help (step 2) and step 7's line in the docstring, which is the help's description.

The doc tests that read these files (test_tuning_doc - flags code-ward, test_settings_doc - SAGUARO_* names,
test_docs_testing - the TESTING.md link, test_crash_trace_page_parity - the work-queue items) are unaffected by
the edits, checked by reading; the table shapes (column counts) verified with awk.

## Files changed

| Commit | Files |
|---|---|
| 9b2eb7ac0 (step 1) | serve/server.py, serve/qfn_engine.py, engines/qfn/strata_control/vision_reader.py, serve/test_server.py |
| 3d19b5efc (step 2) | saguaro.py, tools/test_setup_qfn.py |
| 6cf016da6 (step 3) | docs/SETTINGS.md, docs/SETUP.md, docs/USING.md, docs/FEATURES.md, saguaro.py |

## Tests run (CPU-only, one at a time, TMPDIR=scratch/tmp, /opt/llm/saguaro/.venv/bin/python)

The plan names serve/test_server*.py and tools/test_setup_*; those are the modules run (the final re-run at HEAD,
after every step, plus the same modules at step 2):

- `serve.test_server` - **237 OK** (224 before + the new VisionPinsItsCard's 13: true / int / pinned-not-first -
  env + on_demand, hip, metal, no gpu list, gpu:false, no gpu key, failed measurement, the process args of both
  Vision classes, vision_env, cpu_fallback).
- `tools.test_setup_qfn` - **217 OK, 1 skipped** (the skip pre-existing; + TheEncodersCard's 4: the flag writes
  the pin on the 4-card layout, a card the PC does not have is refused with the list, a setup again keeps the pin
  and the flag wins over it with the cap kept, an Images toggle keeps the pin; + VisionEntryKeeps' 3 units).
- `tools.test_setup_qwen4` - **102 OK** (write_config_qwen4 + the Mac writer changed).
- `tools.test_setup_ik2` - **72 OK** (write_config_ik2 changed).

Not run, per the run instructions ("run ONLY the test modules the plan names") - the diff touches them, they were
checked by reading, and the manager may want the re-run:
- tools/test_maya_metal.py (test_vision_entry_on_metal_is_the_resident_encoder asserts cfg["vision"] == the entry
  the step brought: with no flag and no old entry, vision_entry writes exactly that), test_maya_profile.py /
  test_maya_prefill.py / test_maya_own_quants.py / test_maya_hip.py (the GLM write_config move; they pass
  vision=None except the metal one above).
- serve/test_qfn_vision_token_limit.py (reader_args/token_limit: gpu:true -> 1024, gpu:false -> 300, no gpu ->
  300 - all hold under the corrected form; the form upstream's would break), serve/test_qfn_q36_config.py (the
  #1322 path's gpu:false entry: no --vram-reserve-mib, as before).
- tools/test_bench.py (test_bench_env_has_every_key_the_server_sets: gpu:true, no backend -> CUDA_VISIBLE_DEVICES
  "0" + the lend key, the same keys both sides - vision_plan's change keeps them identical).
- The doc tests named above.

## The manager's card batch (the plan's optional step - exact commands)

Nothing GPU was run here.  On mangonel (the box whose GLM/QFN encoder borrows ~2 GB of CUDA0's expert pool per
picture), with this branch deployed (engine + saguaro.py + serve together - the config and the server read the
same "gpu" key):

1. QFN, the plan's batch - a pinned encoder, resident:
   - the install's QFN config: in its `"vision"` entry set `"gpu": 3` and `"elastic": false` (the resident check;
     the elastic entry below is the second variant), or set it up with the flag:
     `./saguaro.sh --setup --model qwen3.8-flash-next --vision-gpu 3`
   - start it: `./saguaro.sh --config <the config>` (or the install's run-saguaro-*.sh)
   - the log says `loading the vision encoder ... (GPU 3, resident)`
   - right after READY, before any request: `nvidia-smi` - the vision-qfn process's ~2 GB on card 3; the engine's
     cards carry no encoder (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv` per card if easier).
2. QFN, the elastic variant (as the setup writes it): `"gpu": 3`, `"elastic": true` - send one picture request,
   then within `elastic_idle_s` (30 s) the same nvidia-smi check shows vision-qfn on card 3; after the idle stop
   it is gone.  (Open question 3 below: the lend still fires for a pinned elastic reader.)
3. GLM variant (the vision_plan path, the lending rule): a GLM config with `"vision": {"gpu": 3, ...}`:
   - the log shows NO `the vision encoder needs X GB ...` line and NO `the vision encoder starts when a picture
     arrives, in X GB the model lends it` line - a pinned encoder is resident: `loading the vision encoder ...
     (GPU 3, resident)`; nvidia-smi after READY: vision-glm on card 3, the engine's expert pools untouched.
   - the negative check: `"gpu": true` gives the old behaviour - first card, on demand, the lend lines as before.
   - `"gpu": 0` with the engine on cards [0, ...]: still lends (pinned to the first card), encoder on card 0.
4. The refusal: `./saguaro.sh --setup --vision-gpu 9` on a box without card 9 stops with
   `GPU 9 is not a card this PC has (--vision-gpu)` and the card list.

Re-runs owed to the manager beyond the card batch: the CPU modules listed under "Not run" above.

## Open questions / findings

1. **Upstream's `--gpu` form counts `"gpu": false` as a GPU** (isinstance(False, int)); corrected here per the
   plan's note (step 1).  Upstream main still carries the literal form - worth an upstream issue if anyone cares.
2. **The plan's qfn_engine rule is stale** (3b064de7d deleted the generator; the file is the source and says so).
   Recorded here and in the step-1 commit; the rule's intent (no hand-editing a generated file) is moot now.
3. **A pinned QFN elastic reader still fires VLEND**: serve/server.py's `_vision_up` (:4178) lends `elastic_mib`
   from the engine's cards whenever the engine lends, pin or no pin - but a reader pinned to another card does
   not need that room, so the lend shrinks the expert cache for nothing until the idle stop.  Engine-side policy,
   outside the plan's scope; the resident variant (`"elastic": false`) pairs naturally with a spare-card pin.
4. **VISION_KEEP is upstream's tuple** (gpu, threads, max_tokens, no_flash_attn, resident): the elastic keys
   (elastic, elastic_mib, elastic_idle_s, elastic_keep_s) are NOT kept across setups - they are the setup's own
   layout tuning (QFN_VISION + write_config_qfn's lend-path adjustment), and a hand-edited elastic_mib is undone
   by a re-setup, as its siblings always were.  Adding them would be a one-word change if the manager wants it.
5. **The two `--vision-gpu` names**: the setup flag (this port, writes the config's "vision" entry) and the
   DS4/MM3 engine argument (SETTINGS.md:2057, "which of the config's GPUs holds the vision tower", kept by
   keep_args).  Different mechanisms, same name - the flag's help and the SETUP.md row say which is which; a
   rename of one of them is a manager call.
6. **Pre-existing, untouched**: Vision._start's on-demand room path (serve/server.py:2927) sets
   CUDA_VISIBLE_DEVICES even on hip, where the reader reads HIP_VISIBLE_DEVICES - the ik2 room pick is a no-op on
   AMD there (it picks the card, the env does not carry it).  Predates this port; the pin narrows
   HIP_VISIBLE_DEVICES through vision_plan regardless, so the encoder's card is right either way.
7. **CHANGELOG.md** carries no entry: release-time work per the house pattern (the plan does not name it).

## Disclosures

- No GPU run of any kind: no CUDA/HIP test binary, no engine, no nvidia-smi; the plan's card batch is written
  above for the manager.  No build (Python only, as the plan says).
- Stayed inside the worktree; the upstream commit was read from this repo's own object store
  (`git show c62afbd66`, the merge 3943eb8cb's parent - the worktree shares the object store with /data/llm/maya,
  no path outside was touched); scratch/upstream_c62afbd66.diff is the saved diff, scratch/tmp the tests' TMPDIR.
- Tests run: the plan-named modules only (serve.test_server, tools.test_setup_qfn / _qwen4 / _ik2), one at a
  time, all green; the touched-but-unnamed modules are listed above for the manager.
- This REPORT is committed force-added past the shared info/exclude that names it (the house way for the task's
  result, per the run instructions); PLAN-bl52-vision-encoder-card.md stays uncommitted per the plan's own rule
  and the house precedent.  No attribution lines (no Co-Authored-By / Claude-Session / Assisted-by) in any commit.