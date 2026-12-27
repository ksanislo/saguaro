# REPORT-hunt-serve-143 - the hunt for faults 1.4.3 would bring: the server (serve/) and the web app

Base: saguaro/q1-merge-142d (tip f637beddfd), diff `v1.4.2...HEAD -- serve/ web/`. CPU only: no engine with a
real model, no card, no server on a used port. ref/RULES.md binds. The first hunt's findings (ref/REPORT-bughunt-143.md:
the model host's parked chats, QFN's give-way, the pictures' cards) were not repeated - they are the host's, fixed
on other branches.

**The web app has no diff in 1.4.3** (`serve/web/` untouched; `git diff v1.4.2...HEAD` names no file under it), so
the hunt covered `serve/` only. The changed production files: env_switches.py, families/glimmer.py,
families/nemochonk.py, frontend.py, glimmer_encoding.py, logprobs.py (new), mistral5_encoding.py, model_host.py,
qfn_engine.py, server.py, wire/wire_gen.py. No C/CUDA/HIP file changed in this job, so there is no HIP syntax check
and no CUDA build to run - say so, per the rules.

## 1. CONFIRMED, FIXED - `--vision-exe` is not in NEW_FLAGS: a kept older host dies on a Glimmer config

What a user would see: `--update` keeps the 1.4.2 host when the new one does not build; the Glimmer config names
`vision_exe` (docs/SETTINGS.md:341); the server starts the old host with `--vision-exe <path>`, which it does not
know, and the host ends at the unknown argument ("saguaro-model: unknown argument", app/model_host/host_main.cpp:206)
- the server never comes up. This is exactly what `known_args` (serve/model_host.py:102) exists for, and its
sibling new flag `--root-doc` (shared-openings-gl-142) is in the table while `--vision-exe` (gl-pictures-141 step 1,
serve/model_host.py:68-69) was left out: v1.4.2's host usage names no `--vision-exe` (checked:
`git show v1.4.2:app/model_host/host_main.cpp`).
- New in 1.4.3. Fixed: `"--vision-exe": 1` joins NEW_FLAGS (serve/model_host.py:99), commit 480024f79e.
- Shown by: scratch/probe_vision_exe_flag.py - fails before the fix (the flag survives `known_args` for a host
  whose usage does not name it), passes after; the regression test serve/test_model_host.py:103
  (test_the_143_flags_come_off_an_older_host) pins both halves: off an older host (with its value), kept by one
  that knows it. `test_the_real_host_names_every_new_flag` still passes (the real host's usage names it).

## Probed and clean (each with the probe run)

- **The host's blp/logprobs path under a cancel** (host-logprobs-142, serve/model_host.py:584-604): a fake wire-3
  host answering slowly, cancelled mid-stream - the request ends clean, the tokens it yielded carry their rows,
  the host lives, the next plain and the next asked request answer (scratch/probe_blp_cancel.py). The pairing
  refusals (a token without its row, another token's row) are serve/test_model_host.py's FakeHostTest, passing.
- **serve/families/glimmer.py's `grid_tokens` against the C++ `grid_for` it ports** (models/glimmer/vision/glm_vision.cpp:34):
  6249 sizes - edges, extremes of aspect, randoms, squares - 0 mismatches (scratch/grid_for_probe.cpp +
  scratch/grid_cmp.py). The span and the tower's records match by construction on every size tried.
- **The DONE / BDONE / BRA line parsers** (serve/qfn_engine.py:947-1037, the 1.4.3 extraction shared with
  tools/qfn/speed.py): field-for-field the old inline parses, including the defaults for a missing k=v, the
  `BRA 0 cancel kept=<n>` G10 form, and `generated: None` for a non-digit produced; a short or unknown-flag BRA is
  still a refusal, not a wait (serve/test_qfn_batch_stats.py's AdmissionMalformedBra, passing).
- **The wire**: `tools/wire/gen.py --check` says the codecs are up to date with wire/schema.toml; blp is kind 76
  on both sides (serve/wire/wire_gen.py:637, runtime/wire/wire_gen.hpp:638) and both carry the same schema hash;
  the host writes one blp before each token's batch_token (runtime/serve/src/engine_server.cpp:332-335), and the
  driver reads them from the request's own slot queue (serve/model_host.py:401-404), so two concurrent requests
  cannot cross rows.
- **The logprob convention**: the host's row is the penalised logits at temperature 1, before top_k/top_p/min_p
  (runtime/sample/include/saguaro/sample/logprobs.hpp:38-43), as the wire doc and the server's OpenAI entries say;
  -inf/nan travel as printf spells them and `logprob_entry` floors them (serve/server.py:1444).
- **The turn-reuse-stop-142 fix** (serve/qfn_engine.py:2801-2823, 3235-3239): the moved code is the old inline
  code verbatim; the BDONE branch and the finally's EOS path cannot both run (the BDONE branch sets phase "none");
  a cancelled or partial answer is not remembered; serve/test_qfn_turn_reuse_stop.py (9 tests) passes.
- **The env-switch removal** (SAGUARO_KV_RELIEF_GRACE_MS): the engines read it no more (engines/qfn's
  expert_source.cpp:3772 keeps the 250 ms as a plain cap); serve/test_legacy_env_warn.py passes.
- The diff's own test modules, one at a time, all green: test_glimmer_pictures 15, test_glimmer_video 17,
  test_glimmer_encoding 38, test_mistral5_encoding 34, test_model_host 61 (53 skipped: MODEL_HOST_TEST_TOY names
  no built toy), test_qfn_batch_stats 13, test_qfn_turn_reuse_stop 9, test_logprobs 19, test_engine_client 32,
  test_nemochonk_pictures 20, test_vision_scale_server 31, test_glimmer_vision 7, test_legacy_env_warn 18.
  (`/opt/llm/saguaro/.venv/bin/python -m unittest <module>`; the system python lacks jinja2.)

## Second list - read only, unproven (none fixed; each needs a judgement or a card)

1. **`prepare_videos` runs unbounded on this PC's files and ignores a cancel** (serve/families/glimmer.py:300-360):
   a local source is read whole (`Vision.load`, serve/server.py:3468 - no size limit on a local path, the
   URL path's body limit not applying), ffmpeg then runs up to 300 s with no cancel check, and up to 600 frames
   (~361 MB) sit in RAM. A client that left still pays the decode. The image path shares the loader (older), but
   the video step is new in 1.4.3 and the window is minutes, not milliseconds. Needs a decision: a size cap and a
   cancel check between frames, or a note that a video request is the operator's own doing.
2. **A video-only request needs a tokenizer that names `<|patch|>`** (serve/families/glimmer.py:223-227): the
   image marker is encoded and required even when `pics` is empty, while the video marker is named only when a
   video is prepared (:231-238, for exactly this reason). A pack naming `<|video|>` but not `<|patch|>` is refused
   a video-only request it could serve. The real Glimmer pack names both, so this is a third-party-pack edge; the
   refusal is by name and clear. Unproven: it needs a pack that names one marker and not the other.
3. **`_apply_bdone` now drops a malformed BDONE silently** (serve/qfn_engine.py:2442-2452): before, a bad
   `decode_ms` raised (the request failed); `parse_bdone_line` returns None and the merge is skipped, so the
   request keeps the admission's figures. An engine printing a broken line is corrupt either way, but "an error
   told as a success" is on the hunt's list - worth a look at whether the old raise was load-bearing.
4. **The EOS path is keyed on the engine's default stop ids** (serve/qfn_engine.py:723, 3230): `EOS_IDS` is the
   hard-coded {248044, 248046}. StrataEngine serves the Qwen family (Qwen3.8-Flash-Next, Qwen4), whose stops are
   those two, so nothing is missed today; an engine started with a custom `--eos-ids` would silently remember no
   stop-ended turn (the BDONE branch still does). Not new in behaviour - before the fix nothing was remembered
   there either - but the fix's reach is narrower than "the answer ended by itself".
5. **Glimmer pictures over IMG1's MAX_SIDE are refused though the tower could read them** (serve/img1.py:55 vs
   serve/families/glimmer.py:181-202): the server scales only over the pixel budget (3,211,264), so an extreme
   panorama (say 9000 x 350) passes through with a side over 8192 and `img1.check` refuses it - a clear 400, and
   even the tower's own grid target would exceed the bound, so IMG1 genuinely cannot carry it. A bound, not a
   fault; noted because NemoChonk's prepare caps sides at its own 1540 and never meets this.
6. **`_resolve_name`'s shared-leaf rule changed one old case** (serve/glimmer_encoding.py:384-394): with a bare
   "read" beside a namespaced "files.read", the old code resolved "read.read" to "read"; the new rule leaves it
   unchanged ("never guess between two tools"). Tested and documented as intended (serve/test_glimmer_encoding.py:366),
   so listed only as a behaviour change clients may notice.

## Tests run and their results

See "Probed and clean" - every module above ran green (the system python lacks jinja2; the venv at
/opt/llm/saguaro/.venv/bin/python has it). The one failing-then-passing probe is finding 1's. Nothing was run on a
card; nothing built but the two scratch CPU probes.

## Left to the manager (card / built-host checks this job may not run)

1. serve/test_model_host.py's HostEngineTest / HostPicturesTest (53 skips here): they need MODEL_HOST_TEST_TOY, a
   built `saguaro-model-toy` - including `test_logprobs_of_every_written_token`, the real host's blp end to end
   (its oracle over the toy's known logits), and the picture park/restore tests.
2. The real host's Glimmer picture and video requests (the external vision program, the card encode, the park):
   gl-pictures-141's own card tests, which this job's diff feeds (serve/families/glimmer.py is the server half).
3. Finding 1's other half on a real binary: a Glimmer config with `vision_exe` started against a freshly built
   host must keep `--vision-exe` (the test's "new host" half is simulated by a script).

## Open questions

- Finding 1's fix is in NEW_FLAGS, whose comment says "flags since 1.4.1"; `--vision-exe` is since 1.4.3 - the
  comment now reads a little wide. Left as it is (the table's purpose is "not older than 1.4.1", and both new
  flags belong).
- Second-list items 1 and 2 are design calls (a cancel check and a size cap for videos; the eager image-marker
  check), not faults with one right answer - they wait for the manager's word.