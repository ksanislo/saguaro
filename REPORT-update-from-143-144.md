# REPORT-update-from-143-144

What a user on 1.4.3 gets when they update to 1.4.4 (`./saguaro.sh --update`, followed in the code from the
v1.4.3 tag to this HEAD), the tests that prove it, and the two wrong things found and fixed.  Base:
saguaro/q1-int-144.  Rules: ref/RULES.md.  No GPU, no live install touched: a scratch clone at v1.4.3 under
./scratch/v143 (read-only reference), dry runs and fakes; every temp folder under ./scratch/tmp.

Commits (this branch, in order):

- `302165e9e0` step 2: tools/test_update_ling_host.py (4 tests)
- `79026d3c86` step 3: serve/test_ling_host.py's LingHostSavedChats (2 tests)
- `bf38766f14` fix: the mate rebuild's line names the install's family (saguaro.py:4458-4463)
- `813f3f8688` step 2 fix: the switch's =1 against a host without the family is refused before anything
  launches (serve/families/ling.py, serve/families/ik2.py + the three test modules)
- `408873ca1d` step 4: tools/test_setup_ling.py's two fresh-setup tests

## Step 1 - the update, per user, in the code

The stock path (`saguaro.py`'s `do_update`, saguaro.py:5814), which every user's `./saguaro.sh --update`
follows: the folder's one lock (saguaro.py:5752), the checkout moves to the ref (checkout_ref, saguaro.py:4898,
called saguaro.py:5857), and because the code under the process moved it re-execs once with the NEW version's
saguaro.py (saguaro.py:5860-5871) - so from the first config onward the update runs by 1.4.4's rules.  Then per
config: the refusal check before anything is built (saguaro.py:5893), the config migrations (saguaro.py:5934-5990),
the backend's build folder (saguaro.py:6014), the running engine moved aside where a process holds it
(aside_if_in_use, saguaro.py:4964, called saguaro.py:6027), the engine from before copied out of the build's reach
(UPDATE_PREV_DIR, saguaro.py:6040-6113), the build-stamp verdict (engine_stamp_verdict, saguaro.py:4228, called
saguaro.py:6125; the mate check saguaro.py:4263-4267), the clean rebuild (stamp_clean_rebuild, saguaro.py:4426 ->
rebuild_engine_target saguaro.py:4346 -> compile_engine saguaro.py:3401 on CUDA / compile_engine_hip saguaro.py:3782
on HIP), the picture reader (refresh_vision, saguaro.py:4661, called saguaro.py:6159), the CTX-8 plan check
(plan_verdict saguaro.py:5270, called saguaro.py:6203; cancel saguaro.py:6232 restores every config the run touched,
restore_config_before_update saguaro.py:5417, and the checkout), and the ending line: "the server is not started -
restart it in the supervisor" (saguaro.py:6285).  Nothing is ever compiled at the first start after a CLI
`--update`: the stamps the update writes (clean_build_done, saguaro.py:3552) make the start's refresh_engine
(saguaro.py:4089, called saguaro.py:9360) answer "current" - the plan's premise holds on this path.  (The
dashboard's own Update button is a different path: the server fetches and merges, ends with exit 75
(serve/update.py:348), and saguaro.py starts the new version (after_server, saguaro.py:9666-9706) - THERE the
changed engines compile at the first start, "a few minutes" (say_building_soon, saguaro.py:4138; serve/update.py:345's
own line says so).  The page shows nothing - connection refused - from the click until the new server binds:
fetch/merge (seconds-minutes, the network) + the compile (the engine set below) + the model load.  A CLI
`--update` never touches the running page: the old server keeps serving on the old engine's inode (Linux) or the
renamed-aside .exe (Windows) until the supervisor restarts it, and that restart is start + model load only.)

Which targets one build makes: engine_targets (saguaro.py:3368) - saguaro-qfn pairs with saguaro-model;
HOST_PAIRED = {saguaro-ik2, saguaro-ling} (saguaro.py:3353) pairs each with saguaro-model too, with the family's
flag (host_family_flags, saguaro.py:3356: -DSAGUARO_HOST_LING=ON / -DSAGUARO_HOST_IK2=ON, plus every family the
build folder already holds); a Mac, Windows and cards below compute capability 6.1 build the one target alone
(saguaro.py:3372-3377).  The Port families (GLM, DeepSeek, Hy4, MiniMax) are ported but not proven: nobody
compiles a second program for them (saguaro.py:3350-3353's comment).

| user | engines compiled during the update | config keys that change | engine that serves afterwards | the page | `--update --ref v1.4.3` back |
|---|---|---|---|---|---|
| Qwen, Linux NVIDIA (build/qfn/saguaro-qfn) | saguaro-qfn + saguaro-model, one cmake call (saguaro.py:3379-3385) | Qwen4 only: old engine name -> saguaro-qfn (saguaro.py:18866), draft floor 0.7->0.5 (:18877), the turbo declaration (:5937), renamed 1.3 env names if carried (:5947-5956), live-config tuning keys dropped/reported (:5960-5963) | the model host on Linux (serve/qfn_host.py:109 wanted; the server's loop serve/server.py:13412-13429); the banner names saguaro-model's (CHANGELOG 1.4.4) | untouched during a CLI update; a dashboard update: down through fetch/merge + the qfn+host compile + the load | engines rebuilt from 1.4.3's tree (1.4.3 pairs qfn+host too); the host keeps Qwen's configs; chats and config as below |
| Qwen, Linux AMD (build-hip) | saguaro-qfn + saguaro-model in build-hip (compile_engine_hip, saguaro.py:3782, targets saguaro.py:3808) | as above | the model host (wanted allows hip, serve/qfn_host.py:116) | as above | as above (1.4.3's HIP path pairs the same) |
| Ling, 1-2 NVIDIA cards, Linux (build/saguaro-ling) | saguaro-ling + saguaro-model with -DSAGUARO_HOST_LING=ON (HOST_PAIRED saguaro.py:3353; a current Ling engine still builds the missing/stale host, saguaro.py:4263-4267 - tested) | none of its own: the config starts without a change (CHANGELOG 1.4.4); the shared migrations above only touch a config carrying renamed 1.3 env or tuning-table keys | **saguaro-model from now on** (serve/families/ling.py:121 wanted: Linux, cuda, at most HOST_CARDS=2 cards, the host carries the family - the marker app/model_host/main.cpp:49 read from the file, serve/families/ling.py:89; the server's loop serve/server.py:13434-13451; SAGUARO_LING_HOST=0 goes back) | untouched during a CLI update; a dashboard update: down through fetch/merge + the ling+host compile + the load | 1.4.3's engine_targets pairs only qfn+host (scratch/v143/saguaro.py:3326): saguaro-ling rebuilds from 1.4.3's tree, 1.4.4's saguaro-model stays in build/ unused by the Ling config, and 1.4.3 has no serve/families/ling.py - saguaro-ling serves, as before |
| Ling, 3+ NVIDIA cards | the same two (the pairing does not count cards) | none | saguaro-ling (wanted: cards > 2, serve/families/ling.py:132-136) | as above | as above |
| Ling, AMD (build-hip) | saguaro-ling + saguaro-model in build-hip (the HIP path pairs too) | none | saguaro-ling (wanted: backend != cuda, serve/families/ling.py:132; the RX 9070 XT writes 75 on saguaro-ling vs 36-59 on the host, serve/families/ling.py:26-27) | as above | as above |
| Inkling, Linux | saguaro-ik2 + saguaro-model with -DSAGUARO_HOST_IK2=ON (HOST_PAIRED; "the setup builds that host for it and for Ling, so an ordinary install has both", CHANGELOG 1.4.4) | the shared migrations only | saguaro-ik2 (HOST_DEFAULT off, serve/families/ik2.py:24, :100; SAGUARO_IK2_HOST=1 asks for the host) | as above | 1.4.3 built saguaro-ik2 alone; it rebuilds from 1.4.3's tree; the host stays unused by the config |
| GLM, Linux | maya alone (not HOST_PAIRED: "an install does not build a host that carries them", CHANGELOG 1.4.4) | deleted 1.3 GLM env names dropped with a reason line (serve/server.py's DELETED_ENV_NAMES via tools/migrate_renamed_env.py), the shared migrations | maya (SAGUARO_GLM_HOST=1 against a host without GLM is refused in plain words with the way back, serve/families/host_port.py:180-185) | as above | maya rebuilds from 1.4.3's tree |
| Mac | the config's one target alone (engine_targets saguaro.py:3372-3373): maya-metal, qfn's Metal engine, or saguaro-model's Metal build (compile_engine_metal_modelhost saguaro.py:3964) - Ling is not offered (families/ling.py:392 unsupported) | Qwen4's Mac vision reader -> vision-qfn (saguaro.py:18852) + the shared migrations | as the config names (no host switch on darwin: serve/families/ling.py:125, qfn_host.py:111) | as above | the Metal engines rebuild from 1.4.3's tree |
| Windows | the config's one target alone (engine_targets saguaro.py:3372); a running .exe cannot be replaced: it is moved aside and the new engine built at the config's path, so the update never stops the server it updates under (aside_if_in_use saguaro.py:4964, do_update's docstring saguaro.py:5814-5836) | the shared migrations | the config's own engine (Ling stays saguaro-ling; the host pairs nowhere: saguaro.py:3372; qfn_host.py:116 "Windows: only when asked") | as above | the engines rebuild from 1.4.3's tree |

Saved chats and configs under `--update --ref v1.4.3` (every user): the update and the rollback touch only the
engine binaries, their stamps, the configs and the picture readers - never a session file.  Ling's .lingrp restore
points stay exactly where saguaro-ling reads them (the host never reads or writes them, below); the host's own
conversation store (<model folder>/saguaro-ling/host, serve/families/ling.py:415) is ignored by 1.4.3 - chats
saved there during a 1.4.4 host run are orphaned, never deleted (saves are a cache, D-060).  The configs stay as
1.4.4's migrations left them (a CTX-8 cancel restores the engines, stamps, readers and the checkout - not the
config's content, saguaro.py:5417-5430; the .bak copies stay beside), and 1.4.3 reads them: every settings key a
1.4.4 migration can write exists in 1.4.3's schema (checked against both config/settings.toml: the four HEAD-only
keys are the new sm61_* Pascal settings, and none of them is a rename or migration target), so 1.4.3's
unknown-key stop (CFG-1, scratch/v143/serve/server.py:12680) is never reached.

## Step 2 - proved with tests (tools/test_update_ling_host.py, 4 tests)

A 1.4.3 Ling install (one config naming build/saguaro-ling, the older stamp, no saguaro-model), the compiler
replaced:

1. `test_the_update_builds_the_model_host_before_the_restart` - the update builds saguaro-model BEFORE the
   restart: one cmake call, both targets, -DSAGUARO_HOST_LING=ON; the run says "the server is not started -
   restart it in the supervisor", so the host is there before the supervisor's restart; the start's side then
   serves the config on it (wanted -> to_host -> engine "model-host").
2. `test_a_current_ling_engine_still_builds_the_host` - the mate check (saguaro.py:4263-4267): a Ling engine
   whose stamp IS the tree's still gets its missing saguaro-model from the update.
3. `test_a_failed_build_leaves_ling_on_saguaro_ling_not_a_server_that_cannot_start` - the build fails: rc 1, the
   engine and the stamps from before back, the checkout on the new code, the run ends with its plain "[X] not up
   to date" line; the restart then reads the config as saguaro-ling's (the old host - or no host - carries no Ling
   marker), served() returns the config untouched, and the user's own SAGUARO_LING_HOST=1 against that host is
   refused in plain words before anything launches.
4. `test_the_plain_line_is_the_servers_when_the_host_cannot_serve_the_config` - a host that carries Ling but a
   config it cannot translate: the server's plain line "[saguaro] saguaro-ling serves this config: ..." (the
   server's fallback, serve/server.py:13444); only the switch's =1 turns the same config into a refusal.

The class patches sys.platform to linux (RULES 12-29: the suite also runs on a Mac, where wanted() is false by
its own rule).

**Found and fixed (813f3f8688):** serve/families/ling.py's and ik2.py's own served() lacked the
small-fixes2-144 item 5 check the Port families answer with (serve/families/host_port.py:180-185):
SAGUARO_LING_HOST=1 (or SAGUARO_IK2_HOST=1) against an install whose saguaro-model does not carry the family -
a 1.4.3 host, or one built without the family's flag, exactly what a failed update build leaves - started a
saguaro-model that ends at "no family 'ling' is registered" (app/model_host/host_main.cpp:856): a server that
cannot start.  Both now refuse in plain words with the way back beside it (serve/server.py's ap.error,
serve/server.py:13441), before anything launches.  Tests: serve/test_ling_host.py's
test_the_asked_host_without_the_family_is_refused_before_anything_launches, serve/test_ik2_host.py's same-named
test, and the failed-build walk's last section.

**Found and fixed (bf38766f14):** the mate rebuild's line (saguaro.py:4458-4463) said "saguaro-model, which
serves Qwen's configs, is missing or not this tree's" for a Ling or Inkling config too; it now names the
install's family ("the model host this family's engine rides with"), the Qwen wording staying Qwen's alone -
pinned by the step-2 mate-check test.

## Step 3 - saguaro-ling's saved chats on the model host (serve/test_ling_host.py's LingHostSavedChats, 2 tests)

The host IGNORES them - never reads them, never fails on them, and says so in one plain line at the start:
serve/families/ling.py:376-380 ("the engine's restore points under <where> are not read on the model host (saves
are a cache, D-060); it keeps its own conversation store"; the old engine's --restore-dir-max-mb rides in the
line, named, never applied).  The tests pin: no --restore-dir on the host's command line; the .lingrp files byte
for byte as they were after the translation (a rollback to saguaro-ling finds them untouched); the note names the
folder, D-060 and the old cap.

Session folder: the host's own, <model folder>/saguaro-ling/host - a sibling of the old restore-points folder
(serve/families/ling.py:415; a config's "session_dir" wins).  Size cap: the host's session cap, not the old
engine's - --session-gib (0/auto: the disk's figures decide), --session-keep-free-gb (16 by default),
--session-old-days (7): app/model_host/host_main.cpp:114-115, :1219; the config's keys ride through
serve/model_host.py:91-93.  The old engine's restore folder keeps its own rule (1.4.4: the disk decides, scaled
to a snapshot's size, CHANGELOG 1.4.3's line - untouched by the host).

## Step 4 - a fresh setup of Ling (tools/test_setup_ling.py, 2 tests)

- `test_a_fresh_nvidia_setup_builds_both_programs` - the setup's engine step (build_step saguaro.py:4017 ->
  compile_engine) makes ONE cmake call with both targets and -DSAGUARO_HOST_LING=ON on NVIDIA, so the first start
  after the setup has the host.  (The AMD twin was already pinned - test_the_amd_build_says_the_file_it_built -
  and the start/refresh path's tools/test_maya_refresh_targets.py.)
- `test_a_fresh_setup_s_config_is_the_one_the_host_serves` - the check at the end: the config
  write_config_ling wrote (saguaro.py:17790) is the one the model host serves - the family's fit check (step 2's
  LINGF.verdict, families/ling.py) says "fits" for the shape written; every flag translates (the pack, the cards,
  the context, --kv f16, --drafting auto -> draft 3); the session folder is the host's own beside the model; the
  old restore folder is never handed over and the note says so; the menu's installer record (family, size) is on
  the config.  The menu itself (the model question's row, the size picker) was already pinned by the module's
  Picker class.

## Tests run and their results (all CPU-only, one at a time, TMPDIR under scratch/)

| module | result |
|---|---|
| serve.test_ling_host | 44 tests OK (1 skipped: MODEL_HOST_TEST_TOY names no built toy - needs a card build) |
| serve.test_ik2_host | 13 tests OK |
| tools.test_update_ling_host | 4 tests OK (new) |
| tools.test_setup_ling | 41 tests OK (2 new) |
| tools.test_update_cli | 90 tests OK |
| tools.test_update_walk | 3 tests OK |
| tools.test_update_check | 14 tests OK |
| tools.test_build_stamp | 42 tests OK |
| tools.test_maya_refresh_targets | 5 tests OK |

HIP: no C++/HIP file is touched by this branch (Python only: saguaro.py, serve/families/{ling,ik2}.py, the four
test modules) - no HIP check owed, and none run.  CUDA: no build target is touched - no CUDA build owed, and none
run.  The v1.4.3 reference clone (scratch/v143) was read-only.

GPU tests left to the manager (none run here - the cards serve other work):

1. A real 1.4.3 -> 1.4.4 update on a one-T4 (or T4-pair / P40) machine with Ling installed: the update's two
   engines compile, the restart's load line is "the model host (saguaro-model) serves this Ling-3.2-air config",
   and the CHANGELOG's card figures hold (P40 35-37 tok/s writing, two chats at once; T4 level 38-41).
2. The 3-card Ling machine: the update builds the host, saguaro-ling serves (the load line names saguaro-ling).
3. The RX 9070 XT: the update builds both, saguaro-ling serves at 75 tok/s (GPU_MAX_HW_QUEUES=8's line).
4. A failed host build on a card (kill the compiler mid-build): the rollback, then the start on saguaro-ling,
   and SAGUARO_LING_HOST=1 refused with the plain line and the way back, no engine launched.
5. The dashboard Update button end to end on one machine: the page down through the compile, back on the new
   version, the saved chats and the config as this report's table says.
6. The 1.4.0 soak on every host (RULES.md:4).

## Open questions

- The dashboard-update page-down time is unmeasured (fetch/merge + compile + load; the compile's minutes vary
  with the PC) - the manager's card run 5 would put numbers on it.
- Ling on 3+ cards and on AMD still compiles saguaro-model (the pairing counts no cards and no backend beyond
  cuda/hip): deliberate per the CHANGELOG ("an ordinary install has both"), but it is a second program an AMD or
  3-card install never runs for Ling - say if the manager wants the pairing gated.
- Chats saved on the host (<model>/saguaro-ling/host) are orphaned by a rollback to 1.4.3 - by design (D-060:
  saves are a cache), recorded here so nobody reads it as a loss bug.
- ik2's carries marker is a different kind of literal (b"inkling2_loop", app/model_host/families.hpp's stamp,
  serve/families/ik2.py:31) from the other families' "saguaro-model: carries the X family" line
  (app/model_host/main.cpp:49-61); left as it is, noted for whoever unifies them.
- The step-2 tests' fake install uses v1.4.3/v1.4.4 tags of a throwaway repo; the real 1.4.3 -> HEAD walk of the
  migrations themselves (tools/test_migrate_renamed_env.py, tools/test_migrate_live_config.py) is covered by
  their own modules, not re-run here (the plan names no module; the update's own modules above were).