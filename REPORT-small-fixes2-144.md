# REPORT-small-fixes2-144 - five small faults users can see

Base: saguaro/q1-int-144 (992e78ce9f). CPU only throughout: no card, no model start, no engine run.
One commit per numbered step that needed one; items 1-4 were already fixed on the base (the plan's
"check first that it is still there" - they are not), verified here with their pinning tests and
named with file:line. Item 5 was still there and is fixed, tested and committed (66c7697f24).

## Done / not done (honest)

1. **Setup with the HIP backend refuses --gpus 0 - NOT PRESENT (already fixed on the base).**
   The HIP check's --gpus branch takes a lone number as --gpu N does: `saguaro.py:1539-1554`
   (check_hip_pc), and keep_config_gpus passes either shape through (`saguaro.py:2054-2068`).
   Fixed on the base by 3ee0dd97e1 (host-small-144 item 1); pinning test
   `tools/test_maya_hip.py::HipSetupTests::test_a_lone_gpus_names_one_card`. No change needed.

2. **The server's model-switch log line names the target twice - NOT PRESENT (already fixed on the base).**
   The Models page's Switch line names the model loaded before and the target: `serve/server.py:9679`
   (_switch_log) and `serve/server.py:11201` (`svc.model or "none"`, the target beside it). Fixed on the
   base by f2abd58ff7 (host-small-144 item 2); pinning test `serve/test_switch_who.py` (15 tests).
   No change needed.

3. **saguaro-model --engines names only QFN and Ling - NOT PRESENT (already fixed on the base).**
   `app/model_host/main.cpp:43-64` prints one line per family the build carries - QFN, Ling, GLM,
   DeepSeek, Hy4, MiniMax - each under its SAGUARO_HOST_<NAME> macro. Added on the base by
   dda0ca81db (ports-server-144 step 2); pinned by each family's `test_the_marker_is_in_the_hosts_source`
   (serve/test_{glm,ds4,hy4,mm3}_host.py) and the carries file reads. No change needed.

4. **The start banner names 'saguaro-qfn' for Qwen although the model host serves it - NOT PRESENT
   (already fixed on the base).** `saguaro.py:9225-9234` (start_label) names the config as the model
   host's where serve/qfn_host.py would serve it, and `tools/maya_quants.py:602-604` (config_label) +
   `tools/maya_quants.py:414-419` (shown) print "(saguaro-model)" beside the Qwen name. Fixed on the
   base by 4f1f64ae50 (host-texts-144 item 1); pinning tests `tools/test_setup_qfn.py`
   (test_the_label_names_the_engine_that_runs) and `tools/test_maya_quants.py` (27 tests). No change needed.

5. **SAGUARO_<NAME>_HOST=1 where the installed saguaro-model does not carry the family - WAS THERE,
   FIXED.** GLM, DS4, HY4, MM3 are not in saguaro.py's HOST_PAIRED (saguaro.py:3353), so installs do
   not build the host with them; with =1 the config was translated and handed to saguaro-model, which
   answered "no family 'glm' is registered" from inside the engine (app/model_host/host_main.cpp:817).
   Now Port.served() reads the carries marker off the host binary whenever the switch asks for the
   host (serve/families/host_port.py:179-183) and refuses in plain words - the switch, the binary's
   path, the family - before anything launches; serve/server.py:13405 turns it into the same ap.error
   line every other refusal carries, with the family's WAY_BACK beside it ("SAGUARO_GLM_HOST=0 ...
   starts this config on saguaro-glm instead"). A missing saguaro-model keeps its own plain refusal
   (host_port.py:57). The default (switch unset) is untouched: not carried, the old program serves.

   Files: serve/families/host_port.py, serve/test_{glm,ds4,hy4,mm3}_host.py. Commit 66c7697f24.
   Tests (each fails without the fix - shown by disabling the check: "ValueError not raised"):
   - test_served_refuses_a_host_without_the_family_when_asked in each of the four modules.
   - The wiring classes now test both sides with the built toy: the toy as it is (no family) is refused
     before anything launches - log carries the refusal and the way back, no host line, no
     "no family" line; the toy with the family's marker appended (bytes after the ELF, it still runs)
     is translated and started, its own "no family" refusal proving the host, not the old program,
     was asked. The old wiring tests pinned the fail-inside-the-engine behaviour; they are updated.

## Tests run (CPU only, one module at a time, venv python)

| module | result |
|---|---|
| tools.test_maya_hip | 68 OK (item 1's pin) |
| serve.test_switch_who | 15 OK (item 2's pin) |
| tools.test_maya_quants | 27 OK (item 4's pin) |
| tools.test_setup_qfn | 238 OK, 1 skipped (item 4's pin) |
| serve.test_glm_host | 21 OK (2 wiring skip without toy; 21 OK with) |
| serve.test_ds4_host | 20 OK (same) |
| serve.test_hy4_host | 20 OK (same) |
| serve.test_mm3_host | 20 OK (same) |
| tools/check_env_ban.py | clean (3204 reads, all allowed - no new SAGUARO_* read; the fix reads the existing switches only) |

The toy (saguaro-model-toy) was built CPU-only for the wiring tests: cmake configure + the one target,
`nice -n 10`, 6 jobs, under scratch/build-toy (gitignored). With MODEL_HOST_TEST_TOY set, the four
wiring classes run and pass (81 OK across the four modules).

Manual smoke of the refusal and the carried path through serve/server.py itself (fake configs under
scratch/smoke): no marker -> "SAGUARO_GLM_HOST=1 asks for the model host, but this install's
saguaro-model (...) was not built with the glm family.  SAGUARO_GLM_HOST=0 ... starts this config on
saguaro-glm instead", process exits; marker present -> "the model host (saguaro-model) serves this
GLM-5.3-Flash config" and the host is started.

## HIP / CUDA

The branch's changed files (992e78ce9f..HEAD) are five Python files - no HIP part, no CUDA target
touched, so no -fsyntax-only and no nvcc run was needed. Items 1-4 changed nothing on this branch
(they are base commits).

## GPU tests left to the manager

None new: item 5 is a start-time refusal that happens before any GPU work, and the four families'
card behaviour is untouched. The card checks that remain open are the ones the ports' own reports
book (the four families' card tests that keep DEFAULT_HOST False - PLAN-ports-server-144).

## Open questions

- The same =1-without-the-family class exists in serve/qfn_host.py, serve/families/ling.py and
  serve/families/ik2.py (their own wanted/served, not Port), but those three ARE in HOST_PAIRED or
  built with saguaro-qfn's pair (engine_targets), so a normal install always carries them; the plan
  scoped item 5 to GLM, DS4, HY4, MM3 and I kept that scope. Say the word if the other three should
  carry the same check.
- Nothing else outstanding; no setup MENU texts touched (the plan's hold point).