# inkling-copies-145 - code review

Verdict: FIX-FIRST

The code is correct, tested and feature-OFF-safe; the FIX-FIRST grounds are four plan-required report/design
deliverables the report never carried (F1-F4 below). All four are coder-fixable in a short pass - none is a
manager action, a missing tool or a scope decision - so this review writes no BLOCKED.md.

## What was reviewed

`git diff e13bdd9427ba8c82ee46e56d3e955d572e2e8f2e..HEAD` - four commits (52aa6e1414 step 1, cfdd761d9d step 2,
5fbf34eac1 step 3+4a, 847ea957ab host_missing), ten Python files, no C++ and no HIP part. Against
PLAN-inkling-copies-145.md (incl. Ken's 12-30 evening note and the 12-30 18:55 found-on-cards section) and
REPORT-inkling-copies-145.md. No AI attribution in any commit; no secrets; no paths outside the repo.

## Findings

### FIX-FIRST (plan-required deliverables missing)

- **F1. Step 1's "say which" about chats moving between copies is not in the report.** PLAN line 9-10: "a chat
  moving between copies (a tp2 chat's state: does the move work? if not, it stays on its copy and is read again;
  say which)". REPORT-inkling-copies-145.md (lines 2, 8) never states it. The answer exists in the code and only
  needs saying: `copies_move` is OFF by default and "not to be turned on before two faults are fixed ... It showed
  no gain on 4 T4s (12-25)" (serve/host_copies.py:19-23) - a tp2 chat stays on its copy and is read again.
- **F2. Step 4a's "say what is known of its quality against f16" is not in the report.** PLAN line 17-18. The
  report lists "KL of FP8 against f16" as open (REPORT line 8) but says nothing about what is already known - and
  what is known is in the repo: with `SAGUARO_IK2_KV=fp8`, 5 of 48 top-1 tokens differ from float64 and KL mean is
  8.3e-3 (vs 8.5e-4 at f16), "so FP16 is the default" (docs/INKLING2.md:217-220). The pair config deliberately
  overrides to FP8 for memory; the report must state that trade-off so the default is chosen with open eyes.
- **F3. Ken's 12-30 evening note requires "only a short design here" for 4b - and no design exists.** PLAN line
  33: "the 1M window (4b) becomes its own job, inkling-pair-window-145: only a short design here"; the plan's 4b
  (lines 20-23) says such a design covers "file, functions, tests". A repo-wide search finds the job name only in
  the plan, the report's open-items line and two one-line code comments (families/ik2.py:387,
  serve/families/ik2.py:232). The tp2 K/V window (newest cells on the card, older ones in pinned RAM; each half its
  own window and staging pair; read how QFN and Glimmer's pair do it) needs the short design written.
- **F4. The report does not carry "the exact card test (below) with commands".** PLAN line 27. REPORT line 7 gives
  the manager's 12-30 18:55 results but no commands; the remaining card items (old engine beside it for the same
  prompts; 30K read; a 256K chat with a second one coming in and the early fact recalled; 1M once 4b is in; plus
  the setup's own config, which "has not run on cards yet" - REPORT line 8) are not restated with commands.

### Nits (non-blocking)

- **N1.** saguaro.py:2384 - the copies summary line "{len(chosen)} cards as {len(chosen) // 2} pairs" does not
  mention a leftover card for an odd count; set_up_ik2 does say it ("not used (no partner)", saguaro.py:17530-17531).
- **N2.** saguaro.py:2085-2087 - the new ik2 >2-card refusal fires before the "GPU i cannot be used (not found)"
  check, so `--gpus 0,1,9` on a 2-card PC gets the copies message (suggesting "--gpus 0,1,2,3") instead of naming
  the missing card. Outcome unchanged (refusal either way).
- **N3.** tools/test_setup_all_gpus.py:76 - the YES_PICK comment "(ik2_fit.layout: one where the largest holds
  every expert, else two)" is stale for the 4x T4 box now that the value is [0, 1, 2, 3] (copies); the comment was
  not updated and the line's alignment broke.
- **N4.** REPORT line 10 - the Tests list omits serve.test_ik2_pictures (the diff adds
  test_pictures_without_their_reader_are_said there; green, 17 OK) and serve.test_two_chats_default (named in
  cfdd761d9d; green, 7 OK). The report should list every module run.

### Observations (for the manager, not the coder)

- **O1.** The setup's copies config writes neither "session_dir" nor SAGUARO_IK2_SLOT_DIR
  (saguaro.py:17418-17460), so HostCopies prints "chats are not saved" (pinned by serve/test_host_copies.py:77-84)
  and a restart loses chats. That is faithful to Glimmer ("like Glimmer", PLAN line 12;
  docs/models/glimmer.md:85 makes disk-keeping a manual "session_dir" entry), but differs from the one-card /
  one-pair ik2 setup, which writes SAGUARO_IK2_SLOT_DIR via kept_conversations (saguaro.py:17397). The per-copy
  session-folder mechanism itself is delivered and tested (serve/host_copies.py:121-122 -> copy-0/copy-1,
  serve/test_host_copies.py:41; to_host maps SAGUARO_IK2_SLOT_DIR -> session_dir=<slot>/host,
  serve/families/ik2.py:326-329). The manager's remaining card test includes "restart with chats restored" on the
  setup's own config - that item needs a "session_dir" in the config (or a follow-up that writes it).
- **O2.** The plan (line 4) references two drafts beside the plan file (Inkling-2-Mini-UD-Q4_K_XL.DRAFT.json,
  llama-swap.DRAFT.yaml); neither is in the worktree. Harness-side - no numbered item requires them and the config
  shape is pinned by the tests.
- **O3.** The owed FP8-vs-f16 KL check is not in the plan's card-test list (lines 28-29); the report lists it open
  (line 8). The manager should add it to the card-test run.
- **O4.** The report's open item "the engine books every chat's full context although K/V grows as used" is
  confirmed engine behaviour: the core books rows x whole-context K/V at load (runtime/mem/.../planner.hpp:341-347,
  "Counting that reservation is what makes the verdict match the engine's own load line"); per-token K/V halves
  across the pair (models/ik2/ik2_spec.hpp:434) and dense weights count whole (ik2_spec.hpp:483). The setup's
  default matches the engine (pair_fits/pair_context, families/ik2.py:364-395). Dynamic booking would be engine
  work, not this branch's.

## Correctness checks (no findings)

- **pair_fits / pair_context math** (families/ik2.py:364-395): need = dense (3.6 GiB) + experts/2 (7.35) +
  rows x ctx x KV_BYTES[fp8] / 2 / GiB; a 16 GB-class pair (15.0 GiB) fits 131072 with 2 chats and not 262144 -
  matching the 12-30 18:55 card run (config that loads: max_context 131072) and the 4.00 GiB refusal at 262144
  (2 rows x 262144 cells x 8 KiB). The 18:55 booking question is answered in the report and code: the engine counts
  every row's full context (planner.hpp:341-347), not f16.
- **Translation** (serve/families/ik2.py:213-239): tp==2 with an even n>=4 becomes n copies [[2k, 2k+1]]; an odd
  count, --kv-streaming and the three old shapes are refused/pinned (serve/test_ik2_host.py, 15 OK); the two old
  configs convert byte-identically.
- **Pairing** (saguaro.py:17215-17233): ik2_copies_pairs groups by socket through pci_numa - topology, never a
  card's name. **D-069 clean**: every decision reads the card's vram_gb class (families/ik2.py:471-489) and NUMA
  topology; the T4 mentions are measurement provenance (families/ik2.py:359, serve/host_copies.py:23), not inputs.
- **HostCopies.mmproj** (serve/host_copies.py:596-597) matches ModelHostEngine.mmproj (serve/model_host.py:330)
  and is what the picture module reads (serve/families/ik2_vision.py:208); the no-mmproj refusal wording is
  unchanged, and the copies case is pinned (serve/test_ik2_pictures.py).
- **host_missing** (tools/config_values.py:202, 215-219): a glimmer/ik2 config with mmproj but no vision_exe is
  said before the load - it fires via models.missing at the Models page Switch (serve/admin.py:267), before the
  restart; healthy setup-written configs are unaffected (mmproj and vision_exe go in together, saguaro.py:17437-17438).
- **Feature OFF unchanged**: the new branches fire only on cuda + >2 cards (saguaro.py:2085, 17524), an even n>=4
  copies conversion (serve/families/ik2.py:213-221), or a glimmer/ik2 config with mmproj but no vision_exe
  (tools/config_values.py:215). One card, one pair, hip/metal/intel and the old configs take the same paths as at
  the base; the only feature-OFF text change is the ik2 >2-card refusal message, which now also mentions copies
  (same outcome: refusal).
- **No new locks, threads or stdout sites**; HostCopies.mmproj is a pure read; serve/qfn_engine.py (generated) is
  untouched; no build-time paths outside the repo (the /sys/bus/pci read is the pre-existing pci_numa runtime
  pattern); no new SAGUARO_* env reads (SAGUARO_IK2_KV is pre-existing); check_env_ban passes.
- **Tests**: the only changed assertion is the YES_PICK line (tools/test_setup_all_gpus.py:76, [0, 1] -> [0, 1, 2, 3]
  for the 4x T4 box - a legitimate pin of the new copies pick, the 2x P40 column unchanged); every other test
  change is a pure addition. No "answered" -> "refused" flip, no weakened assertion.

## Plan conformance

| Item (PLAN-inkling-copies-145.md) | Status |
|---|---|
| 1 - "copies" with family ik2, tp2, 2 cards each: config to N engines, Inkling parts, pictures in every copy, session folders per copy, chat moving between copies ("say which"), Monitor, metrics | Code done (52aa6e1414; per-copy session folders serve/host_copies.py:121-122 tested; Monitor/metrics come via the shared HostCopies path, serve/server.py:13704). The plan's "say which" clause (chat moves) is **missing** from the report - F1 |
| 2 - translation: --tp 2 + 2n cards becomes n copies; the two old configs keep working | Done (cfdd761d9d; serve/families/ik2.py:213-239, pinned by serve/test_ik2_host.py) |
| 3 - setup on 4+ 16 GB cards: pairs from topology never a card's name; config saguaro-inkling-2-mini-ud-q4_k_xl.json; model name Inkling-2-Mini-UD-Q4_K_XL; host is the engine; build carries SAGUARO_HOST_IK2 (HOST_PAIRED) | Done (5fbf34eac1; saguaro.py:17215-17233, 17418-17460, 17524-17532; build wiring pre-existing: CMakeLists.txt:158-169, 2391, 4059-4063; saguaro.py:3395 HOST_PAIRED) |
| 4a - FP8 K/V on the pair + the largest context the plan can really back; "say what is known of its quality against f16"; KL check owed on the card | Code done (5fbf34eac1; pair_fits/pair_context, families/ik2.py:358-395 - 131072 on a 16 GB pair with 2 chats, matching the card's load and the 4.00 GiB refusal). The report's "say what is known" clause is **missing** - F2. The KL card check is the manager's (correctly listed open) but is not in the plan's card-test list - O3 |
| 4b - 1M window: Ken's 12-30 evening note, "only a short design here" (inkling-pair-window-145) | **Missing** - no design anywhere in the worktree - F3 |
| 4c - speed deep in a context, from the old figures, in the report | Not in Ken's 12-30 evening scope ("Finish steps 1-3 and 4a first and report"); unassigned by the note - flagged to the manager, not counted against the coder |
| Tests - fake devices/engines for 1-4; the setup's config golden files; whole serve tests that touch copies; CUDA build of saguaro-model with -DSAGUARO_HOST_IK2=ON | Done - 11 modules green (below); the CUDA build is not triggered by this diff (no C++ changed) and the wiring is verified statically - see Gates |
| Report + "the exact card test (below) with commands" | Report exists; the card test with commands is **missing** from it - F4 |
| Ken 12-30 evening - one server, one config, one model name, "copies" exactly as Glimmer's, never two models/servers | Done (5fbf34eac1; one config written by write_config_ik2_copies, one HostCopies engine) |
| 18:55 - check whether the plan counts f16 or every row's full context; fix the plan; setup default = the largest context that fits | Done in substance (the report + families/ik2.py:364-395 book rows x whole-context K/V as the engine does - planner.hpp:341-347; default 131072). The PLAN file's own ~260-380K estimate text is unchanged - the plan file is harness-managed (git-excluded); the correction lives in the report and code |
| 18:55 - a config without vision_exe but with mmproj must say so before the load | Done (847ea957ab; tools/config_values.py:215-219, fires before the load via serve/admin.py:267; pinned by serve/test_ik2_pictures.py) |

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent (verified); ref/RULES.md (1.4.1 and the
12-28 additions) and the brief's D-069 checked instead.

## Gates run (CPU only, no GPU)

- Test modules, one at a time, all rc 0: tools.test_setup_ik2 (92 OK), tools.test_setup_all_gpus (4 OK),
  tools.test_setup_menus (22 OK), tools.test_setup_glimmer (50 OK), tools.test_setup_plan (62 OK),
  tools.test_setup_dash (45 OK), tools.test_setup_matrix144 (22 OK), serve.test_host_copies (62 OK, 13 skipped -
  the toy-host build), serve.test_ik2_host (15 OK), serve.test_ik2_pictures (17 OK), serve.test_two_chats_default
  (7 OK).
- tools/check_env_ban.py: rc 0 (3164 reads, all in the allowlist).
- CUDA build: not triggered - the diff is ten Python files; no CUDA/HIP target or file changed. The
  -DSAGUARO_HOST_IK2=ON wiring is pre-existing and verified statically: CMakeLists.txt:158-169 (SAGUARO_HOST_IK2 ON
  for every non-Apple build), :2391 (ik2_engine), :4059-4063 (SAGUARO_HOST_${_F}=1 for saguaro-model),
  saguaro.py:3395 (HOST_PAIRED pairs the ik2 build with the model host). The branch builds on the base
  (e13bdd94, one-host-145); the full build belongs to integration.
- HIP check: no file in the branch has a HIP part - no HIP check needed (stated, per instruction).
- GPU tests owed to the manager (never a FIX-FIRST ground): the plan's card test on mangonel, all four cards as two
  separate pairs - load; 1, 2, 4 chats; old engine beside it for the same prompts; 30K read; picture in each copy;
  restart with chats restored (see O1 - the setup's own config needs a session_dir for that item); a 256K chat with
  a second one coming in, the early fact recalled; 1M once inkling-pair-window-145 is in; plus the owed FP8-vs-f16
  KL (O3) and the setup's own config on cards (REPORT line 8).