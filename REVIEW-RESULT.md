# inkling-copies-145 - code review (re-review after the fix pass)

Verdict: MERGE

The previous review (029e76c4e1, FIX-FIRST on four plan-required deliverables F1-F4 and nits N1-N4) is fully
answered: every finding is fixed on its own commit and verified below against the code, the report and the docs.
All 11 test modules the report names re-run green here one at a time, check_env_ban is clean, D-069 is clean,
and the fix pass changed no CUDA/HIP file, so no build or HIP check is triggered (stated below, with the wiring
verified statically). Nothing is deferred by the coder; the remaining GPU work is the manager's card test, listed
at the end. No BLOCKED.md: nothing needed a missing tool, file, access or a manager decision.

## What was reviewed

`git diff e13bdd9427ba8c82ee46e56d3e955d572e2e8f2e..HEAD` - 11 commits: the four step commits (52aa6e1414 step 1,
cfdd761d9d step 2, 5fbf34eac1 step 3+4a, 847ea957ab host_missing), the previous review (029e76c4e1) and the fix
pass (64bef09c46 N2, 1abe8eaee2 N1, 2260974467 N3, 7ca533fdfa F3, e088b8aa83 F1+F2+F4+N4, 61325cecd6 the fix
report). The whole diff is ten Python files plus Markdown: no C++, no CUDA, no HIP part. Against
PLAN-inkling-copies-145.md (incl. Ken's 12-30 evening note and the 12-30 18:55 found-on-cards section),
REPORT-inkling-copies-145.md and FIX-REPORT.md. No AI attribution in any commit; no secrets; no paths outside
the repo at build time (the /sys/bus/pci read is the pre-existing pci_numa runtime pattern; the /usr/local/cuda
mention is a documentation command for the manager's beta install).

## The fix pass, verified finding by finding

- **F1 (step 1's "say which" on a chat moving between copies) - fixed.** REPORT-inkling-copies-145.md:6-9 now
  states it: the chat stays on its copy and is read again; `copies_move` is OFF by default and not to be turned on
  before two faults are fixed (a busy copy's slow write-out loses MOVE_WAIT_S every turn; the learned disk speed is
  wrong in both directions; no gain on 4 T4s, 12-25) - matching the code at serve/host_copies.py:19-23 and the
  runtime warning serve/host_copies.py:339-341. Commit e088b8aa83.
- **F2 (4a's "say what is known" of FP8 against f16) - fixed.** REPORT-inkling-copies-145.md:10-13 carries the
  repo's figures - with `SAGUARO_IK2_KV=fp8`, 5 of 48 top-1 tokens differ from float64 and the KL mean is 8.3e-3
  (vs 8.5e-4 at f16) - verified against docs/INKLING2.md:217-220, and states the trade (FP16 is the engine's
  default; the copies' config overrides to FP8 for memory; the card KL is owed). Commit e088b8aa83.
- **F3 (the short 4b design, inkling-pair-window-145) - fixed.** docs/design/INKLING-PAIR-WINDOW-145.md (commit
  7ca533fdfa): what is refused today and why, how QFN's Store window and Glimmer's pair do it (the files named
  exist: engines/qfn's kv_host_growth.hpp, models/glimmer/glm_kv_tier.hpp, models/ik2/ik2_spec.hpp:172
  window_cells, src/ik2/ik2_host.hpp, src/ik2/ik2_main.cu), the five files and functions to change, and the tests
  (serve/test_ik2_host.py, tests/ik2_plan_test.cpp + tests/mem_planner_test.cpp - both exist - and
  tools/test_setup_ik2.py). File, functions, tests: the design the plan's 4b asked for.
- **F4 (the exact card test with commands) - fixed.** REPORT-inkling-copies-145.md:18-35 carries the plan's card
  test as ten numbered items with commands (production off per docs/RELEASE-CHECKS.md, the build, the load - which
  doubles as the setup's own config's first card run - 1/2/4 chats, the old engine beside it, the 30K read, the
  picture in each copy, the restart with O1's session_dir note, the 256K chat with a second coming in, 1M once the
  window is in, the owed FP8-vs-f16 KL). Every file the commands name exists (chat.py, serve/server.py,
  docs/RELEASE-CHECKS.md, docs/USING.md, saguaro.sh monitor). Commit e088b8aa83.
- **N1 (odd-count summary line) - fixed.** saguaro.py:2386-2392 now appends "; the last card has no partner and is
  not used" on an odd count. Commit 1abe8eaee2.
- **N2 (refusal order) - fixed.** The ik2 >2-card refusal moved after the "GPU i cannot be used (not found)" loop
  (saguaro.py:2104-2109), so `--gpus 0,1,9` on a 2-card box names the missing card; the loop above it guarantees
  every wanted index is in `byid` before the new `byid[i]` reads. Outcome unchanged: refusal either way. Commit
  64bef09c46.
- **N3 (stale YES_PICK comment) - fixed.** tools/test_setup_all_gpus.py:76-77 now says what the 4x T4 box picks
  (all four as copies, two pairs) and keeps the 2x P40 note; alignment fixed. Commit 2260974467.
- **N4 (the report's Tests list) - fixed.** REPORT-inkling-copies-145.md:36 names all eleven modules run,
  including serve.test_ik2_pictures and serve.test_two_chats_default. Commit e088b8aa83.

## Plan conformance

| Item (PLAN-inkling-copies-145.md) | Status |
|---|---|
| 1 - "copies" with family ik2, tp2, 2 cards each: config to N engines, the server's Inkling parts, pictures in every copy, session folders per copy, chat moving between copies ("say which"), Monitor, metrics | Done (52aa6e1414; HostCopies.mmproj serve/host_copies.py:596-597, per-copy session folders serve/host_copies.py:122, pinned by serve/test_host_copies.py and serve/test_ik2_pictures.py; Monitor/metrics via the shared HostCopies path). The "say which" clause now in the report - F1 fixed |
| 2 - translation: --tp 2 + 2n cards becomes n copies; the two old configs keep working | Done (cfdd761d9d; serve/families/ik2.py:216-221 - even n>=4 becomes copies, odd refused by name, the three old shapes pinned by serve/test_ik2_host.py) |
| 3 - setup on 4+ 16 GB cards: pairs from topology never a card's name; config saguaro-inkling-2-mini-ud-q4_k_xl.json; model name Inkling-2-Mini-UD-Q4_K_XL; host is the engine; build carries SAGUARO_HOST_IK2 (HOST_PAIRED); HOST_DEFAULT for one card / one pair stays | Done (5fbf34eac1; saguaro.py:17220 ik2_copies_pairs, 17423 write_config_ik2_copies, 17467 set_up_ik2_copies; saguaro.py:3400 HOST_PAIRED; wiring pre-existing: CMakeLists.txt:158-170, :2391, :4059-4064; pinned by tools/test_setup_ik2.py's copies tests) |
| 4a - FP8 K/V on the pair + the largest context the plan can really back; "say what is known of its quality against f16"; KL check owed on the card | Done (5fbf34eac1; families/ik2.py:357-395 pair_fits/pair_context - 131072 with 2 chats on a 16 GB pair, matching the card's load and the 4.00 GiB refusal; the say-what-is-known now in the report - F2 fixed; the KL card check is the manager's and is card-test item 10) |
| 4b - 1M window: Ken's 12-30 evening note, "only a short design here" (inkling-pair-window-145) | Done (7ca533fdfa; docs/design/INKLING-PAIR-WINDOW-145.md - file, functions, tests, F3 fixed) |
| 4c - speed deep in a context, from the old figures, in the report | Not in this job's scope: Ken's 12-30 evening note assigns "steps 1-3 and 4a first and report" plus the 4b short design, and names no job for 4c - flagged to the manager below (O5), not counted against the coder |
| Tests - fake devices/engines for 1-4; the setup's config golden files; whole serve tests that touch copies; CUDA build of saguaro-model with -DSAGUARO_HOST_IK2=ON | Done - 11 modules green re-run here one at a time (below); golden files and fake-device tests in tools/test_setup_ik2.py, serve/test_ik2_host.py, serve/test_host_copies.py, serve/test_ik2_pictures.py. The CUDA build is not triggered: the diff changes no CUDA file (only targets the change touches would build, and the change touches none); the -DSAGUARO_HOST_IK2=ON wiring is verified statically (CMakeLists.txt:158-170 sets it ON for every non-Apple build, :2391 the ik2 engine library, :4059-4064 saguaro-model links it) |
| Report + "the exact card test (below) with commands" | Done (REPORT-inkling-copies-145.md:18-35 - ten items with commands, F4 fixed) |
| Ken 12-30 evening - one server, one config, one model name, "copies" exactly as Glimmer's, never two models/servers | Done (5fbf34eac1; one config from write_config_ik2_copies, one HostCopies engine, model name Inkling-2-Mini-UD-Q4_K_XL pinned by tools/test_setup_ik2.py) |
| 18:55 - check whether the plan counts f16 or every row's full context; fix the plan; setup default = the largest context that fits | Done in substance: the booking question is answered (the engine counts every row's whole-context K/V - planner.hpp, models/ik2/ik2_spec.hpp:433; families/ik2.py:357-395 book rows x whole-context FP8 K/V and the default is 131072, matching the card's load). The PLAN file's own ~260-380K estimate text is unchanged - the plan file is harness-managed; the correction lives in the report (REPORT:5) and code |
| 18:55 - a config without vision_exe but with mmproj must say so before the load | Done (847ea957ab; tools/config_values.py:202, 215-219, fired before the load via serve/admin.py; pinned by tools/test_setup_ik2.py's test_pictures_without_their_reader_are_said and serve/test_ik2_pictures.py) |

Rules checked: none touched - plans/arch-next/SPEC-saguaro.md is absent (verified); ref/RULES.md and the brief's
D-069 checked instead: pairing and the copies pick read the card's vram_gb class (families/ik2.py:465-478
_t4_sized, copies_cards) and the NUMA topology (saguaro.py:17220-17236, pinned against a faked pci_numa), never a
card's name - the T4 mentions in code and docs are measurement provenance, not inputs. D-069 clean.

## Correctness checks (no findings)

- **pair_fits / pair_context** (families/ik2.py:364-395): need = dense whole + experts/2 + rows x ctx x
  KV_BYTES[fp8]/2 per card; a 16 GB-class pair fits 131072 with 2 chats and not 262144 - matching the 12-30 18:55
  card run (the config that loads: max_context 131072) and the 4.00 GiB refusal at 262144 (2 rows x 262144 cells x
  8 KiB). Pinned by tools/test_setup_ik2.py's test_copies_context.
- **Translation** (serve/families/ik2.py:213-239): tp==2 with an even n>=4 becomes copies [[2k, 2k+1]]; an odd
  count, --kv-streaming on and the three old shapes are refused/pinned (serve/test_ik2_host.py, 15 OK); the two
  old configs convert byte-identically (no --tp, so neither takes the new branch).
- **host_missing** (tools/config_values.py:215-219): a glimmer/ik2 config with mmproj but no vision_exe is said
  before the load; healthy setup-written configs (mmproj and vision_exe go in together) are unaffected.
- **Feature OFF unchanged**: the new branches fire only on cuda + >2 16 GB-class cards (saguaro.py:2104, 17524),
  an even n>=4 copies conversion (serve/families/ik2.py:216) or a glimmer/ik2 config with mmproj but no vision_exe
  (tools/config_values.py:215). One card, one pair, hip/metal/intel and the old configs take the same paths as at
  the base. The fix pass touched only message text/order (saguaro.py:2104-2109, 2386-2392) and a test comment
  (tools/test_setup_all_gpus.py:76-77) - same outcomes.
- **No new locks, threads or stdout sites**; HostCopies.mmproj is a pure read; serve/qfn_engine.py (generated) is
  untouched by the whole diff; no new SAGUARO_* env reads (SAGUARO_IK2_KV is pre-existing).
- **Tests**: the only changed assertions are the two legitimate pins of the new copies pick
  (tools/test_setup_ik2.py's test_gpus - 4 T4s now take all four cards as copies, 3 cards still take a pair - and
  tools/test_setup_all_gpus.py's YES_PICK, the 2x P40 column unchanged); every other test change is a pure
  addition. No "answered" -> "refused" flip, no weakened assertion.

## Gates run (CPU only, no GPU, this review)

- Test modules, one at a time, all rc 0 (logs in scratch/rv2/): tools.test_setup_ik2 (92 OK),
  tools.test_setup_all_gpus (4 OK), tools.test_setup_menus (22 OK), tools.test_setup_glimmer (50 OK),
  tools.test_setup_plan (62 OK), tools.test_setup_dash (45 OK), tools.test_setup_matrix144 (22 OK),
  serve.test_host_copies (62 OK, 13 skipped - the toy-host build), serve.test_ik2_host (15 OK),
  serve.test_ik2_pictures (17 OK), serve.test_two_chats_default (7 OK).
- tools/check_env_ban.py: rc 0 (3164 reads, all in the allowlist).
- CUDA build: not triggered - the diff (all 11 commits) changes no CUDA file; only targets the change touches
  would build. The -DSAGUARO_HOST_IK2=ON wiring is pre-existing and verified statically (CMakeLists.txt:158-170,
  :2391, :4059-4064; saguaro.py:3400). The full build belongs to integration.
- HIP check: no file in the branch has a HIP part - no HIP check needed (stated, per instruction).

## GPU tests owed to the manager (never run here - no GPU of any kind touched)

The plan's card test on mangonel, all four cards as two separate pairs, never one layer over four - the exact
commands are in REPORT-inkling-copies-145.md:18-35:
1. load - the setup's own config's first card run (it has not run on cards yet);
2. 1, 2, 4 chats;
3. the old engine beside it for the same prompts;
4. a 30K read;
5. a picture in each copy;
6. restart with chats restored - needs a "session_dir" in the config (O1 below; the setup's copies config writes none);
7. a 256K chat with a second one coming in, the early fact recalled;
8. 1M once inkling-pair-window-145 is in;
9. the owed KL of FP8 against f16 (O3 below - not in the plan's card-test list).

## Observations (for the manager, not the coder)

- **O1.** The setup's copies config writes no "session_dir" (write_config_ik2_copies, saguaro.py:17423), so
  HostCopies prints "chats are not saved" and a restart loses chats. That is faithful to Glimmer ("like Glimmer",
  PLAN line 12) but differs from the one-card / one-pair ik2 setup, which writes SAGUARO_IK2_SLOT_DIR via
  kept_conversations. The per-copy session-folder mechanism itself is delivered and tested
  (serve/host_copies.py:122 -> copy-0/copy-1). The card test's restart item needs a "session_dir" in the config -
  the report says so (REPORT:29-30, item 7).
- **O2.** The plan (line 4) references two drafts beside the plan file (Inkling-2-Mini-UD-Q4_K_XL.DRAFT.json,
  llama-swap.DRAFT.yaml); neither is in the worktree. Harness-side - no numbered item requires them and the config
  shape is pinned by the tests.
- **O3.** The owed FP8-vs-f16 KL check is not in the plan's card-test list; the report adds it as card-test item
  10 (REPORT:34-35). The manager should run it.
- **O4.** The report's open item "the engine books every chat's full context although K/V grows as used" is
  confirmed engine behaviour (the core books rows x whole-context K/V at load; per-token K/V halves across the
  pair). Dynamic booking would be engine work, not this branch's.
- **O5.** Plan item 4c (speed deep in a context, from the old figures, in the report) is not in Ken's 12-30
  evening scope ("Finish steps 1-3 and 4a first and report") and no job is named for it; the previous review ruled
  the same. Flagged here so the manager can assign it (the old figures are in docs/INKLING2.md) or drop it.