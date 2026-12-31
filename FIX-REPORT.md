# inkling-copies-145 - fix report (REVIEW-RESULT.md, FIX-FIRST)

Every FIX-FIRST finding (F1-F4) and every nit (N1-N4) is fixed; nothing deferred. Observations O1-O4 are the
manager's (the review says so) - not touched, except that O1's session_dir need is said in the report's card-test
item 7. No BLOCKED.md: nothing here needed a missing tool, file, access or a manager decision.

## Findings -> what changed

- **F1 (step 1's "say which" on a chat moving between copies).** REPORT-inkling-copies-145.md now says it: the chat
  stays on its copy and is read again - `copies_move` is OFF by default and not to be turned on before two faults
  are fixed (a busy copy's slow write-out loses MOVE_WAIT_S every turn; the learned disk speed is wrong in both
  directions; no gain on 4 T4s, 12-25), per serve/host_copies.py:19-23. Commit e088b8aa83.
- **F2 (4a's "say what is known" of FP8 against f16).** The report now carries what the repo knows: with
  `SAGUARO_IK2_KV=fp8`, 5 of 48 top-1 tokens differ from float64 and the KL mean is 8.3e-3 (vs 8.5e-4 at f16) -
  docs/INKLING2.md:217-220 - and states the trade: FP16 is the engine's default, the copies' config overrides to
  FP8 for memory (half the K/V bytes is what makes 131072 with 2 chats fit a 16 GB pair), the card KL owed. Commit
  e088b8aa83.
- **F3 (the short 4b design, inkling-pair-window-145).** Written: docs/design/INKLING-PAIR-WINDOW-145.md - what is
  refused today and why, how QFN's Store window (kv_host_growth's start + doubling, the [need - window/2, need)
  slide) and Glimmer's pair (every member part its own dev and window) do it, the files and functions (ik2_spec.hpp's
  window_cells / per-member Tier::both placement / per-member staging pair booking, ik2_host.hpp's Config::kv_window
  and VisitState under tp2, the engine's per-member stage_visit, to_host's translation, pair_context's 1M), and the
  tests (serve/test_ik2_host.py, tests/ik2_plan_test.cpp + mem_planner_test.cpp, tools/test_setup_ik2.py). Commit
  7ca533fdfa.
- **F4 (the exact card test with commands).** The report now carries the plan's card test as ten numbered items with
  commands: production off (docs/RELEASE-CHECKS.md's mangonel steps), the build (`cmake --build build --target
  saguaro-model`, the SAGUARO_HOST_IK2 wiring pre-existing), the server (`python -m serve.server --config
  saguaro-inkling-2-mini-ud-q4_k_xl.json --port 8080` - which doubles as the setup's own config's first card run),
  1/2/4 chats (`python chat.py --port 8080`), the old engine beside it on another port, the 30K read, the picture in
  each copy, the restart (with O1's session_dir note), the 256K chat with a second coming in, 1M once the window is
  in, and the owed FP8-vs-f16 KL (O3). Commit e088b8aa83.
- **N1 (odd-count summary line).** saguaro.py's copies summary now names a leftover card ("; the last card has no
  partner and is not used" on an odd count), as set_up_ik2's line does. Commit 1abe8eaee2.
- **N2 (refusal-message order).** The ik2 >2-card refusal moved after the "GPU i cannot be used (not found)" loop in
  choose_gpus, so `--gpus 0,1,9` on a 2-card box names the missing card instead of the copies suggestion (outcome
  unchanged: refusal either way). Commit 64bef09c46.
- **N3 (stale YES_PICK comment).** tools/test_setup_all_gpus.py's ik2 comment now says what the 4x T4 box picks (all
  four as copies, two pairs) and keeps the 2x P40 note; alignment fixed. Commit 2260974467.
- **N4 (the report's Tests list).** Now names every module run: serve.test_ik2_pictures and serve.test_two_chats_default
  added. Commit e088b8aa83.

## Tests run here (CPU only, one at a time, all rc 0)

The diff of the fixes is saguaro.py, tools/test_setup_all_gpus.py and two Markdown files - the setup modules that
walk choose_gpus / check_pc / the ik2 setup, re-run after N1+N2+N3 (logs in scratch/fix/):

- tools.test_setup_all_gpus (4 OK), tools.test_setup_ik2, tools.test_setup_menus, tools.test_setup_glimmer,
  tools.test_setup_plan, tools.test_setup_dash, tools.test_setup_matrix144 - all OK.
- tools/check_env_ban.py: rc 0 (3164 reads, all in the allowlist).

The serve modules (test_host_copies, test_ik2_host, test_ik2_pictures, test_two_chats_default) were not re-run: no
serve/ file changed in the fixes (the review's 11-module run stands for them).

## HIP / CUDA

- HIP: no file the fixes changed has a HIP part (Python and Markdown only) - no HIP check needed (stated, per
  instruction). The branch as a whole also has no HIP part (the review's diff is ten Python files).
- CUDA: no CUDA file changed - no build triggered. The -DSAGUARO_HOST_IK2=ON wiring is pre-existing and verified
  statically by the review (CMakeLists.txt:158-169, :2391, :4059-4063); the full build belongs to integration.

## GPU tests owed to the manager (never run here - no GPU of any kind touched)

The plan's card test on mangonel, all four cards as two separate pairs, never one layer over four, with the commands
now in the report (REPORT-inkling-copies-145.md, "The exact card test"):

1. load - the setup's own config's first card run (its config has not run on cards yet);
2. 1, 2, 4 chats;
3. the old engine beside it for the same prompts;
4. a 30K read;
5. a picture in each copy;
6. restart with chats restored - needs a "session_dir" in the config (O1; the setup's copies config writes none);
7. a 256K chat with a second one coming in, the early fact recalled;
8. 1M once inkling-pair-window-145 is in;
9. the owed KL of FP8 against f16 (O3 - not in the plan's card-test list).

## Commits (this pass)

- 64bef09c46 - N2 (refusal order)
- 1abe8eaee2 - N1 (odd-count summary line)
- 2260974467 - N3 (YES_PICK comment)
- 7ca533fdfa - F3 (the short 4b design)
- e088b8aa83 - F1 + F2 + F4 + N4 (the report; named-path -f past the git-dir exclude, the standing pattern)
- (this file) - the fix report