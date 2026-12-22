# REPORT-rel140-release-notes.md - the 1.4.0 release text + the upgrade notes' saves/rollback consistency

Docs-only run, CPU only, on `saguaro/q1-rel140-release-notes` (worktree base add599b89 - see open question 6).
The plan (PLAN-rel140-release-notes.md) carried step by step; nothing deferred, no BLOCKED.md.

## What changed

1. **docs/RELEASE-1.4.0.md (new, 100 lines)** - the text the manager pastes into the GitHub release (the manager
   publishes, not this run):
   - **The five lines** (section 1), from the CHANGELOG's 1.4.0 section only, no new claims, numbers only as the
     CHANGELOG states them: the memory runtime (planner reports need against have, one ledger, one
     admission-and-give-way path, refusal as the last resort, over-allocation reported with the numbers and the load
     goes on, `force_config` gone), settings.toml (the typed schema, the old forms keep working with one line naming
     the key, no setting from the environment), NemoChonk Nano on the new model host (the CHANGELOG's figures: 95B-A7B
     MXFP4, 4 x T4 layout, up to 1M context, 19.9 tokens/s decode, 143 tokens/s a 512-token prompt read, KL 0.0037,
     top-1 97.9 % over 2K positions, "decode speed is still being worked on"), the card hold (exit 75, own file per
     hold, 24 h ceiling, `card_hold.py guard`), and the Mac (drafting off until verified, `--drafting on`; the Metal
     position fix, wrong since 1.3.4).
   - **"Before you update"**, in the plan's order: (1) back up the session folder (`var/models/<model>/sessions`,
     `--session-dir`); (2) a config identity change - dropping `--mtp`, a model/config change - or a rollback to
     1.3.x deletes the saved conversations that no longer match (the log's words: "removed a file saved by another
     model or other settings"), and the keep-foreign-saves change **has not landed in this release** (verified, open
     question 4); (3) the Mac's older-build saves are not continued (the Metal position fix; left on disk, not
     counted toward the cap, folder safe to clear by hand); (4) the Mac drafting default (off) and how to turn it on
     (`--drafting on`; `--drafting measure` says it stays off; an earlier setup's config keeps its `--mtp` until the
     setup runs again); (5) the card hold's root step for `/run/saguaro` on Linux, quoted from docs/USING.md (the
     `d /run/saguaro 1777 root root -` line in `/etc/tmpfiles.d/saguaro.conf` + `sudo systemd-tmpfiles --create`);
     (6) the llama-swap guard line, quoted from docs/USING.md (the `card_hold.py guard --cards 3 -- env
     CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 llama-server ...` profile command).
   - **Rolling back**: `./saguaro.sh --update --ref v1.3.13` + restart (the update "never start[s] a server (the
     supervisor restarts it)", saguaro.py:4939/:5225), the migrated configs stay with their `.bak` copies, and what
     it costs: the saved conversations that do not match 1.3.x's identity - on the Mac every save 1.4.0 wrote.
   - **Known differences** (the CHANGELOG's list, short): the greedy byte-identity item per architecture (P40's
     grouped-expert summation order + the memory runtime's give-back pacing + the dead env names resolving to the
     store default; the Mac's drafting default + the NextN race + the pending A/B; T4/RX 9070 XT unexplained, owed
     the card checks) and Turbo as the one lossy mode with declared options.
2. **docs/UPGRADING-1.4.md (+22/-2)** - it now says the same about saves and rollback as the release notes: the
   rollback block gains the restart (the update never starts a server) and a pointer to a new **"Saved conversations"
   section** (back up the session folder; the identity-change deletion + "has not landed in this release"; the Metal
   position fix retiring the Mac's older saves; the rollback's cost to the saves - on the Mac every save 1.4.0
   wrote). The rest of the page (the update's four migrations, the planner check, the four old->new tables, the env
   ban, the build folders) is untouched.

## Verification - every statement against the tree

- The deletion of mismatched saves: `engines/qfn/src/core/session_dir.cpp:254-261` (open() removes a file that
  matches neither identity, reason "foreign"), the log line `serve/qfn_engine.py:895` ("removed a file saved by
  another model or other settings"); the model host's same rule: `runtime/conv/src/store.cpp:822-827` ("dropped
  (D-013)"). v1.3.13's `session_dir.cpp` carries the identical removal (verified with `git show v1.3.13`).
- The identity inputs: `engines/qfn/src/conv/session_identity.cpp:50-65` (the `--mtp` file is part of the model
  fingerprint - dropping it changes the identity), `:73-111` (the config fingerprint: engine_version, backend, kv,
  max_context, kv_resident, mtp_window, kv_rot, rope, cvec, the 23 arithmetic switches), `:112-118` (Metal adds
  `metal_rope_epoch` - 1.4.0's Mac identity differs from 1.3.x's, so a Mac rollback removes 1.4.0's saves at the
  first 1.3.x start, which has no retired-file logic).
- The Mac retired saves: `session_dir.cpp:244-249,277-281` ("left alone: ... not continued, not deleted, not counted
  toward the cap; the folder is safe to clear by hand"), CHANGELOG.md:104-111, commits d623ff5be / f25e7e913.
- The Mac drafting default: CHANGELOG.md:96-103; saguaro.py:13674-13681 (D-056: "`--drafting on` is the explicit
  ask that turns it back on"; `--drafting measure` warns it stays off).
- The card hold: CHANGELOG.md:112-123; docs/USING.md:57-111 (the root step at :100-104, the guard line at :83-95);
  `tools/card_hold.py:695-725` (the `guard`/`check` subcommands); saguaro.py:7848 (`--hold-cards`).
- The rollback command and the restart: CHANGELOG.md:159, docs/UPGRADING-1.4.md:9-16 (the v1.3.13 tag exists);
  saguaro.py:4935-4950 (do_update: "never starting a server (the supervisor restarts it)"), :5225 ("the server is
  not started - restart it in the supervisor").
- The session folder path: docs/USING.md:377 (`var/models/<model>/sessions`, `--session-dir`).
- The Known differences: CHANGELOG.md:161-193 (the greedy item per arch, the dead env names at :173-176, Turbo at
  :187-193). The dead env names spot-checked read-free in this tree: `SAGUARO_SPEC_PIPE` survives only in comments
  (verify.hpp:281, kernel_settings.hpp:26, mtp.hpp:130, generate.cpp:6679 - the value rides the settings store);
  `RAM_PRESSURE`/`VRAM_GIVEWAY` have no hits in generate.cpp.
- The five lines' every figure: CHANGELOG.md:14-139 (the NemoChonk bullet at :64-70 digit for digit).

## Tests run and their results

- The plan names no test modules (docs-only) - none run, per the run rules.
- The standing HIP syntax check, run as the brief names it (compile-only, no GPU):
  `python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax --ggml
  /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16` - **rc 0, everything clean for gfx1201: app 2 of 2,
  engines/qfn 264 of 264, ggml 56 of 56, models/ 35 of 35, runtime/ 14 of 14, scratch 6 of 6 (the tool's own
  synthesized stand-ins under its build dir), src/ 192 of 192, tests/ 75 of 75, tools/ 2 of 2** (646 files; the log
  scratch/hip-check.log, gitignored). The counts differ from the older reports' "src 101 + engines/qfn 82" because
  the tree grew (the model host, the two families, the runtime units, the P4 split) - the tool's own tally.
- No CUDA build: the plan names none and the diff carries no CUDA source (docs only). The brief's
  `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc` note therefore has nothing to configure.

## GPU tests left to the manager

None owed by this run - the diff is docs only and the HIP check is compile-only. The CHANGELOG's own card-check
items stand as they were and are not this run's to close: the T4/RX 9070 XT greedy-cause investigation
(REPORT-rel140-greedy-cause.md, named in CHANGELOG.md:186) and the pending Mac A/B (CHANGELOG.md:181-182).

## Open questions / could not verify

1. **The plan's five-line sketch carries three items the CHANGELOG's 1.4.0 section does not** - "Model interface",
   "Glimmer" and "one shared decode step". The plan binds section 1 to the CHANGELOG ("no new claims"), so they are
   left out of the release text. Glimmer: docs/models/glimmer.md:5 ("It arrives in its own 1.4.x release; until it
   ships, Saguaro does not offer it") and README.md:21 ("On the way in a 1.4.x release") - the model host and both
   families ARE merged in the tree (CMakeLists.txt:3467-3468: `saguaro-model` links `nemochonk_model` and
   `glimmer_model`), but the CHANGELOG's 1.4.0 section carries only NemoChonk Nano. The manager decides at the cut
   whether Glimmer (or the architecture wording) belongs in the release text; if it should, the CHANGELOG section
   needs the bullet first (the release text follows the CHANGELOG).
2. **NemoChonk's offer status is contradictory inside the tree.** CHANGELOG.md:64-70 (commit bb2abb60e, 12-21) says
   1.4.0's setup offers NemoChonk Nano and carries its 4 x T4 measurements; docs/models/nemochonk.md:13-14 and
   README.md:21 (12-20) say both sizes "land together in their own 1.4.x release ... until it ships, Saguaro does
   not offer them". The setup side exists in the tree (tools/nemochonk/setup.py + the pinned models.json catalog +
   tools/test_setup_nemochonk.py) but families/ carries no nemochonk entry and docs/SETUP.md / docs/MODELS.md do
   not mention the family. The release text follows the CHANGELOG (the plan's binding source); the manager should
   reconcile the model page and the README at the cut.
3. **The rollback-deletes-saves claim - the CUDA/HIP half is not verifiable from the code.** The deletion mechanism
   and the identity-change triggers are verified (above), and the Mac rollback is verified end to end
   (`metal_rope_epoch`, session_identity.cpp:112-118; v1.3.13 has no retired-file logic and removes what it cannot
   match). But for a pure CUDA/HIP version rollback with unchanged model and config, the code shows the SAME
   identity inputs on both sides: STRATA_VERSION 0.1.49.2 in v1.3.13 and in this tree (engines/qfn/CMakeLists.txt
   :15 / :18, `project(strata VERSION 0.1.49.2)`), the same SessionConfig fields, the same 23-switch list, the same
   file format (kVersion=1 / kVersionSplit=2) and the same model-fingerprint input set - so no version-driven
   identity change exists there in the code, and a pure rollback should leave the saves readable. The docs carry the
   plan's warning as written (conservative: back up first); if production CUDA/HIP rollbacks also lose saves, the
   mechanism is outside what this worktree shows (the update's config migration in production, or an engine version
   bump at the actual cut - the version line has not moved since the engine entered the tree). The manager should
   confirm or soften.
4. **foreign-saves-keep is NOT merged in this tree** - the answer the plan asked for ("say which"). The branch
   `saguaro/q1-foreign-saves-keep` exists but carries no work: its reflog's only entry is "Created from
   saguaro/q1-int-14s", its tip (1929e4d48) is an ancestor of HEAD, and `git log HEAD..saguaro/q1-foreign-saves-keep`
   is empty. The code still removes the mismatched saves (session_dir.cpp:254-261; store.cpp:822-827). Both docs say
   "a change that keeps them instead has not landed in this release".
5. **The 13 deleted `SAGUARO_*` names (the p6-delete-names branch)** remain the prior review's open item M1
   (REVIEW-RESULT 94dfc603e): the branch is not merged into this base, so the CHANGELOG/UPGRADING "Deleted" section
   rides an unmerged branch. This run did not touch that section and its Known-differences addition cites only the
   1.3.11 eighteen + the memory-runtime names (verified read-free above), not the thirteen. Unchanged by this run;
   the manager's merge-or-strike call stands.
6. **The worktree base is q1-int-14u minus two commits.** The plan names `saguaro/q1-int-14u` (23a77845b) as the
   base; this worktree sits at add599b89, its parent chain - q1-int-14u is exactly two rc-owed-small review nits
   ahead (1274ee549: trailing newlines in tools/check_bash32.py + its test; 23a77845b: the test_starting-style notes
   isolation in serve/test_load_crash.py + serve/test_switch.py). Neither touches docs, the CHANGELOG or any
   behaviour the notes cite, so every claim here holds on both trees. They were not merged in (the manager's
   integration call; the docs commits sit cleanly on either side).
7. **The release date.** CHANGELOG.md:15 carries the rc-cut TODO for the heading's date; the release text carries no
   date (the manager adds it when the release is cut/published, as with the prior notes).
8. The pending Mac A/B (whether 1.4.0's undrafted answer equals 1.3.x's drafted one) is stated in the Known
   differences exactly as the CHANGELOG states it - it is the manager's card work, not this run's.

## Files and commits

- docs/RELEASE-1.4.0.md - new, commit c53faa2cd.
- docs/UPGRADING-1.4.md - commit eafccff50.
- REPORT-rel140-release-notes.md - this file (committed with `git add -f` past the shared exclude, the house pattern
  for the reports).

## Run rules

No GPU, no engine, no nvidia-smi, no CUDA/HIP test binary - the HIP syntax check is compile-only
(`-fsyntax-only`). Relative paths for every shell command; the two `/data/llm/toolchains` paths appear only as the
brief's HIP-check command's tool arguments. No path outside the worktree read, listed or written (the Write tool's
absolute-path parameter, inside the worktree, disclosed per the house pattern). scratch/ for the log (gitignored);
no cd, no cd .., no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked; the plan names no test
modules and none were run; named-path commits, never `git add -A`; no Co-Authored-By / Claude-Session /
Assisted-by lines; nothing pushed (the manager's).