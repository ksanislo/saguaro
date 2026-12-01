# REPORT-r2-release-notes-125

## What changed
One new file: `docs/release-notes-1.2.5.md` (80 lines) - the GitHub release-notes draft for Saguaro 1.2.5, modelled
on `ref/release-notes-1.2.4.md` (its length, order and voice: bold user-facing leads, measured numbers only, no
internal task names, no "experimental" labels). Structure: a 3-line summary (181K-conversation fault fixed, DeepSeek
+ MiniMax on AMD, Hy4 on AMD, MiniMax background parks, terminal Monitor, per-key priority, upstream v1.1.85 -
v1.1.88), then Reliability / Request priority / Models (elastic by default) / AMD / macOS / Web page and Monitor /
Setup and upgrade notes / Known issues. docs/SPEEDS.md is linked for figures instead of repeating tables;
docs/MONITOR.md is linked for the terminal Monitor. No code touched; nothing else in the worktree changed.

The 1.2.4 -> 1.2.5 upgrade path came from CHANGELOG.md:4 (page Settings > About and updates, or `git pull` then
`./setup.sh`; only what changed recompiles, the model not downloaded again) plus `saguaro.py:2392-2402`
(`fresh_qfn_build`: engines/qfn's CMake cache holding old `STRATA_*` names cannot re-configure, so the setup drops
it and configures from scratch once) and the CHANGELOG's own upgrade lines (memlock raise 92-96, GLM slot folder
53-54).

## Number / claim check (every figure vs its source line)
- lead "Based on Project Maya v1.1.87" - CHANGELOG.md:24
- "181K-token conversation" (host K/V race) - CHANGELOG.md:41-47 (181K at :44)
- paused prompt read keeps what it read; "(Answers change where the bug hit.)" - CHANGELOG.md:28-36 (marker :35-36)
- refused prompt read keeps its file, answers from the plain prompt - CHANGELOG.md:37-38
- expert RAM tier gives way before a conversation is dropped - CHANGELOG.md:85-91
- stack print on every engine, "(Linux)" - CHANGELOG.md:50-52 and :355-356
- GLM cancelled-prompt restore fix + slot-folder advice - CHANGELOG.md:53-54
- gcc-13 load crash fix - CHANGELOG.md:301 (#1416)
- `layer_pause=1` step-aside at the layer; batch reads keep - CHANGELOG.md:60-64 and :70-73
- `keepread` word; Hy4 step aside mid-answer - CHANGELOG.md:65-69, :74-76
- GLM 1M elastic by default, 20K read at 1M "ran at the 32K time", "0 MiB pinned at the load", menu reaches 1M -
  CHANGELOG.md:134-138 (0.99x / 0 MiB at :136-137, 1048576 at :138)
- Hy4 CUDA elastic K/V; 1M offered; "131K and 1M need the same bytes at the load"; "not tested yet" -
  CHANGELOG.md:141-148 (same-bytes and not-tested at :147)
- DeepSeek caches grow, load no longer depends on `--max-context`; displaced conversation kept by default -
  CHANGELOG.md:166-173
- MiniMax elastic; "14.5 s -> 7.5 s" park figure - CHANGELOG.md:180-190 (:188-189)
- Inkling 2 Mini 32K cache start step / grows toward the ceiling - CHANGELOG.md:196-205; `minimal` = 0.1,
  changes answers - CHANGELOG.md:208-211
- AMD DeepSeek "160 / 619 / 1097 tok/s at 2K / 8K / 32K ... 14-31 tok/s", `--ssd-cache auto` - CHANGELOG.md:174-177
- AMD MiniMax "69 / 118 ... 5.5" - CHANGELOG.md:191-194
- Hy4 offered on AMD, "17.3 tok/s writing, 445 reading" (RX 9070 XT, Maya-S IQ2_S), "a choice, not the
  recommendation" - CHANGELOG.md:153-159; also docs/SPEEDS.md:11
- GLM latent cache empty at load on AMD, "2.8 GB at 262K" was pinned - CHANGELOG.md:340-341
- ROCm device allowlist doc - CHANGELOG.md:309, 487; docs/ROCM-DEVICE-ALLOWLIST.md exists
- macOS: sessions keep on Metal ("a crash after every reply" was 1.2.4's), memory read for real, K/V grows,
  `--batch` / `--parallel` one warning not crash loop - CHANGELOG.md:100-117
- `allow` setting / `--allow` / `SAGUARO_ALLOW`, loopback always let in, Settings > Network live -
  CHANGELOG.md:214-219
- per-key `priority` / `max_priority` / name - CHANGELOG.md:220-225
- `./saguaro.sh monitor` (alias `stats`), one-second /health+/metrics poll, `--once` / `--plain`, docs/MONITOR.md -
  CHANGELOG.md:236-241, 250
- web Monitor rebuilt, per-chat priority control - CHANGELOG.md:232-235
- dashboard stopped offering an installed update - CHANGELOG.md:285-287 (#1411)
- open page no longer wakes an unloaded model behind llama-swap - CHANGELOG.md:262-265
- STRATA_* -> SAGUARO_* rename, cache re-configured from scratch, sm_60/61/70 without a flag -
  CHANGELOG.md:125-131 + saguaro.py:2392-2402
- memlock soft-to-hard at start - CHANGELOG.md:92-96
- Known issues: carried from 1.2.4 - CHANGELOG.md:343-348; open in the draft (re-registration after a deep trim,
  wrong pooled indexer rows, GLM elastic CUDA-only carve) - CHANGELOG.md:351-352, 353-354, 137-138
- upstream intake sections for v1.1.85 - v1.1.86 and v1.1.87 - CHANGELOG.md:313-319, 284-311

## Tests run and results
The plan names no test modules (docs-only, "No code"), so none were run and nothing was built; no GPU was touched
(no CUDA/HIP binaries, no engine, no nvidia-smi). CPU-only checks on the draft:
- `wc -l` -> 80 lines (plan: "under ~80 lines") - pass
- `awk 'length>117'` wrap check -> 0 lines over 117 chars (ref/release-notes-1.2.4.md wraps at ~116) - pass
- `grep` for forbidden voice items ("experimental", U-numbers, PR numbers, "dev", "maya-metal") -> no matches - pass
- every claim re-read against the CHANGELOG lines cited above - pass

GPU tests for the manager: none owed by this change (no code, no build files touched).

## Commits
- b0c8e6d7c "R2 step 1: docs/release-notes-1.2.5.md - the 1.2.5 GitHub release-notes draft (80 lines) ..."
- (this report, force-added past the shared REPORT-*.md exclude, the house way)

## Open questions
1. The lead says "upstream v1.1.85 - v1.1.88 taken in" (the plan's headline), but the 1.2.5 CHANGELOG section at
   HEAD says "Based on Project Maya v1.1.87" and has no v1.1.88 intake: the u88 merge (efa119f1b "Merge u88:
   upstream Project Maya v1.1.88" + rename gate 223af311d) sits on branch saguaro/q1-u88-merge, not merged into dev.
   If u88 lands before release, change "Based on Project Maya v1.1.87" -> v1.1.88 and re-check; also note the
   CHANGELOG's 1.2.5 section additionally records v1.1.79 - v1.1.84 intake (CHANGELOG.md:321-325) - the draft keeps
   the plan's v1.1.85 - v1.1.88 range and stays silent on the earlier intake.
2. "Update recommended:" in the lead follows the 1.2.4 model's voice; the CHANGELOG's 1.2.5 draft does not itself
   say update is recommended - keep or drop at the manager's call.
3. Dropped for length (all supported by the CHANGELOG, add back if wanted): parked-conversation keeps its RAM while
   its session file is written (:39-40); Hy4 conversations show their cache size (:149-152); the hy4 `--tp` hang and
   peer-access link-path fixes (:55-57); GLM `</think>`-quote fix (:303-304); Inkling tool-result-under-name
   (:305-308); the terminal Monitor's fixed-width columns / desert colours / High-Normal-Low priority column
   (:242, 257-261, 270-282); Inkling offload start preloads its VRAM tier (:206-207).
4. The AMD prompt-length figures (160 / 619 / 1097 at 2K / 8K / 32K etc.) are kept inline from CHANGELOG:174-177,
   191-194 (SPEEDS.md has no such rows); the plan said link SPEEDS.md "rather than repeating tables" - inline
   measured numbers were judged in-voice (1.2.4's notes use them too).
5. Hy4 picks past 131072 marked "not tested yet" is stated in the Models section; if the manager wants it in Known
   issues instead, one word moves it.
6. The section is still headed "Saguaro 1.2.5 (unreleased - draft)" in the CHANGELOG; the notes draft assumes the
   1.2.4 habit of two-day machine testing at release - its "Tested in real use..." sentence was deliberately NOT
   copied, since the 1.2.5 draft makes no such claim yet.
