# C1 report - the Saguaro 1.2.5 CHANGELOG section (docs only)

## What changed

- `CHANGELOG.md`: a new section `### Saguaro 1.2.5 (unreleased - draft)` inserted above `### Saguaro 1.2.4`,
  in 1.2.4's style (user-facing, grouped, numbers where the reports measured them, no internal task names).
  Groups: Reliability (Qwen3.8-Flash-Next) / Reliability (every engine) / Request priority / Small machines /
  Apple Silicon / Inkling 2 Mini / Server, Monitor and tools / Docs / Known issues.
- Answer-changing marking: exactly one item carries the marker (the resumed-read fix - before it, a paused
  conversation written to a session file persisted a half-read chunk as complete, so a restored conversation could
  answer from cells whose upper layers were never read). The intro line says nothing else changes answers.
- Known issues split as the plan asked: fixed since 1.2.4 (parked drop before the expert tier gives way - p125y;
  "Apple Silicon not ready" for QFN sessions - the Mac sessions work), still open from 1.2.4 (Pascal stop-chunk vs
  the 15 s grace, AMD GLM latent-cache pin, --batch full re-read of a follow-up, low read finishes its chunk/layer),
  and open in the draft (PCIe prefix never re-registered after a deep give-away - p125y review MEDIUM; the
  intermittent elastic-K/V restore race the conversation_snapshot_test catches; the stack print is Linux-only).
- The "Coming in 1.2.5 (in progress)" note: left out, as the plan said.

## Source

`git log --first-parent v1.2.4..HEAD` (17 commits) on dev; thin merge messages resolved by reading the merged
branches' REPORT/FIX-REPORT (`git show <merge>^2:REPORT-*.md`) and, where none existed, the merge's diff and the
net `git diff v1.2.4..HEAD` (used to confirm what is actually new vs v1.2.4 content - e.g. P124z's read-tick,
P124v2/P124k/P124t2/P125l/P125n candidate merges were already in v1.2.4 and got no entries).

## The merges covered (sha - one line)

- `361368e33` - P125T: the Mac-sessions merge reviewed and fixed (a RAM-refused conversation read now keeps its
  file and answers from the plain prompt instead of deleting it / hanging; the snapshot-save wrapper link fix).
- `35d8bc8ae` - P125Q: memlock - `saguaro.sh` raises the soft limit, the unit doc gets `LimitMEMLOCK=infinity`,
  the lock-failure line names the limit hit and the GiB left pageable.
- `52bfdf3f4` - mac/qfn-sessions 821b603ee: the Metal decode window's K/V grows with the conversation (lazily
  backed; M2 Max: buffers 9.9 -> 6.3 GB, footprint 18 -> 14 GB at a 256K IQ3_S).
- `463c09b26` - P125s: the experts stats line on every solo decode path and true RAM/SSD tier figures (11 GiB RAM
  + rest SSD on the 83.6 GB IQ3_S rig, instead of "no SSD tier").
- `ab28e4d4a` - the v1.2.4-into-dev merge and VERSION 1.2.5-dev: housekeeping, no entry.
- `a065bb515` - serve/allow-networks: the `allow` client-network list (config/`--allow`/`SAGUARO_ALLOW`, SETTINGS
  rows, tests).
- `860782b52` - s-refusal-words: refusal texts pinned to shared constants (byte-identical strings; internal,
  deliberately no changelog entry).
- `9635cbd31` - s-reload-wording: the reload line words the no-exit-code-yet case (a log line; no entry).
- `0d2ab4afd` - s1-settings-network: Settings > Network - the live allow list + the idle grace,
  `/api/network`, the `priority_idle_s` config key.
- `363ffd72d` - g1-fatal-trace-all: the fatal-signal stack print on GLM, DeepSeek, MiniMax, Hy4, Inkling.
- `3774fdfab` - card-test fix (lost_read waits for each request's engine line): test machinery, no entry.
- `bdf1204ed` - p125x-resume-keep: a paused read is never dropped/written while its pause is live and a second
  resume runs the paused chunk from its saved layer with its own ordinals; this merge also carries the
  rc124-cand3 chain that is new vs v1.2.4 - the layer pause (P125j + the P125m batch lane), P125k's narrowed
  park/restore waits, and the Inkling elastic K/V start step + offload-tier preload (P125e) - all given entries.
- `d30060e2b` - p125y-expert-ram-giveback: the expert RAM tier gives way before parks drop, swap judged on
  movement, a parked conversation keeps RAM until its file completes.
- `be7655d70` - g2-keepread-word: MiniMax/Hy4/Inkling announce `keepread` where it stands and the server believes
  the word over its engine-kind guesses.
- `2a887fe2d` - the g2 merge replay had split the ik2 READY format string's `\n` across two lines; repair, no
  entry of its own.
- `3c4ec4697` - d1-readme-cleanup: README 448 -> 242 lines, long sections into docs/BENCHMARKS/USING/
  TROUBLESHOOTING/MODELS, stale AMD_MAYA links fixed.
- `753a47195` - the AMD guide's link text says its current name; folded into the Docs line.

## Files

- `CHANGELOG.md` (modified, +118 lines)
- `REPORT-c1-changelog-125.md` (this file, force-added past the main checkout's `REPORT-*.md` exclude, as the
  sibling reports do)

## Tests run

None: the plan is docs only - no code, builds or servers - and names no test module. The edit touches no links,
no docs tree and no generated file (`serve/qfn_engine.py` untouched, nothing to extract).

## Open questions

1. The base line reads "Based on Project Maya v1.1.78" (no upstream intake in this range); the manager should
   re-check it at release if an intake lands first.
2. The README still calls Mac support "GLM-5.3-Flash only ... not run with the real model by us (we have no
   Mac)" while the QFN-on-Metal work is measured on an M2 Max; whether docs/METAL.md and the README table follow
   this release is a call outside this docs-only plan.
3. Whether the two "Open in this draft" engine items (PCIe re-register, the restore race) stay user-facing
   Known issues at release or get fixed first - both came out of the review rounds, neither is fixed in dev.
4. `2a887fe2d` (the ik2 READY `\n` repair) is covered inside the keepread entry's scope; if the manager wants
   every repair line visible, it needs its own sentence.
