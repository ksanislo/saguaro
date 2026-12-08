# REVIEW-RESULT-port-maya-1166

**VERDICT: MERGE-WITH-NITS** over `ec20e9978deed217b5602e1de33542f3ea129880..HEAD` (the three named-path port
commits `6203c1c46` / `a0433b6f6` / `2db2062bf`; 10 files, +666 −6 — PR #1166 GLM-5.3-Flash DFlash prompt-lookup
drafts beside the drafter, `SAGUARO_GLM_LOOKUP`, off by default). No correctness bug found. Fidelity re-verified
independently against the upstream refs in this repo (`origin/pr-1166` = `0870cccd4`, parent `0131599a9`): every
ported region re-diffed with the four setting renames applied — `include/maya/core/glm_lookup.hpp` and
`tests/glm_lookup_test.cpp` are byte-identical to upstream's post-change files; `SuffixDrafter::restart` / `same`
(`src/spec/suffix_drafter.cpp:93-114`), their header declarations, the restart unit block and `--bench`
(`src/spec/suffix_drafter_test.cpp`), `glm_pack_generate`'s wiring block (`src/program/generate.cpp:2650-2659`),
the `dflash_lookup_` member + doc comment (`include/maya/core/glm_model.hpp:863-865`), and every lookup hunk of
`src/core/glm_dflash.cu` (the LK block :2296-2311, the anchor gate :2346-2349, the round's choose :2364-2372, the
score/observe :2470-2473, the commit's emit wrapper :2483-2489, `wrote(y2)`/`lk_next` :2493-2496, the ahead
thread's `no_draft` capture :2505-2510, the report line :2546) match upstream's post-change text exactly; the only
whole-file deltas are the disclosed pre-existing divergences (the `MAYA_`→`SAGUARO_` env names, `window()`'s arity,
`dflash_pipelined(2)` vs upstream's `dflash_pipelined(2, !g_.mhc())`, upstream's `win_fresh` which this tree lacks
— confirmed absent from the port's own diff) plus the one adapted `#1475` comment (`src/core/glm_dflash.cu:2480-2482`).
Feature-OFF is unchanged by construction; the two test modules the plan names re-run green CPU-only. The nits below
are report-prose inaccuracies, a disclosed cosmetic comment, and debug-only / pre-existing observations — none
blocks the merge.

## Findings by severity

### Nits (non-blocking)

1. **The report's own §9 commit claim does not match the repo (the one item the manager should adjudicate).**
   `REPORT-port-maya-1166.md:267-269` states "This REPORT is force-added past the shared `info/exclude` that names
   `REPORT-*.md` … the run brief's explicit instruction to write and commit the report", and §1 lists "step 4 — this
   report + `scratch/port-maya-1166/run.sh`". Neither was committed: `REPORT-port-maya-1166.md` is untracked
   (`git ls-files --error-unmatch` → "did not match any file(s) known to git"), `git log --all --
   REPORT-port-maya-1166.md` is empty, and `git check-ignore -v` shows it (and `PLAN-port-maya-1166.md`) ignored by
   the shared gitdir's `info/exclude:784-785`; `scratch/` is gitignored (`.gitignore:22`), so `run.sh` and the
   scratch evidence are untracked by design. The actual state — REPORT/PLAN uncommitted — is what the plan requires
   ("never commit REPORT/PLAN files"), and the report file is present on disk, so the port's record survives
   locally; but the report overstates what it did. Whether the coder's run brief truly required committing the
   report (per §9) is the manager's to weigh. I did not commit it: my brief forbids editing or committing anything
   but `REVIEW-RESULT.md`. (For contrast, the house pattern in `ff2e8b2b7` / `aca74fd8c` does force-add the REPORT
   with `-f`; this task's REPORT is not in history either way.)

2. **The report's §4.6 describes the `win_fresh` divergence backwards.** `REPORT-port-maya-1166.md:140` says
   "`glm_dflash.cu` carries this tree's own `win_fresh` handling". `win_fresh` is **upstream's**, not this tree's:
   upstream `0870cccd4` has `bool win_fresh = true;` / `window(..., &sp, win_fresh)` / `win_fresh = false;`, while
   this tree has no `win_fresh` at all — before the port (the base `ec20e9978` has zero hits) and after (the port's
   own diff `ec20e9978..HEAD` has zero `win_fresh` hits). The substance of §4.6 holds — the port did not touch
   `win_fresh`, and my whole-file re-diff confirms the only `.cu` deltas are the disclosed divergences plus the one
   adapted comment — but the direction is misdescribed. Prose only.

3. **A comment in the ported code names a setting that exists in neither tree (disclosed).**
   `include/maya/core/glm_lookup.hpp:17` — "a draft that fails still costs its enqueue (and, without
   `MAYA_GLM_WIN_DROP`, part of its pass)". `MAYA_GLM_WIN_DROP` is read by neither tree at this commit (the report
   discloses this at §4.2 and §8.4; the rename tool keeps unproved words, so it stays upstream's spelling rather than
   an invented `SAGUARO_`). Cosmetic; if that setting ever lands, revisit the word.

### Observations (non-blocking; pre-existing class / disclosed gaps / upstream's shape)

4. **Debug-stats only: an alone round's `SAGUARO_GLM_DFLASH_STATS` line prints the previous round's confidence
   column.** With `SAGUARO_GLM_LOOKUP=2` and `SAGUARO_GLM_DFLASH_STATS=<file>`, a round the lookup verifies alone
   skips `D.draft_start` (`src/core/glm_dflash.cu:2346-2349`), so `draft_finish` returns at
   `src/core/glm_dflash.cu:1896` (`if (n <= 0) return true;`) without reassigning `conf` — and the stats line
   (`src/core/glm_dflash.cu:2467`) then iterates the stale `conf`. The base code can already reach a stale `conf`
   the same way via the ahead thread's `room2 <= 0` skip (`src/core/glm_dflash.cu:2509`), so this is a pre-existing
   class, upstream's shape, and debug-output only — no token, state, or exactness effect (the drafts are still the
   sampler's picks). Not the port's to fix; noted so a card A/B reading the stats column is not misled.

5. **The step-3 `.cu` wiring is not compiled or run on this host (disclosed; the manager's first compile).** There is
   no `nvcc`/`hipcc` here, so `src/core/glm_dflash.cu` and `src/program/generate.cpp` are not built on the review
   host (report §6/§7 disclose this). Their correctness rests on (a) byte-identity with upstream `0870cccd4` —
   re-verified independently above, (b) the host-side round-replay test `tests/glm_lookup_test.cpp` (green; it
   replays `decode_dflash`'s round rule — `GlmLookup::choose` over the drafter's block and the lookup's run, the
   `alone` skip, `score_first`/`observe` — and asserts the same tokens with and without the lookup), and (c) the
   manager's card A/B (`scratch/port-maya-1166/run.sh`). The first real compile of the touched `.cu` is the
   manager's card build (listed below). This is an unavoidable host gap, not a code defect.

6. **Edge (opt-in, upstream's shape): the CLI path leaves `cur_img_pos` empty, so picture placeholders enter the
   index as ordinary tokens.** `cur_img_pos` is set only on the serve `GENI` path
   (`src/program/generate.cpp:5652`) and the several-conversation scheduler (`src/program/generate.cpp:4279`); the
   CLI `run_request(o.tokens, ...)` at `src/program/generate.cpp:5223` runs with it empty. `GlmLookup::history`
   (`include/maya/core/glm_lookup.hpp:90-107`) therefore marks nothing for a CLI request whose prompt carries image
   placeholders, and a run could propose past a placeholder. Output is identical either way (every draft is verified
   against the window's pick, `src/core/glm_dflash.cu:2459`), so this is a lookup-quality edge on an opt-in switch,
   pre-existing in the tree and byte-identical to upstream — not introduced by the port.

## Verification performed (against the REVIEW-BRIEF checklist)

- **Correctness bugs** — traced by reading, none found. Buffer bounds: `lk_cap` is `n_max_req >= 0 ? n_max :
  kPipeMax - 1` (`src/core/glm_dflash.cu:2297`) with `n_max` clamped to `kPipeMax - 1` on the pipelined window
  (`src/core/glm_dflash.cu:2261`, `kPipeMax = 16`, `include/maya/core/glm_model.hpp:1166`), so `lk_buf[kPipeMax]` /
  `lk_win[kPipeMax]` (`:2298`) cannot overflow; `GlmLookup::propose` caps at `std::min(room, max_n)` and
  `SuffixDrafter::propose` returns 0 for `max_k <= 0` or `n < 4` (`src/spec/suffix_drafter.cpp:119`), so a near-full
  context (`max_ctx_ - n_at - 1 < 0`) proposes nothing rather than reading OOB. Index writes are exactly-once: the
  first anchor `y` at `src/core/glm_dflash.cu:2309`, each accepted draft through the emit wrapper at `:2486-2489`,
  and the next anchor `y2` once at `:2494` (it is emitted to the caller once at `:2529` — the wrapper is not on that
  path, so no double-write); `commit_verify_window_tokens` returns `y2` unemitted
  (`include/maya/core/glm_verify_commit.hpp:46`). The drafter's ring is fed every round regardless of `lk_alone`
  (`D.inject` is separate from `draft_start`: `src/core/glm_dflash.cu:2342`, `:2508`, `:2522`), so skipping the
  drafter on an alone round does not starve the next draft. `draft_finish` with no `draft_start` this round is safe
  (`pend_n = 0` → early true, `src/core/glm_dflash.cu:1894-1896`). `SuffixDrafter::restart` short-circuits
  `have == 0 || have > n` before `std::equal`, so `restart(nullptr, 0)` and a shorter history never dereference OOB
  (`src/spec/suffix_drafter.cpp:95`); its keep path appends only the tokens after the held prefix and clears
  `last_match_` (`:100-102`), and the elastic table evolves identically to a rebuild (fill-driven growth, `grow()`
  at `:59-74`) — the `--bench` re-run confirms "same index: yes" at 30K/150K/350K. `GlmLookup::choose`'s four cases
  (`include/maya/core/glm_lookup.hpp:137-160`) match the documented rule and the test table; `alone()` requires
  `n > 0 && match >= trust` plus the warm decayed score (`:131-133`). The elided `struct GlmLookup* dflash_lookup_`
  member (`include/maya/core/glm_model.hpp:865`, declared before its definition) compiles in all three shapes — I
  reproduced the out-of-class-definition form with `g++ -std=c++17 -Wall -Wextra` in both include orders and the
  model-header-only order (class header first / definition after / use; model header alone; definition first) — and
  `src/core/glm_dflash.cu` includes `glm_lookup.hpp` (:20) before `glm_model.hpp` (:24), `src/program/generate.cpp`
  likewise (:29 before :30); the only two users of the member are those two files (grep). `cur_img_pos` at the
  wiring point corresponds to the current prompt (set per request, `src/program/generate.cpp:5652`).
- **Feature OFF unchanged** — `SAGUARO_GLM_LOOKUP` unset/`0` → `from_env` returns `nullptr`
  (`include/maya/core/glm_lookup.hpp:76-86`) → `lookup` is `nullptr` → `model.dflash_lookup_` is never assigned and
  stays `nullptr` → `LK = pipe && !explore ? dflash_lookup_ : nullptr` is `nullptr` (`src/core/glm_dflash.cu:2296`).
  Every new path is then inert: `lk_next` is never called (`:2308`, `:2493`), `lk_alone`/`lk_was_alone` stay false so
  the anchor gate reduces to `room > 0 && !D.draft_start(...)` (`:2346`), `lk_n == 0` so `choose` is not called
  (`:2369`), `lk_round` false so `score_first`/`observe` are skipped (`:2470`), `no_draft` false so the ahead thread
  behaves as before (`:2505-2510`), and the report line is skipped (`:2546`). The one new code that executes when
  off is the emit wrapper's `if (LK != nullptr) LK->wrote(t); return emit(t);` (`:2486-2489`) — a pass-through that
  returns `emit(t)` unchanged (upstream's own shape; the wrapper region is byte-identical to upstream). The decode's
  output and state are bit-identical to the base with the switch off; the `glm_lookup_test` noise case confirms the
  drafter's rounds are kept exactly when there is nothing to look up (878 = 878, 0 lookup rounds).
- **Locks / threads / stdout** — no new mutex or lock is taken; `GlmLookup` is touched only from the decode's own
  thread (`run_request` → `decode_dflash`), and `run_request` is never called concurrently (the several-conversation
  scheduler branches to `gen_admit` before `run_request`, `src/program/generate.cpp:5665-5669`, and decodes without
  DFlash — `src/program/generate.cpp:2958-2961` — so the lookup is not wired there; the card script refuses
  `--parallel > 1`). The `static` `lookup` is a function-local static (thread-safe init, single-threaded use in
  practice). The ahead thread captures `no_draft` by value (`src/core/glm_dflash.cu:2505-2506`) and reads no shared
  mutable lookup state. The per-request report line goes to **stderr** (`src/core/glm_dflash.cu:2546`,
  `GlmLookup::report`, `include/maya/core/glm_lookup.hpp:179`), beside the existing `win_prof_report`/prof lines —
  no new stdout write, so no `T`/`STAT`/`DONE` line interleaving is introduced.
- **Generated file** — `serve/qfn_engine.py` and `engines/qfn/` are untouched by the diff (the 10 changed files are
  `CMakeLists.txt`, `docs/SETTINGS.md`, `include/maya/core/glm_lookup.hpp`, `include/maya/core/glm_model.hpp`,
  `include/maya/spec/suffix_drafter.hpp`, `src/core/glm_dflash.cu`, `src/program/generate.cpp`,
  `src/spec/suffix_drafter.cpp`, `src/spec/suffix_drafter_test.cpp`, `tests/glm_lookup_test.cpp`); the
  source-plus-generator rule is not engaged.
- **Tests really exercise the change** — `suffix_drafter_test` (rebuilt from the committed source,
  `g++ -std=c++17 -O2`, `nice -n 19`): unit tests **OK** (the restart block — extended / same / differing / shorter /
  empty histories, past the nominal capacity, proposals agreeing — plus the tree's elastic-table tests); `--bench`
  **OK**, kept index equals the rebuilt one at every size (reset+append 1.57 / 18.55 / 103.58 ms against restart
  0.046 / 0.196 / 0.390 ms at 30K / 150K / 350K — the absolute figures move with host load, the identity and the
  ~30-270x advantage hold, matching the report §6). `glm_lookup_test` (rebuilt `-Wall -Wextra`, clean, `nice -n 19`):
  **OK** — the choice table, the picture-mark history, the kept/rebuilt index, the alone-score, and the round replay
  (edit: 311 → 120 rounds, 2.12 → 5.50 tokens a round, same tokens written, `=2` skipping the drafter on 30; noise:
  878 = 878, 0 lookup rounds). These exercise the host-side logic (`GlmLookup`, `SuffixDrafter::restart`); the `.cu`
  wiring itself is covered by the replay test and the manager's card A/B (observation 5).
- **No paths outside the repo, no secrets** — the diff carries no absolute path, no URL, no key/token/secret; the
  only path-like strings are repo-relative (`maya/spec/suffix_drafter.hpp`, `include/maya/core/glm_lookup.hpp`,
  `tests/glm_lookup_test.cpp`) in the `docs/SETTINGS.md` row and comments. `docs/SETTINGS.md:219` is the one added
  row, byte-identical to upstream's apart from the five setting renames.
- **Commits** — three named-path commits, no `git add -A`, no attribution trailers (no Co-Authored-By /
  Claude-Session / Assisted-by; `git log` body grep clean), author Ken Sanislo; the long single-line subjects match
  the house style for these port tasks (cf. `ae7d4fd0c`, `72b4b1b66`, `f77231ec7`). PLAN and REPORT are uncommitted
  (nit 1).

## GPU tests left to the manager (none run here — no GPU, no engine, no `nvidia-smi` load)

Per the plan's 12-07 rule, the card script `scratch/port-maya-1166/run.sh` (untracked under gitignored `scratch/`)
must run on every class the change touches and print exactness + speed on vs off. The classes, from the report §7
and the script's own `CLASS_NOTE`:

- **T4 sm_75 (4x T4 GLM DFlash2) — APPLIES, the home class.** The 4-part split is pipelined by default, so the
  lookup runs. `CONFIG=<4x T4 GLM config> SAGUARO_TEST_EXE=<sm_75 build> scratch/port-maya-1166/run.sh --port <p>
  --class t4`. Also owed: the real `nvcc` (sm_75) build of `src/core/glm_dflash.cu` / `src/program/generate.cpp` —
  the first compile with the port (observation 5).
- **RX 9070 XT gfx1201 (HIP) — APPLIES to the build; inert on a single card.** The touched `.cu` compiles under HIP
  (the manager's HIP build is the first real compile on this class). The lookup needs the pipelined window (a 2+ GPU
  split, pipelined by default from 3 parts), so point the script at a 3+ card HIP split config for the live A/B; a
  single card decodes as without it.
- **P40 sm_61 — INERT by default.** A 2-way split is batched (`dflash_pipelined(2)` false), so the lookup never
  fires; the A/B then confirms identity and no speed change (NEU). `SAGUARO_GLM_WIN_PIPE=1` would force the pipelined
  window — the manager's call.
- **Mac Metal — N/A.** `maya-metal` is a separate target (`src/metal/glm_metal_dflash.cpp`); this port does not touch
  Metal. The script prints N/A and runs nothing.
- **Exactness gate (all live classes):** the three arms (`SAGUARO_GLM_LOOKUP` unset / `1` / `2`) must answer
  **byte-identically**; a KL would be owed only if they differed, and the script FAILS rather than papering over it.
  **Speed:** tok/s per arm from the engine's DONE totals with the delta, plus the per-request `glm lookup:` lines as
  liveness evidence — the number the manager grades POS / NEU / NEG into `plans/q1/PORT-RESULTS.md`.
- **Tree-wide ctest slot:** `glm_lookup_test` is registered (`CMakeLists.txt:2095-2097`, host only, links `maya_spec`)
  between `suffix_drafter_test` and `controller_test`; the manager's build runs it under ctest alongside the rest.

## Reviewer compliance

Read-only review: I edited and committed **only** `REVIEW-RESULT.md` (named-path, `git add -f` past the shared
`info/exclude:42` that names it — the house way per `aca74fd8c` / `e28549027`), nothing else. Relative paths only;
no `cd ..`, no `git stash`, no `pkill -f` / `pgrep -f`; no sub-agents (every step done myself, one request at a
time); the two test modules the plan names run one at a time, CPU-only under `nice -n 19`; no GPU binary, engine, or
`nvidia-smi` load. Temp files and command output under `scratch/` only (`scratch/review-diff.txt`, `scratch/up/`,
`scratch/review-build/` — all untracked, `scratch/` gitignored). One disclosed metadata read: `git check-ignore -v`
printed the shared gitdir's `info/exclude` path and line numbers (the exclude file itself was not opened or listed).
No attribution lines on the commit.