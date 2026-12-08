# REPORT-int-135b — the 1.3.5 integration, second batch

Branch `saguaro/q1-int-135b`, base `ec20e9978` (the tip of `saguaro/q1-int-135`, the first 1.3.5 integration's
line — NOT merged here, not on the plan's list). The plan is one line: merge onto the integration branch every
passed branch not already in it — the twenty `saguaro/q1-*` names below — apply each review's small nits, drop
the REPORT/REVIEW files from the merges, add the CHANGELOG 1.3.5 lines, build CUDA + HIP into a NEW dir under
`nice -n 19`, and take the full tools + serve suites (CPU only) to 0 errors. This report is the ledger: what
was merged and how, what was fixed and what was left with its reason, what was built and run, and what is owed
to the manager's card.

HEAD of record: the last commit of this report (force-added past the shared `info/exclude` that names it, the
house way; `PLAN-int-135b.md` stays uncommitted, `scratch/` stays uncommitted and gitignored). 27 first-parent commits before this report (20 merges + 7
named-path), 119 counting the branches' own; this report is the 28th and the HEAD of record. No attribution
lines anywhere; `git add` named paths only; the tree clean after every step. No GPU anything: the build
compiled the engine and never ran it; both suites ran with `CUDA_VISIBLE_DEVICES=` empty; no engine run, no
nvidia-smi, no CUDA/HIP test binary.

## 1. The twenty merges

Each branch verified not-merged (`git branch --contains` / merge-base `ec20e9978`) before merging, merged
`--no-ff --no-commit` one at a time, task artefacts dropped (root-level `REPORT-*`, `REVIEW-RESULT`,
`FIX-REPORT`, `PLAN-*` and the task `DESIGN-*` files — the product-tree design home `docs/design/**` is kept),
then committed with the full ledger in the message. In merge order:

| # | branch | merge | what it brought |
|---|--------|-------|-----------------|
| 1 | win2-hy4 | `c074ff90c` | Hy4-Flash's two Windows fixes: `HY4_EXE` derives `.exe` under WIN (module default + `select_build_backend`), `hy4_main.cpp`'s `self_exe()` takes `_get_pgmptr` from `<process.h>` under `_WIN32`; Linux byte-identical |
| 2 | win2-ling | `c7add7036` | Ling-3.2-air offered on AMD under Windows: the CMake gate lifts (`MAYA_ENABLE_HIP AND NOT WIN32` → `MAYA_ENABLE_HIP`), the setup's Linux-only refusal drops for a Windows HIP PC (same card rules, the `windows_being_tested` warning), the engine keeps whole-carve K/V there (no Windows HIP VMM API; `kv=off` line); Linux identical |
| 3 | win2-update | `1ae5a8b56` (+ nits `a8fd82450`, `d167dade6`) | `--update`'s file-in-use rule on Windows: a running engine `.exe` is moved aside (`<exe>.update-running`) and the new engine built at the config's path (`file_in_use` / `aside_if_in_use` / `clear_aside`, the rollbacks never replace over a running file); Linux never moves anything |
| 4 | win2-tools | `0865b8529` | the tools' Linux-only name assumptions fixed: `qwen4_dayone`'s `--engine`/`quantize_bin()` spell `.exe` on Windows, `drafter_pack`'s `--requant --lib` defaults to `ggml-base.dll` there; both new test modules patch `sys.platform` both ways |
| 5 | win2-drafter-audit | `abc52c1ec` (+ shared nit `b743539fb`) | the drafter builders audited for Windows, five steps: the `.exe` names (re-fixed near-identically to the sibling — reconciled, keeping both sides' intent), `Plan.run`'s curl stdin as UTF-8 bytes, `drafter_pack`'s Windows lib default + the memmap released before the `.part` replace, `dmtp_ref`'s `DMTP_NPY_DIR` resolved from the env (no more one dev box's hardcoded path), the token-stdin test takes the bytes |
| 6 | win2-ci | `87cb1f40f` | `windows.yml` builds what the Windows setup builds today (saguaro-qfn + maya/maya-ds4/maya-mm3 + vision-qfn, the five-exe load smoke touching no device, hy4/ik2/ling commented stubs); timeout 45 → 120; Actions stays off (Ken's call) |
| 7 | win2-crosscheck-all | `269753fe5` | `win_syntax_check.py` generalised to any project's `compile_commands.json` (the top project's engine targets default, directory expansion, the unknown-target note, the HIP flags gain `MAYA_NATIVE_EXPERTS=1` + the ggml include) |
| 8 | win-docs-135 | `15e972b38` | `docs/WINDOWS.md` becomes the whole Windows install story (the 1.3.5 tier up front, the AMD path beside CUDA, Updating, Known limits) and the README's Quick start links it; the CI sentence auto-merged with win2-ci's and reads true |
| 9 | gate-prod-stop | `3b030dad8` | the release gate clears production off the cards before the model steps (CLAIM line, agents held, production stopped per host — Paul's only its Qwen4 server process once quiet — always restored by a trap EXIT, the VRAM fail-fast, the GPU-1 recheck with the 254 AWAY) |
| 10 | harness-flock | `5de069fcd` | `tools/card_tests/harness/win4.sh`: the card window takes the cards atomically (the CLAIM check and the write under ONE flock held for the whole window — the 12-06 incident), the cleanup trap kills only THIS window's recorded servers, `--dry` runs the protocol with no systemctl/clock/sudo call; `test_win4.py` races two real windows, peak CLAIM 1 |
| 11 | slot-alone-speed | `d6341b6e8` | `SAGUARO_SOLO_IN_PLACE` (off): a batch slot left alone decodes at solo speed IN PLACE (the solo-style chain window, `--spec-min-p`-gated drafts, `keep_prefix` commits, drops back in place when a second conversation arrives); the two rules pure (`solo_in_place.hpp`, 24-check CPU test); greedy tokens identical to the solo path |
| 12 | burst-replay | `3d39ccb27` | EMPTY merge — the branch's whole diff is its research report + review (the CPU experiment: today's suffix drafter vs the vendored DankAttn over 150 turns from this repo's own history; the GO/STOP rule inconclusive as written, the projections recorded), both dropped. The findings ride the branch's history; the manager's summary: the 8-row cap can never fire upstream (`min_rows=24` floor), B's edge rides on the anchor-x-seeded lookup |
| 13 | card-kv-elastic | `e22f1a75e` | carries `saguaro/q1-kv-elastic-vram` merged in: `SAGUARO_KV_ELASTIC_VRAM` (off) — the resident K/V as the elastic pool's lowest-priority borrower (`kv_elastic_vram.hpp`, the settle-side hook, the 34-check unit test); the card branch's own commits are its report's hand-off (the A/B left to the manager behind a mechanism blocker) |
| 14 | card-prompt-reserve | `9309430db` | EMPTY merge — report + review only, both dropped. IMPORTANT: the code under test is NOT on this branch — it is `beca19411` on `saguaro/q1-qfn-prompt-reserve`, reviewed twice (MERGE-WITH-NITS), NOT on the plan's list, so NOT merged here; the decision to take it into 1.3.5 is the manager's (§6) |
| 15 | kv-vram-elastic | `cc6df0a11` (+ nit `2f788a9c4`) | `SAGUARO_KV_RESIDENT_ELASTIC` (off; needs `--kv-resident N > 0`, serve mode, a VMM card — one line says why on fallback): the resident K/V window grows into free VRAM on the quiet settle and gives it back behind the giveway band (the four shrink triggers, coldness tail eviction, the host copy authoritative); the bookkeeping pure (`kv_resident_elastic.hpp`, 55-check CPU test); round-1's FIX-FIRST findings all discharged and verified by round-2 (MERGE-WITH-NITS); `docs/design/kv-vram-elastic.md` rides |
| 16 | burst-a | `86a7b6cc0` | `SAGUARO_BURST_EDIT` (0): the suffix drafter's forward cursor (+16 re-lock within 512 onto the unchanged text past an edit), DraftPolicy's streak trigger, the three solo propose sites wired; greedy identity on vs off unit-tested off-card (the verify pass is exact; the switch only reorders which window drafts) |
| 17 | qwen4-mtp-graft | `abed6476e` | the MTP graft in the stock `--update`: `tools/qwen4_graft.py` ports Unsloth's `MTP/graft_mtp.py` (Apache-2.0, NOTICE.md credits it); `graft_qwen4_models` checks every Qwen4 config's files against the two published releases and patches only the changed blk.40 bytes (sha256 both ends, fsync, read back); saved conversations survive; the branch's CHANGELOG line + catalog pin ride the merge |
| 18 | models-page-metal | `6aa19e2eb` | the models page: a Mac's GLM config is no longer "missing" (`maya-metal` runs `--gguf`, the Metal case checks the exe + its file as the others do), and a Mac's card says Metal, not CUDA (`backendLabel`) |
| 19 | speeds-mac-mtp | `d5b7f1d46` | `docs/SPEEDS.md`: the Mac's streamed Qwen4 cell (17.2 / 317, Dec 7 MTP 86% accepted) and the RX 9070 XT's MTP A/B (105.0 → 113.0 / 109.6) beside the kept entry; docs only — the graft CHANGELOG line already carries the A/B figures |
| 20 | ui-drafts-kept2 | `5f33a0682` | the Monitor's Speculation tile tells the drafts-kept story: the STAT carries the drafts' running totals, the tile prefers them ("Kept · MTP", the story in the tooltip), a batch slot's answer done logs one completion line per answer with its drafts. The branch touches `serve/qfn_engine.py` — the SOURCE file (the generator and `engines/qfn/serve/` were deleted by `3b064de7d`), so the generated-file rule is moot; disclosed here as the plan noted |

Conflicts, all resolved keeping both sides' intent:

- **win2-drafter-audit**: `tools/test_qwen4_dayone.py` (add/add — the two near-identical sibling fixes) and one
  docstring: kept this branch's superset docstrings and `PlanRun` class with HEAD's both-ways `sys.platform`
  patching and the shared bodies; `tools/qwen4_dayone.py` + `tools/ds4/drafter_pack.py` auto-merged correctly.
  The review's one real decision (the overlap with win2-tools — take one or reconcile) is reconciled: this
  branch's steps 2/4/5 are not covered by the sibling, the sibling's step 3 stands in the merged bodies.
- **qwen4-mtp-graft**: `saguaro.py`'s insertion-site clash (win2-update's aside helpers `file_in_use` /
  `aside_if_in_use` / `clear_aside` + the N3 nit, vs `graft_qwen4_models` at the same spot): kept both, the
  aside helpers first; verified by reading the merged `do_update` (`clear_aside(vaside, p.name)` above,
  `graft_qwen4_models(paths)` below the engine loop) and by the tests (187 OK across the three modules).
- **generate.cpp / CMakeLists.txt** auto-merged additively across slot-alone-speed → card-kv-elastic →
  kv-vram-elastic → burst-a → ui-drafts-kept2. The one ordering that matters was read and verified: in
  `elastic_idle`, kv-vram-elastic's window settle runs BEFORE the give path (design 3.6's priority — the window
  is the first to give and the last to take) and card-kv-elastic's `kv_elastic_vram` borrower runs after it —
  both features' intent kept.
- **docs/WINDOWS.md** auto-merged with win2-ci's CI sentence (the five exes) — reads true with win-docs-135's
  rewrite. **tools/test_setup_qwen4.py** auto-merged across drafter-audit and graft.

## 2. The nits — applied, and left with their reasons

Applied (named-path commits, each module re-run green):

- `a8fd82450` — win2-update N3: `clear_aside` says "still in use" only of an aside that is still there
  (`unlink(missing_ok=True)` + the `exists()` recheck); the review's own fix, Linux never reaches either branch.
- `d167dade6` — win2-update N1 + N2: the new test class carries the file's own `@unittest.skipUnless(HAVE_GIT)`
  guard, and the three Windows-only paths the review found untested (the reader-refusal undo, the engine-phase
  rollback with a reader in the config, the vision-phase failure after a successful engine build) now have tests
  with the existing harness. The module: 49 OK.
- `b743539fb` — win2-tools N1/N2 + win2-drafter-audit nits 3/4 (the shared pair): the `--requant --lib` help
  names the Windows library too (`ggml-base.dll`), and the two new test modules end with a newline. 27 OK.
- `2f788a9c4` — kv-vram-elastic NIT-1: the design now says what the window's band is when the giveway is
  unconfigured (`gw_lim` keeps the struct defaults 512/512/256 MiB — `vram_giveway.hpp:34-45`, filled from the
  env only under the switch, `generate.cpp:15676-15681` at this tree; no priority inversion, every give soft).
  The review's "one line in the report or the design would settle it" — the report is dropped, so the line is
  in the design. Doc only.

Left, with the reviews' own reasons (all recorded in the merge messages):

- win2-drafter-audit nit 1 (no test runs `requant()` itself — it needs a real ggml library via ctypes),
  nit 2 (the Windows default lib name assumes MSVC output; MinGW keeps the lib prefix — `--lib` overrides and
  MSVC is the usual Windows llama.cpp build), nit 6 (`npy_dir`'s `strip()` edge — an improvement, noted only).
- win2-hy4's three nits: the review itself says no action (the module-default `WIN=True` branch is consistent
  by inspection, the report's citation nit is moot with the report dropped, `t1.py`'s exact-name family lookup
  is pre-existing and out of scope).
- win2-ling F4 (the stale "still owed" strings in `ling_about` / the `--model` help and the docs) and F5 (no
  test asserts the new `windows_being_tested` call fires for ling): the review leaves them — the wording depends
  on the Windows build's actual status, which is the manager's card batch (§6).
- burst-a's one nit (the report's "8 rows" is config-dependent — the streak's full window is the policy's cap
  `o.spec`, not a hardcoded `kVerifyMaxT`): report wording, moot with the report dropped.
- kv-vram-elastic NIT-2 (solo settle eligibility), NIT-3 (`kvw_seen` allocated even with the switch off —
  behaviorally identical), NIT-4 (the LOW-3 residuals — documented): no code action per the review.
- card-kv-elastic / burst-replay / card-prompt-reserve carry no code nits (the two card branches are hand-offs;
  prompt-reserve's code nits ride its own branch's review, unmerged).

## 3. The classifications and the CHANGELOG

- `3acc51590` — `tools/test_repeatable_switches.py` classified the four switches the merges added that
  `engines/qfn/src` reads and neither list named: `SAGUARO_SOLO_IN_PLACE` in REVIEW as inert (it implies
  `--batch-mtp`, which needs `--batch 2+`; `--repeatable` pins batch 0, so the gate turns it off — verified by
  reading the merged `generate.cpp`), and `SAGUARO_KV_RESIDENT_ELASTIC` / `_MAX` / `_STEP` in NEUTRAL, bare and
  alphabetical (the window's grow/shrink is performance-only — the host copy is the authority — so the tokens
  are the same on and off, and the switch is off by default). `SAGUARO_BURST_EDIT` needed no entry (burst-a
  classified it NEUTRAL on the branch); `SAGUARO_KV_ELASTIC_VRAM` is read from `engines/qfn/include`, which the
  test does not scan. The module: 5 OK.
- `b7ac8f8d5` — the CHANGELOG: one plain-words line per user-visible item under `### Saguaro 1.3.5
  (unreleased)`, after the Windows and MTP-graft lines, in the house's format (the switch named with its
  default, no measurement claimed that the tree does not carry): slot-alone-speed, kv-elastic-vram (the line
  the previous integration's CHANGELOG step carried for the same code on the same base, re-verified against
  the merged tree), kv-vram-elastic, burst-a, win2-update, win2-ling, models-page-metal, ui-drafts-kept2. No
  line for the tool-only / docs-only / CI-harness-gate branches (win2-tools, win2-drafter-audit, win2-ci,
  win2-crosscheck-all, win-docs-135, gate-prod-stop, harness-flock, speeds-mac-mtp — the graft line already
  carries the mortar A/B figures the SPEEDS entry records), for win2-hy4 (its fixes land in the same
  unreleased Windows tier, so no user ever sees the broken state), and for the two report-only branches. The
  qwen4-mtp-graft line rode its merge.

## 4. The builds

- **CUDA — PASS.** `nice -n 19 /opt/llm/saguaro/.venv/bin/python tools/build.py scratch/build-int135b-cuda`
  (NEW dir; log + pid in `scratch/build-int135b-cuda.log` / `.pid`): 8 engine files, 13:25, rc 0,
  `scratch/build-int135b-cuda/qfn/saguaro-qfn` linked, 108,684,936 bytes, sm_75 (`QFN-BUILD.json`:
  `src 6063e52e01d50639`, archs [75]). The compilers' output (`build-engine.log`): the g++ warnings are
  exactly the nine known pre-existing sites — `conversation_file.cpp` 1395/1540, `layer.cpp` 611/3743/3814/
  4106/4256 (the five known sites, line-shifted +488 by kv-vram-elastic's additions to the file), `verify.cpp`
  3778, `generate.cpp` 17779's unused `w` — and none is in a file the merges did not touch; the ptxas remarks
  (`#128-D` loop-not-reachable and the rest) are the tree's pre-existing noise in kernel files the merges did
  not touch. No new warning from any merge.
- **HIP — BLOCKED on this host, substituted and disclosed.** No ROCm here (`/opt/rocm*` absent, no `hipcc`),
  so a real HIP engine build is impossible — the same block the previous integration and the house's
  qfn-windows tasks found. What stands in its place, all rc 0: `tools/check_hip_compat.py` (every CUDA name and
  header the HIP build compiles has a mapping, no inline PTX, no void* arithmetic — the tool's own pre-existing
  SyntaxWarning disclosed), `tools/check_pre75.py` (181 sources of the Pascal-tier engines), and the CUDA build
  itself — the only `.cu` file any of the twenty merges changed is `engines/qfn/src/kernels/cuda/kv_stream.cu`
  (kv-vram-elastic), and it compiled clean under CUDA; `hy4_main.cpp`'s change is a Windows-only include gated
  on `_WIN32`. The first real HIP build of the merged tree is the manager's (§6).

## 5. The suites — both 0 errors

- **tools: `Ran 2462 tests — OK (skipped=22)`, rc=0** (foreground, `CUDA_VISIBLE_DEVICES=` empty, 509 s; log
  `scratch/tools-suite-3.log`).
- **serve: `Ran 1754 tests — OK (skipped=24)`** (5776 s on a host running at load 45-80 from other tenants;
  log `scratch/serve-suite-2.log`). Run in the background behind a driver that re-installs Python's default
  SIGINT handler before discovery — the state a foreground run carries and the `&`-induced SIG_IGN does not
  (§5's artifact, so the background run is the same state as the foreground one); the trailing
  interpreter-shutdown ResourceWarnings (`/proc/cpuinfo`, `/proc/stat`, the shutdown fds) are the tree's known
  noise, disclosed by the previous integration's report too. The 3 tests over the base's 1751 are the merges'
  additions to the existing serve modules; the 24 skips match the previous integration's run.
- **The background-invocation artifact, found and root-caused — disclosed in full.** The first two tools-suite
  runs were launched as background jobs (`nohup ... &` from this non-interactive shell) and each ended with
  the same three failures: `test_p40_sweep_disk`'s Ctrl+C trap test and `test_setup_tui`'s two Ctrl+C screen
  tests. They were neither merge-induced nor flaky: this shell puts background jobs (`cmd &`) with **SIGINT
  set to SIG_IGN**, and SIG_IGN survives `exec` into every child. Probes: a background python prints
  `signal.getsignal(SIGINT)` = SIG_IGN while a foreground one prints `default_int_handler`; a raw
  `bash -c 'trap ... INT; kill -INT $$; echo NOT-REACHED'` exits 130 in the foreground and 0 in the
  background; the single failing test reproduces 1:1 under `&` and passes in the foreground; a driver that ran
  all 903 earlier tests in the foreground then the p40 module passed clean. With the disposition ignored, the
  p40 bash harness cannot trap its self-sent SIGINT (exit 0 + NOT-REACHED — the exact failure signature) and
  the setup-TUI tests' children ignore `Bridge.stop()`'s `killpg` SIGINT (no marker, the thread never ends).
  The tests and the code under test are byte-identical to base (the empty diff verified), so nothing in the
  merges caused it. The green foreground run above is the suite result of record. (The `b2216d16c` commit
  message, written before the root cause was found, calls the three "load flakiness" — this section corrects
  that characterization; the rename red it fixed was real and is fixed.)
- The win2-ling review's F1 (`test_model_step_checks_the_sha256`'s size+mtime cache on this ZFS box) PASSED in
  the green run — no workaround needed here; the review's latent note (the cache trusts a file rewritten within
  the same mtime tick) stands as disclosed, out of scope.
- `tools/test_repo_tidy.py` will flag this report once it is tracked (the house's known artifact — the previous
  integration's review carried the same sentence). The suites of record above ran before the report existed;
  the next dev merge drops the report from the tree, as the plan's drop rule has it.

## 6. What the manager runs next

The card batch (nothing GPU was run here — no engine, no test binary, no nvidia-smi):

1. **The first real HIP build of the merged tree** on a ROCm host (`tools/build.py --backend hip`), and the
   Ling Windows HIP build (win2-ling: gfx1100+, `START-SAGUARO.bat --backend hip --gpu 0 --setup --model
   ling-3.2-air-maya-s`, expecting the configure's no-VMM line and the engine's `kv=off`), then the AMD and
   NVIDIA Windows end-to-end runs and the `windows.yml` job (never exercised — Actions off, Ken's call).
2. **slot-alone-speed's A/B** (the report's own list: the gap, the copy cost, 100K/300K on the 9070 XT and the
   4xT4 split) and **kv-vram-elastic's GPU batch** (the grow/shrink on-card, the giveway interaction — the two
   plan-named CPU tests ran green on the branch, 55 + 59 checks).
3. **kv-elastic-vram's A/B** behind its mechanism blocker (the card branch's report's own words) and
   **burst-a's card check**; **qwen4-mtp-graft's** graft is CPU-side complete — the manager's Mortar numbers
   already ride the CHANGELOG line.
4. **The prompt-reserve decision**: `beca19411` on `saguaro/q1-qfn-prompt-reserve` (the STAGE card's
   prompt-path reservation under VRAM pressure — reviewed twice, MERGE-WITH-NITS, no correctness bug) is NOT
   on the plan's branch list and is NOT merged here. The previous integration's CHANGELOG carried its line
   ("the STAGE card's prompt-path reservation under VRAM pressure"); whether 1.3.5 takes it, and with which
   build base (the card-prompt-reserve review's comparison-base question: the branch's own base vs the branch
   merged onto the current tip), is the manager's call. Its card batch (the rc1 reproduction with the VRAM
   holder, the free-card parity arm, the `own_fits` line, the 256-lendable window) rides the branch's history.
5. **win2-update's real-PC list** (`--update` under a running server, the reader config, the refused rename,
   the probe on a real `.exe`, the re-exec's exit code) and the tools' real-PC runs (qwen4_dayone steps 4-5,
   `drafter_pack --requant` loading `ggml-base.dll`, the MTP tools' writes with the server idle, `dmtp_ref`
   with `DMTP_NPY_DIR`).
6. **harness-flock's install**: `win4.sh` into the live harness folder plus its README line (the branch's
   open questions: it is a rebuild from the plan's description plus the repo's claim conventions — the
   manager's diff decides what else to carry over; non-flock claimants are checked but do not take the lock).
7. **gate-prod-stop's open questions** (the `paul.hold` location, monitor/page unwrapped per the plan's list,
   the quiet-log budget, no forced reload of Paul's production, the VRAM check's card scope) — the branch's
   67 CPU-only tests stand as its evidence.
8. **win2-ling F4's stale strings** (the "still owed" lines in `saguaro.py`'s `ling_about` / the `--model`
   help and the docs) once the Windows build reports back — the review's own scoping.
9. **kv-vram-elastic LOW-6**: the coldness eviction order is implemented and unit-tested but not wired (the
   accepted documented deviation); the wiring decision is the manager's.

## 7. Hygiene

27 first-parent commits, each with its ledger in the message; the two empty merges carry two parents and say
why; no attribution lines in any commit; named-path `git add` only (never `-A`); `PLAN-int-135b.md` and
`scratch/` uncommitted (the plan excluded through the shared `info/exclude`, the house way); this report is
force-added past the same exclude (lines 694-695 of `/data/llm/maya/.git/info/exclude` name it); nothing
outside the worktree was read, written or run (the shared exclude was queried through `git check-ignore`, not
read as a file); the venv is `/opt/llm/saguaro/.venv/bin/python` throughout; every suite run carried
`CUDA_VISIBLE_DEVICES=` empty.