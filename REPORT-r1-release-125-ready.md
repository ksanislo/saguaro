# REPORT - R1: release readiness for 1.2.5 (PLAN-r1-release-125-ready.md)

Run on dev HEAD `3d430a95b` (the branch `saguaro/q1-r1-release-125-ready` is exactly at `saguaro/qfn-first` -
confirmed with `git rev-parse`), Python `/opt/llm/saguaro/.venv/bin/python` (3.13.5, where CI's job uses 3.12),
no GPU. PASS / TODO (who) per item, per the plan.

## 0. docs/RELEASE-CHECKS.md - the no-GPU checks

- `python tools/maya_changed.py v1.2.4`: PASS (runs, prints the plan). 445 changed files -> **every model is FULL**
  (maya, maya-ds4, maya-mm3, maya-hy4, saguaro-ik2, qfn_engine all build), 37 changed C++ test binaries listed,
  Python suites always run (done: step 4). The `--bench --compare` / `maya_golden --check` / nightly rows it asks
  for are GPU work: **TODO (manager / Ken)** per machine and layout.
- `tools/refresh_prices.py` (no GPU, but it calls OpenRouter): not run here - it belongs to the cut itself.
  **TODO (manager)**: refill `data/api-prices.json` before the release.
- The rest of RELEASE-CHECKS (golden captures, mem_vs_ctx, page_check, loop/vision/long-context) needs a card:
  **TODO (manager / Ken)** - the usual release-night items.

## 1. VERSION / saguaro_version.py / CHANGELOG's 1.2.5 heading

- VERSION: PASS - `1.2.5-dev`; `saguaro_version.py` hard-codes no version (it reads VERSION / git, so nothing else
  can go stale). The `-dev` removal at the cut is the release act itself: **TODO (manager)**.
- CHANGELOG heading: PASS - `### Saguaro 1.2.5 (unreleased - draft)`, the date placeholder present; "Based on
  Project Maya v1.1.84" is true at HEAD (v1.1.84 is an ancestor; upstream tags v1.1.85/v1.1.86 exist but are not
  taken - the u85 intake is still card-testing per the plan header). **TODO (manager)**: decide the date and confirm
  the v1.1.84 base wording.
- Merges since v1.2.4 (`git log --first-parent v1.2.4..HEAD --merges`: 66) against the 1.2.5 section (kept current
  by c1-c4 + per-merge lines): **merges with no CHANGELOG line** - engine claims, wording not invented here,
  **TODO (manager)**:
  - `097e5758b` t3 - serve's end-of-thinking rule for DeepSeek (the `think_end_id` guard had dropped deepseek:
    user-visible for DeepSeek answers).
  - `5c2c6948e` s5 - GLM / DeepSeek / MiniMax print the request's own read progress (`new_read= read_ms=`), the
    server prefers it (parity a1 item 1).
  - `a3ac6bf39` g13 - the Mac QFN context menu stays at 262144 (no YaRN on the Metal engine); METAL.md says why.
  - `d3b0d484e` pr-take-2 - upstream #1241, #1382, #1381, **#1395 (Inkling tool-call ids/names - user-visible)**,
    #1386 (`pack_gguf --engram`); only its #1355/#1371 hy4 part is covered by the existing upstream line.
  - `9635cbd31` s-reload-wording - one restart log line's wording; arguably no line needed.
  - No line needed (internal CI / tools / changelog-only): s-refusal-words, t1, t2, t4, t4b, t5, ci1, mp3, c1-c4,
    ab28e4d4a (1.2.4 into dev); P125j/P125k are side-branch merges whose content the draft covers (layer pause,
    own-stream park waits).
- Plain doc slips fixed in this run (commit `06de9580a`): CHANGELOG's live update header said `START-MAYA.bat`
  (the old names are gone -> `START-SAGUARO.bat`); `docs/LING.md:31` linked the deleted `AMD_MAYA.md` (now
  `AMD_SAGUARO.md` - d1-readme-cleanup fixed the other two, this one rode in with the Ling files).
- **TODO (manager)** CHANGELOG 1.2.5 prose to fix (engine/claim wording - not touched here):
  - Docs section: "The README is a short front page (448 -> 242 lines)" is stale - README is **147** lines at HEAD
    (the ed3d1fa61 redesign followed d1-readme-cleanup; 448 is the v1.2.4 tag's count, verified).
  - Docs section names the 4xT4 / 2xT4 / 1xT4 speed additions but not `7fbad4843`'s RX 9070 XT rows
    (DeepSeek GSQ-RCO IQ2_XS 14.6 / 729, MiniMax Maya-S 5.0 / 113, mortar batch 21).
  - Known issues "*Still open from 1.2.4*: On AMD (HIP), GLM-5.3's latent cache is still pinned whole at load
    (2.8 GB at 262K)" conflicts with the landed p125w ("GLM's pinned latent cache starts empty on HIP too",
    0 MiB at 32K and 262K).

## 2. README and docs pages, `<v1.2.4>..dev`

User-visible changes in the eight files: README became a front page (banner, badges, "Runs here on" table, monitor
frame, links); the old content moved to new docs/SPEEDS.md, docs/BENCHMARKS.md, docs/MONITOR.md and into
MODELS/SETUP/USING/TROUBLESHOOTING; AMD_SAGUARO.md now says DeepSeek and MiniMax **run** on the RX 9070 XT (with
numbers) and Hy4 is offered there; METAL.md gained the Qwen-on-Mac section and the 262144/YaRN explanation
(g13); SETUP.md gained GPU-AMD status, the `LimitMEMLOCK=infinity` unit line + memory-lock bullet (P125q), the
GLM 1M context-menu line, and the GLM rerun-keeps-its-settings paragraph; MODELS.md gained the at-a-glance table
and the Quality section (DeepSeek `SAGUARO_DS4_SLOT_KEEP` now on by default, Hy4 1M elastic line).

Numbers checked against a source (all PASS unless flagged):
- SPEEDS / BENCHMARKS 4xT4 DS4 21.1/382, MM3 7.7/191; 2xT4 Qwen 25.6/721; 1xT4 20.6/725 <- CHANGELOG Docs line (c4).
- RX 9070 XT DS4 14.6/729, MM3 5.0/113 <- commit 7fbad4843's own `--bench` on dev 33d8e74f5 (mortar batch 21);
  no CHANGELOG line (flagged above).
- AMD DeepSeek 160/619/1097 + 14-31, MiniMax 69/118 + ~5.5, Hy4 17.3/445 <- a2 / g11 / d1 merge messages and the
  CHANGELOG lines; the AMD_SAGUARO tables and SETUP/MDODELS mentions agree internally
  ("160-1100" / "69-118" / "17.3 / 445").
- Hy4 "~32 / ~590", Inkling "~40", "~71 / ~1670", Qwen "~40 / 524" on RX: `~`-figures the page declares come from
  the model's own pages; the Qwen RX pair sits inside AMD_SAGUARO's 27-41 tok/s and 520-1,080 tok/s ranges (the
  "524" is oddly exact next to "~40" - informational nit).
- M2 Max Qwen 10.5/169 (Saguaro 1.2.4) and the older 1.2.1 rows are carried pre-1.2.5 rows; 1-chat/2-chat/4-chat
  37.3/61.1/95.0 <- the same table.
- README's monitor frame (49.6, 15.7/16.0 GB, 67.9% ...) is a labelled example screenshot from the 4x T4, not a
  speed claim - no source needed beyond the caption.
- **TODO (manager)**: `docs/MODELS.md:31-32` and `docs/SETUP.md:12` still say DeepSeek and MiniMax "have not run
  on an AMD GPU yet" - contradicts AMD_SAGUARO.md / a2 now carrying measured AMD runs. `test_docs_new_engines`
  does not pin these rows (it stays green), so the contradiction ships silently. Rewording is an engine claim.

## 3. The setup's upgrade path 1.2.4 -> 1.2.5 (read of the code)

What a 1.2.4 install sees on `./saguaro.sh` after pulling 1.2.5:
- **QFN build folder**: `fresh_qfn_build` (saguaro.py:2392-2399, called at saguaro.py:2481, 2763, 2829, 8142) finds
  `STRATA_*` keys in `build/qfn/CMakeCache.txt`, prints "qfn: engines/qfn's build options were renamed SAGUARO_*,
  re-configuring it from scratch ..." and deletes the folder - the next configure/build of `saguaro-qfn` is fresh
  (and the vision build likewise at 8142). Same for a hand-passed `-DSTRATA_X` (configure stops naming `SAGUARO_X`,
  s11).
- **Textual wheel install**: first 1.2.5 start installs the setup/dashboard screen from the vendored wheels
  (`third_party/wheels/textual-8.2.8`, committed): "Preparing the setup's screen (Textual, from
  third_party/wheels: nothing is downloaded) ..." (saguaro.py:6031-6059); offline (`--no-index`), nothing is
  fetched; on failure it warns and runs plain text; outside `.venv` it stays plain.
- **memlock**: `saguaro.sh` (saguaro.sh:13-26, P125q) raises the soft memlock limit to the hard one on every Linux
  start; when even the hard limit is under 8 GiB it prints the limits.conf / `LimitMEMLOCK=infinity` hint once.
- **Renamed settings in existing configs**: the runtime `MAYA_*` / `STRATA_*` / `DS4_*` names are kept
  (CHANGELOG "Kept for compatibility"; the compatibility map itself is docs/UPSTREAM.md "optional later"). The one
  exception: QFN's runtime off-switch `STRATA_SM60_PERF` was renamed to `SAGUARO_SM60_PERF` (ci1) **with no alias** -
  verified the 1.2.4 setup never wrote it into a config (`git show v1.2.4:saguaro.py`: no SM60_PERF), so only a
  hand-set shell/env loses its effect, silently. The manager's own CI1 review recorded this (finding M1); one draft
  line in the Pascal bullet would cover it: **TODO (manager)**.
- **Default flips an existing config does not restate** (behaviour comes from the engine/serve, no config rewrite):
  GLM elastic on for CUDA (new AMD configs write `SAGUARO_GLM_ELASTIC=0`, saguaro.py:4186 - an existing 1.2.4 AMD
  config lacks the key; HIP's lazy latent cache is p125w's own path), DS4 slot-keep on (new `<model>/var/slots`
  folder appears), Inkling's 32K K/V start step, MM3/DS4 elastic on. All carry CHANGELOG lines.
- Metal `--parallel` removal (mp2) cannot hit an existing install: 1.2.4 had no Mac QFN config at all (Mac was
  GLM-only). The `"allow"` setting defaults to loopback - no change for existing single-PC installs.

## 4. tests.yml's python job on this checkout (dev HEAD 3d430a95b)

Run one at a time with the house venv; every step PASS:
- `tools/check_hip_compat.py` - rc 0 (one SyntaxWarning it prints while reading qfn_engine's embedded strings, same
  as CI).
- CPU-only C++ steps, exactly as the workflow writes them: `glm_memory_test` (with `-Iinclude`, the ci1 fix) PASS;
  `ds4_cpu_prepare_rows_test` + the stub variant PASS; `ling_unit_test` PASS (its O_DIRECT probe is refused on
  tmpfs - handled, same as CI); `hy4_tp_summer_test` PASS.
- Server tests: `discover -s serve` -> **Ran 1330, OK (skipped=15)** - identical count to GitHub's green run.
- Installer and tools tests: `discover -s tools` -> **Ran 1526, OK (skipped=83)** (GitHub's number was 1512/1520 at
  ci1; skip counts are environment-bound - this tree has no `third_party/llama.cpp`, so the gguf-py tests take the
  house clean-skip; CI's job adds it via a checkout step at the pinned commit 3cf03257f).
- The three rename gates CI1 ran (`rename_env.py --check`, `rename_internal_maya.py --check`,
  `rename_upstream.py --check`): all rc 0 - including after the LING.md link fix in step 1.
- Note: this box is Python 3.13.5 (CI pins 3.12); nothing here diverged.

## Files this run touched

- `CHANGELOG.md` (line 4: START-MAYA.bat -> START-SAGUARO.bat), `docs/LING.md` (line 31: AMD_MAYA.md link ->
  AMD_SAGUARO.md) - commit `06de9580a`.
- This report (force-added past the REPORT-*.md exclude, the house way).
- Scratch only: scratch/cl125.md, scratch/docs.diff, scratch/serve-tests.log, scratch/rn*.log, scratch/*.o-style
  test binaries from step 4.

## Open questions

1. The worktree was re-based by the harness mid-run (reflog: fresh checkout + `reset: moving to HEAD` at 3d430a95b);
   work done on the pre-reset tree (a different plan shape) was wiped. Everything above ran from scratch on the
   current base; nothing from before survives - flagging it so no one looks for those commits.
2. Does 1.2.5 ship based on v1.1.84 with v1.1.85/v1.1.86 (upstream tags present in the object store) for 1.2.6?
   The draft and c2's "Ling noted as 1.2.6" say so - confirm at the cut.
3. The four CHANGELOG prose fixes (line count 147, the RX 9070 XT speeds line, the HIP latent-cache known-issue,
   the missing lines for t3 / s5 / g13 / pr-take-2) and the MODELS/SETUP AMD rows - all manager wording.
4. GPU-side readiness (FULL benches for all six engines against v1.2.4 per maya_changed, golden captures,
   refresh_prices, page_check, the nightly status lines) is the other half of release day: manager / Ken.
