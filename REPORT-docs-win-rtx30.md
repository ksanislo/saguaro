# REPORT-docs-win-rtx30 - the 12-09 Windows RTX 3070 findings recorded for the user: open a NEW console after installing the toolchains (0xC0000135 means this), the RTX 30/40/50 "unspecified launch failure" of rc3-rc5 and its rc6 fix, and the small desktop card's `--vram-reserve-mib` - docs only, three short notes, no code

Plan: PLAN-docs-win-rtx30.md (the 12-09 Windows RTX 3070 tester's three findings, to be added to the Windows
section of the setup/troubleshooting docs - short, user-facing, no task names).
Base: the plan's `saguaro/release/1.3.5` (v1.3.5-rc5). The worktree sat at ec20e9978 (the 1.3.4 merge, behind the
plan's base); fast-forwarded to d4762a34c (v1.3.5-rc5) before the first step, the house precedent. Branch
`saguaro/q1-docs-win-rtx30`; commits 83976e4fb (step 1), 82630b2fc (step 2), 839dc0133 (step 3), this report.

## What changed

Docs only - no code, no build, no engine. Three short user-facing notes, one per plan item, placed where a Windows
user looks for them (the canonical Windows page docs/WINDOWS.md and the symptom page docs/TROUBLESHOOTING.md). No
task or branch names appear in any added text.

### Step 1 - the new console / 0xC0000135 (83976e4fb)

- `docs/WINDOWS.md`, install step 2: the "open a **new** PowerShell or Command Prompt after installing the
  prerequisites" line now says why - a console opened before an install does not see the new PATH, and a "missing
  DLL" message (exit 0xC0000135) when Saguaro starts means this.
- `docs/TROUBLESHOOTING.md`: a new entry with the same fix as a symptom - "a 'missing DLL' message, or exit
  0xC0000135, when Saguaro starts: the console was opened before CUDA / the Build Tools / LLVM were installed ...
  open a **new** console, and run `START-SAGUARO.bat` again", linking WINDOWS.md.

### Step 2 - the RTX 30 / 40 / 50 crash (82630b2fc)

- `docs/TROUBLESHOOTING.md`: a new entry - "an RTX 30 / 40 / 50 card: a chat with a longer prompt dies with
  'unspecified launch failure'": on 1.3.5 rc3-rc5 the Qwen4 / Flash-Next engine was built for the wrong GPU
  architecture, so the card's tensor-core kernels trapped; fixed in rc6 (the engine is now built for the card's own
  architecture); on an older build set `SAGUARO_QSA_WARP=1` (the pre-sm_80 kernels) or rebuild with
  `--cuda-arch <the card's, e.g. 86>`. Placed with the other Windows entries.

### Step 3 - the small desktop card's reserve (839dc0133)

- `docs/WINDOWS.md`: a new bullet after the "a GPU filled to the brim pages" one - "a small desktop card (8-12 GB)":
  what `--vram-reserve-mib` does (the VRAM left free beside the expert pool, for the desktop and the engine's later
  allocations), the 1536 MiB the setup writes on a card this size, and when to raise or lower it (the engine's start
  line suggests a number: raise it when that number is larger, or when answers slow down after the first one -
  Windows paging; lower it when the number is smaller, the reserve having left the expert pool no room).

## Files

- `docs/WINDOWS.md` (steps 1 and 3)
- `docs/TROUBLESHOOTING.md` (steps 1 and 2)

Nothing else. `serve/qfn_engine.py` untouched (no engine change, no re-extraction owed); no CHANGELOG line (the plan
does not ask for one, and these are user docs, not a release note).

## Tests run and their results

None. The plan names no test module (docs-only task), so per the run rule none was run. The changes are additive
markdown - new bullets and entries, no existing line altered - and I inspected that no test module reads
`docs/WINDOWS.md` or `docs/TROUBLESHOOTING.md` (the `tools/test_*doc*.py` modules - api, docs_new_engines,
docs_testing, models, settings, tuning - read other pages), so the additions pin nothing and can break nothing. No
GPU, no engine, no build, no `nvidia-smi`; nothing outside the worktree read, listed or written; scratch/ unused.

## GPU tests for the manager

None owed - docs only, nothing built or run. The findings themselves are the 12-09 Windows RTX 3070 tester's; the
docs only record them. (If the manager wants a render check, the two pages are plain markdown with the house's
bullet/link style.)

## Open questions

1. **Placement.** The plan points at `docs/SETUP*.md` and the README's Windows part as where to find the Windows
   section; both only link to `docs/WINDOWS.md` (the canonical Windows page), so the notes went there and in
   `docs/TROUBLESHOOTING.md` rather than being duplicated into the linking pages. Flag if a pointer in SETUP.md or
   the README is wanted as well.
2. **The two rc6 behaviours documented are not on this branch's base.** The arch fix (the engine built for the
   card's own architecture) lives on `saguaro/q1-qsa-tc-sm86`, and the 1536 MiB small-card reserve on
   `saguaro/rc6-stage` (9b47205a8); this docs branch sits on the rc5 base and only records them, per the plan
   ("fixed in rc6", "the 1536 default"). The manager should ensure both land in the release the docs ship with.
3. **`docs/SETTINGS.md`'s `--vram-reserve-mib` row** still gives the engine's 700 MiB default and its 300 MiB auto
   floor; the plan did not name SETTINGS.md, so it is untouched. Flag if the 1536 MiB setup default should be
   reflected there too (it is a different figure - the setup's display rule, not the engine's auto-sizing floor).