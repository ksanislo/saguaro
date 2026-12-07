# REPORT-win-docs-135 - user docs for 1.3.5's native Windows source build (README + docs install page)

Plan: `PLAN-win-docs-135.md` (base `saguaro/dev` = ec20e9978, docs only, no GPU runs). Branch
`saguaro/q1-win-docs-135`. Two named-path commits, plus this report (see "The report commit" below).

## What changed

1. `4b3e9e241` - `docs/WINDOWS.md` (the Windows install page) now covers the plan's whole list:
   - The intro states the 1.3.5 tier up front: Qwen4, Qwen3.8-Flash-Next and Hy4-Flash are offered
     since 1.3.5 as source builds - **written for Windows, not yet built or run on a Windows PC** -
     linking the section that carries the detail. That is the tree's canonical wording already in
     WINDOWS.md's Qwen4 section (:88), SETUP.md:13, MODELS.md:43/:341 and AMD_SAGUARO.md:412; the
     Qwen4 section itself is unchanged (its heading and anchor are linked from three other pages).
   - The prerequisites (step 1) name the AMD path beside the CUDA one: AMD's HIP SDK for Windows,
     or nothing - with none found the setup offers AMD's ROCm SDK wheels in its `.venv`
     (AMD_SAGUARO.md#windows). Together with the bullets already there - VS 2022 Build Tools, CUDA
     Toolkit 12.8 (13 for RTX 20 and newer), 64-bit Python 3.10+, Git for Windows - the page now
     carries the plan's "VS Build Tools, CUDA or ROCm/HIP SDK, Python, git".
   - New **Updating** section: the dashboard's About > Update button (it stops and restarts
     Saguaro itself - serve/update.py's `_update` with saguaro.py's `SAGUARO_RESTART_ON_UPDATE`
     (:6549) and `UPDATE_EXIT` - so it needs nothing by hand); `git pull` + `START-SAGUARO.bat`
     (recompiles only what changed and starts); `START-SAGUARO.bat --update` (moves the checkout -
     default the latest release tag, `--ref <tag|branch|commit>` for another - and rebuilds every
     installed config's engines; never starts a server; the supervisor path of SETUP.md; a failed
     build leaves the engine from before in place and exits non-zero); a source-zip folder has no
     git (download the new release into a new folder and set it up there, as `--update`'s own
     refusal says).
   - New **Known limits** section: stop Saguaro before updating by hand (Windows keeps a running
     program's files locked - the plan's file-in-use limit; the code already guards the rename and
     the HIP DLL copy with "in use" warnings, saguaro.py:1373/:3443) and not a service (nothing in
     the repo installs a Windows service; the server and the engine end with the terminal -
     Ctrl+C or closing the window, which `stop_signals` (:6644) takes as on Linux via SIGBREAK).
2. `0e0caafc2` - `README.md`: the Quick start's Windows line links the guide -
   "Windows: `START-SAGUARO.bat` ([Windows guide](docs/WINDOWS.md))" - beside the setup guide
   (the footer's Windows link was already there).

Docs only: no code, no `serve/qfn_engine.py`, no engine, no workflow touched.

## Files

- `docs/WINDOWS.md` (+42/-1)
- `README.md` (+1/-1)

## Tests run and their results

The plan names no test module (a docs-only diff), so none were run. Checks actually performed, all
CPU-only, nothing outside the worktree:

- `scratch/check_links.py` (written for this task): every relative link and heading anchor of
  WINDOWS.md, README.md, SETUP.md, AMD_SAGUARO.md, MODELS.md. **WINDOWS.md and README.md: all
  resolve.** The misses it reports in the three files this task does not touch are pre-existing
  (open question 2).
- Fact checks against the tree, so nothing in the pages is invented: `checkout_ref` / `do_update`
  (saguaro.py:3821-4060) have no Windows branch that refuses (the one Windows-specific handling
  nearby is `refresh_vision`'s HIP toolchain fix, :3805); serve/update.py has no `WIN` at all;
  saguaro.py:6549 sets `SAGUARO_RESTART_ON_UPDATE` for the server it starts (platform-generic), so
  the dashboard's Update button works when Saguaro was started by `START-SAGUARO.bat`;
  `stop_signals` (:6644) takes Windows' SIGBREAK - "Ctrl+Break, the console closed" in its own
  docstring; `.github/workflows/windows.yml` at this commit compiles the QFN engine and
  saguaro-hy4 on Windows (compile only, no GPU on the runner), so the intro's CI sentence stays
  true; no Windows service mechanism anywhere (grep for schtasks / Task Scheduler / nssm / winsw /
  service install: nothing); the "in use" guards at saguaro.py:1373 (rename) and :3443 (HIP DLL
  copy) are the code's own.
- No GPU run, no engine, no `nvidia-smi`, no CUDA/HIP test binary.

## What was NOT done, and why

- **PART2-ALL.md was not copied in.** The plan says to copy it from
  `/data/llm/logs/opencode-dev/plans/q1/qfn-windows/`, but that path is outside the worktree and
  this run is forbidden to read, list or write any path outside it (such a command is refused and
  ends the run). No copy exists in the worktree or the git history (searched: `git log --all` over
  file names and blob contents - the same finding win2-ci's report recorded). The substance the
  plan wanted from it - the supported-vs-"written for Windows, not yet run on a Windows PC"
  breakdown - is the wording this tree already carries, and the page now states it up front (above).
  If the manager wants PART2-ALL.md itself in the repo (say under `ref/`), that copy has to come
  from outside this run.
- **The plan's "never commit REPORT/PLAN files" vs the run's "commit the REPORT".** This report is
  committed as the run instruction says, force-added past the shared exclude that names
  `REPORT-win-docs-135.md` (line 669 of the common dir's `info/exclude`) - the house way the
  previous task reports used, droppable at merge; `PLAN-win-docs-135.md` is left uncommitted, as
  both instructions agree on.

## Open questions

1. **PART2-ALL.md** (above): not copied in. If its breakdown differs from the tree's current
   wording anywhere, diff it against docs/WINDOWS.md, SETUP.md:13 and MODELS.md's rows.
2. **Pre-existing broken anchors** in files this task does not touch (found by the link check, left
   alone - outside the plan's named files): SETUP.md and MODELS.md link `METAL.md#qwen4` and
   `METAL.md#inkling` (METAL.md has no such headings), and AMD_SAGUARO.md links
   `#amd-instinct-mi300x--mi325x` within itself. Worth a follow-up docs pass.
3. **WINDOWS.md's intro** still says "on Windows 11 a user runs Maya-L on an RTX 4090, built with
   CUDA 13.4 (the speed table above, #63)" - there is no speed table above that line in the file
   (pre-existing; left alone, out of scope).
4. The plan says "1.3.5"; VERSION is `1.3.5-dev` and the CHANGELOG's section is "Saguaro 1.3.5
   (unreleased)". The docs say "since 1.3.5" exactly as the tree's existing wording does
   (WINDOWS.md, SETUP.md, MODELS.md, AMD_SAGUARO.md, CHANGELOG); nothing here pins a release date.

## GPU / Windows tests left to the manager

This diff is docs-only and changes no Linux or GPU behaviour, so no regression run is owed from it.
The manager's standing list for the 1.3.5 Windows offering itself (unchanged by this task, restated
because the page now speaks to it): the real-hardware MSVC build + run of `saguaro-qfn` /
`saguaro-hy4` on a Windows PC (the "not yet built or run on a Windows PC" caveat the page states),
the live `win_syntax_check` run over the Windows-targeted code, and the `windows.yml` compile job
when Actions is on.