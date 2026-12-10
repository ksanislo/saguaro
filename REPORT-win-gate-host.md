# REPORT-win-gate-host.md - the win host: what the release gate can check on the mortar win11 VM without a GPU

The gate's fifth host: `tools/release_gate.py win <ref>` runs the Windows source builds' stock commands over ssh
(PowerShell as the remote shell) on the Windows 11 VM on mortar - the host the 1.3.5 Windows source builds and the
tester's RTX 3070 runs on, and the first one the gate covers.  The VM has no GPU passthrough yet, so the host runs
the steps that hold without a card: the stock PC check and setup (the card rules faked with a stand-in nvidia-smi
saying the tester's 3070), the build log (its compiler warnings included), the engine's DLL path (the tester's
0xC0000135), and the stock update replacing a held engine file - plus the model steps, which SKIP (and pass) while
nvidia-smi does not answer and run once the VM gets a GPU.  Base: ec20e9978 (Merge Saguaro 1.3.4 back into dev,
VERSION 1.3.5-dev), branch saguaro/q1-win-gate-host; the branch sits 394 commits behind sguaro/release/1.3.5 (their
merge-base is the base commit), so every step is version-agnostic - it runs against whatever candidate ref the
manager names.

## What changed

- edef40ad5 - the win host in tools/release_gate.py: HOSTS gains "win" ("Windows 11 VM on mortar (no GPU passthrough
  yet): the Windows source builds' host", note "mortar win11 VM (Windows source build)", said "the Windows VM");
  steps_for dispatches win to the new steps_for_win; remote_shell("win") is
  `powershell -NoProfile -ExecutionPolicy Bypass -Command -` (the step on stdin - the VM's OpenSSH server runs it,
  the script's `exit N` is the step's verdict); a --cuda-arch knob (default "86", the tester's 3070's compute
  capability) names the build's architectures; the module docstring carries the win host's step list.
- 3a0b70e09 - the review pass: the .venv bootstrap made faithful to START-SAGUARO.bat (its repair of a .venv from a
  run that failed half-way, its :findpy picks with the version probe and the per-user folders, its :venv create -
  no pip install, as the bat pip-installs nothing before a run either); update-running touching every engine
  compilation unit so the rebuild's link reaches the held file (the checkout is already at the ref the setup built -
  without a changed source ninja finds nothing to do and the step would pass vacuously); explicit step exits; the
  model steps' no-config message saying how to set the install up.
- 309e01eda - the tests (tools/test_release_gate.py): the win steps' command generation pinned as text (WinQuoting,
  WinUpdateStep, WinVenvBootstrap, WinFakeCard, WinCheckStep, WinSetupStep, WinBuildLogStep, WinProbeStep,
  WinUpdateRunningStep, WinModelSteps - 29 tests), the win CLI dry-run and remote_shell pins (3), the step order
  (1), and the five-host updates to the hosts/notes/table/release-plan/production/syntax tests.  The bash -n syntax
  test excludes win (the steps are PowerShell; no pwsh is assumed - none is on this box).
- 7d94061e3 - the win docstring's unverifiable claim dropped (see open question 6).

Files: tools/release_gate.py, tools/test_release_gate.py, this report (force-added past the shared info/exclude
that names it - the house way).  PLAN-win-gate-host.md left uncommitted, as the house leaves plans.

## Tests run and results

- `CUDA_VISIBLE_DEVICES= python3 -m unittest tools.test_release_gate` - 82 tests OK (the 50 before - 8 of them
  updated for the fifth host; 32 new for win).  One module, one run, CPU-only, no GPU, nothing written outside temp
  dirs.
- `python3 -m py_compile tools/release_gate.py tools/test_release_gate.py` - clean.
- `python3 tools/release_gate.py win v1.3.6-rc1 --dry-run` - prints all ten steps (+ load with --load) and runs
  nothing; the header carries the PowerShell remote shell.
- NOT run (no VM access from here, and the plan says no GPU): no ssh to the VM, no PowerShell execution (no pwsh on
  this box - the generated scripts are pinned as text, and the first VM run is their execution test), no engine
  build, no check/setup/update against a real Windows install.  What the steps do on the VM is unexercised until
  the manager's first run - listed below.

## What the host checks without a GPU (the steps, in order)

1. **update** - the stock install/update: clone when missing (the README's clone line), `git fetch origin --tags`,
   `git checkout <ref>`; an existing install (.venv present) also takes the stock update (`saguaro.py --update --ref
   <ref>` - every installed config's changed engines rebuilt); a fresh clone exits 0 (the setup step sets it up,
   with the card rules faked - a fresh install's stock setup cannot do that on a cardless VM).
2. **check** - the stock PC check: `saguaro.py --check` (what START-SAGUARO.bat --check runs - the .bat itself is
   not: see below), with the .venv bootstrap and the card rules faked (below).  The check reports the GPUs (the
   stand-in's), toolkit, compiler, RAM and page file of the VM as they are.
3. **setup** - the stock setup up to the engine build: `saguaro.py --setup --model qwen4 --yes --no-start --cuda-arch
   <n>` - the card rules faked as the check step's, --cuda-arch naming the build's architectures (the tester's 3070's,
   86, by default; saguaro.py's --cuda-arch at saguaro.py:14225), and --yes taking the model download's no (the
   download question's default is no, saguaro.py:4638-4643 - the setup stops at "Nothing was downloaded" with the
   engine built, exiting 0).  The step then holds it to the build: `build\qfn\saguaro-qfn.exe` is there, the stamp
   (`build\MAYA-BUILD.json`) exists, and its `archs` carry every architecture asked for - the tester's sm_86 bug was
   an engine built for the wrong architecture, and the stamp is the build's own word on what it built for.
4. **build-log** - `maya-setup.log` (when the TUI wrote it - `--yes` does not) carries no `[X]` stop, and
   `build-engine.log` / `build-vision.log` carry no `(^| )error:|error C[0-9]|FAILED:|ninja: build stopped` line
   and no compiler warning line either (`warning C[0-9]+|warning: `, case-sensitive - MSVC's and clang's / nvcc's;
   CMake's own "Warning:" does not match).  The Windows builds have never been gated and the plan names the build
   log's warnings, so a build that warns is a FAIL here - stricter than the Linux gate's build-log (stops and errors
   only).  First-run triage is the manager's (open question 3).
5. **probe** - the engine's DLL path: `build\qfn\saguaro-qfn.exe --version` with the stamp's `lib_dirs` first on
   PATH - the rule the setup's probe runs under, in one helper.  The engine's --version exits in its option parser
   before any device call (generate.cpp:3093; the Windows CI does the same with --help, .github/workflows/windows.yml
   :87-92 - "loading the CUDA DLLs needs no driver"), so the step needs no card.  The tester's 0xC0000135 (a DLL not
   found: CUDA installed in the same session, its folder not on the console's PATH) fails this step with the code
   decoded - 0xC0000135, 0xC0000139, 0xC0000005 and 0xC0000409 are named (NTSTATUS exits come back signed; the step
   fixes the sign before comparing).
6. **update-running** - the stock update replacing a running engine.  On Windows a running engine .exe cannot be
   written over, though it can be renamed - the update's file-in-use rule (win2-update's: file_in_use is a
   write-open probe, aside_if_in_use moves the one from before aside as `<exe>.update-running`) interacts with the
   file's lock.  The gate holds the engine file with a handle that carries exactly that lock
   (`[System.IO.File]::Open(..., "Open", "Read", "ReadDelete")` - a write-open refused, a rename allowed): no
   process runs the engine - that would need a GPU, a model and a server - but what the rule interacts with is the
   file's lock, not the process.  The stamp's src is staled and every `engines\qfn\src` compilation unit touched, so
   the update must rebuild and its link must reach the held file (without the touch the checkout - already at the
   ref the setup built - gives ninja nothing to do, and the step would pass without ever touching the lock).  Then
   `saguaro.py --update --ref <ref> --config <the gate's own minimal config>` must exit 0; the aside is reported.
   The gate's config is written with `[System.IO.File]::WriteAllText` (no BOM - PowerShell 5.1's UTF8 BOM would
   choke read_json) and is minimal on purpose (`exe`, `backend`): do_update reads everything else (nvcc, archs,
   lib_dirs, host_compiler) from the stamp, which the step preserves - only `src` is staled.
7. **served-smoke, monitor, page, restart-saves, load** - the model steps: the same steps the Linux hosts run, with
   the install's own commands (`tools\qwen4\served_smoke.py`, `saguaro.py monitor --once`, `tools\page_check.py`,
   `tools\qwen4\vision_smoke.py --saves`, `tools\parity_load.py`).  Each prints its SKIP line and passes while
   nvidia-smi does not answer - the card gate runs before anything else, so a cardless VM never pays for a model
   load.  Monitor and page start the install's server with the stock start when it is not already answering (the
   started process is stopped again when the gate started it; a server that was already up is never touched), and
   page checks the browser (page_check.find_browser - tools/page_check.py:42-46 knows the Windows Chrome paths)
   before the start, as the Linux page step does.

## What the host cannot check without a GPU

- **The engine's runtime behaviour**: answers, speed, context growth, the VRAM-reserve behaviour (the tester's
  reserve bug is runtime - unverifiable without a card), any model load.  The probe proves DLL load and option
  parsing only.  Same for the arch check's runtime side: the stamp proves the build was configured for sm_86, not
  that the engine runs on it.
- **The model steps** (above) - SKIP until the VM has a GPU.
- **The hy4 engine build** (maya-hy4): the gate's setup builds the Qwen4 family's engine (saguaro-qfn) only; the
  Windows CI builds maya-hy4 separately (.github/workflows/windows.yml:82-84).  A hy4 gate step would need its own
  model choice and its card rules (its fit needs a card).
- **The picture reader's build** (vision-qfn, build-vision-qfn): a real setup builds it (model files present); the
  gate's setup stops before the download, so the reader is never built here.  build-log covers build-vision.log
  whenever a later real setup writes it.
- **--report**: on a cardless VM the report has no GPU facts and no engine log (do_report reads both,
  saguaro.py:6940+), and the plan's step list does not name it.  Add it with the model steps when the VM has a GPU.
- **--calibrate / --bench**: GPU-bound.

## Design decisions and why

- **Transport: ssh to the VM's OpenSSH server, PowerShell as the remote shell** - the gate's own ssh alias mechanism
  (ssh_run, tools/release_gate.py:899-906) reused as-is.  The plan asked to read what the win2 tasks used: they left
  no remote mechanism in the tree - the worktree, the git history and the win2-* branches carry no WinRM, OpenSSH,
  PSSession, psexec or RDP record; the 12-07/08 builds were hand runs at the VM's console.  Windows PowerShell 5.1
  (in-box on Windows 11) is what the scripts target - every construct used is 5.1-safe.
- **START-SAGUARO.bat is not run by any step**: its `if errorlevel 1 pause` (START-SAGUARO.bat:36) hangs an
  unattended run (pause waits for a keypress on the console) and masks the exit code behind that pause.  The steps
  run the bat's own python entry (`".venv\Scripts\python.exe" saguaro.py ...` - the bat's :run line, START-SAGUARO.bat
  :35) with the bat's own .venv bootstrap reimplemented faithfully: its repair of a .venv from a run that failed
  half-way (:11-13), its :findpy picks - the py launcher with the 3.10+/64-bit/venv/ensurepip probe, then python on
  PATH (the probe rejects the Microsoft Store stub), then the per-user folders (:46) - and its :venv create.  Nothing
  is pip-installed before a run: the bat pip-installs nothing either; saguaro.py installs what the run needs.
- **The card rules are faked with a stand-in nvidia-smi.exe**: the VM has no GPU passthrough, so nvidia-smi does not
  answer and the check/setup would refuse a PC with no card.  The stand-in says the tester's RTX 3070 (the row
  setup.py's gpus() parses: `0, NVIDIA GeForce RTX 3070, 8192, 8.6, 581.80, 00000000:01:00.0, Disabled` - 8 GB
  drives the small-card rules, 8.6 the arch, 581.80 is over the 580 CUDA 13 asks; the used-VRAM query answers
  `0, 0`), compiled with the .NET Framework's own csc.exe (in-box on Windows 11:
  `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`, the `Framework\` fallback) into the install's
  `scratch\gate-fake`, at the front of PATH.  Why an .exe and not a .bat shim: a bare-name spawn on Windows (setup.py
  runs `["nvidia-smi", ...]`) only ever finds .exe on PATH.  The dependency is disclosed: .NET Framework 4.x in-box -
  standard on Windows 11; the step says so and fails clearly if it is absent.
- **--cuda-arch defaults to 86** (the tester's 3070's compute capability); the knob names the build's architectures
  instead of the cards' own, and the setup step's stamp check holds the build to them.
- **update-running forces a full engine rebuild** (touch every compilation unit + stale the stamp): the slowest step
  - a full qfn build per gate run - and the price of a step that cannot pass vacuously.  Disclosed; the run-time
  estimate below carries it.
- **A ref without the file-in-use rule fails update-running**: this base (ec20e9978) and sguaro/release/1.3.5 carry
  no aside rule - win2-update adds it (file_in_use, aside_if_in_use, clear_aside; its review: MERGE-WITH-NITS over
  ec20e9978..HEAD) and is merged nowhere yet.  On such a ref the link cannot write the held file, do_update rolls
  back (engine and stamp restored) and the step fails with the update's reason - a finding the gate exists to
  surface, not a step bug.  Once win2-update is in the release line the step passes and reports the aside.
- **The model steps need a configured install on a GPU-ful VM**: the gate's setup stops before the model download on
  purpose (the plan: "--setup to the engine build"; --yes takes the download's no), so it writes no run config.  On a
  VM with a GPU the manager runs the stock setup with the download once (`saguaro.py --setup --model qwen4
  --download-model`); the steps' no-config message says exactly that.  After that the model steps run by themselves.
- **No report step for win** (the plan's list does not name it; on a cardless VM the report has no GPU facts and no
  engine log) - add it with the model steps when the VM has a GPU.
- **win joins the release arithmetic**: a release's --release refuses while any host has no recorded run - the win
  host needs a recorded run (or an --away with its reason) like every host, and the notes' check line names it
  ("mortar win11 VM (Windows source build)").

## Estimated run time

Estimates - the Windows CI's own 45-minute qfn build timeout was "a guess, never exercised" (win2-ci's report; the
runner is 4-core, the VM's core count is unknown), and no build has been timed here.  The manager's first run is the
measurement.

- **First run on a fresh VM**: clone + llama.cpp's pinned-commit zip (setup.py:30-31, resumable) 5-15 min; .venv +
  pip 2-5 min; the engine build 20-45 min; check/build-log/probe ~2 min; update-running's full rebuild 20-45 min;
  the model steps SKIP instantly.  **~50 min - 2 h.**
- **Later runs** (the install exists, the engine up to date): fetch/checkout 1-2 min; check ~1 min; setup ~2-5 min
  (its build step skips when the stamp is current); build-log/probe ~1 min; update-running's full rebuild 20-45 min.
  **~25-55 min**, dominated by update-running.

## Left for the manager (GPU / Windows items)

1. **VM prep before the first run**: the OpenSSH server feature enabled; an ssh alias `win` on the gate host
   (HostName / User / IdentityFile - the steps run as the login user; no run_as needed); the 12-07/08 prerequisites
   still installed (VS 2022 Build Tools, the CUDA toolkit, Python 3.10+, Git for Windows) - the check step is the
   stock PC check and reports any missing prerequisite.
2. **First-run build-log triage**: the warning strictness is a decision - if the current sources warn, either fix the
   warnings or relax the step (the plan names the build log's warnings; the step fails them as written).
3. **win2-update's merge**: until the file-in-use rule is in the release line, update-running fails on every ref (a
   finding); after the merge it passes.  Whether the 1.3.6 candidates carry it decides whether the step is green.
4. **GPU day** (when the VM gets GPU passthrough): configure the install once (the stock setup with the download);
   the model steps then run by themselves (SKIP -> run); add the report step (and --calibrate/--bench if wanted);
   the engine's runtime facts (answers, speed, the reserve bug's runtime side, the arch check's runtime side, the
   tester bugs' runtime verification); the hy4 engine build; the page step's browser (Chrome on the VM, or it SKIPs).
5. **The first VM run exercises what no test here can**: the generated PowerShell on a real Windows PowerShell 5.1
   (no pwsh exists on this box - the scripts are pinned as text only), the ssh transport, the stand-in nvidia-smi's
   compile, and the steps against a real Windows install.

## Open questions

1. The VM's ssh alias and account - assumed `win` in the gate host's ssh config; the manager confirms (the steps run
   as the login user).
2. Whether the 12-07/08 prerequisites are still installed on the VM - the check step will say.
3. The build-log warning baseline - fix the warnings or relax the step; the manager's call (the plan's wording
   supports failing).
4. Whether the release candidates will carry win2-update - the update-running step's pass depends on it.
5. The run-time estimates are unmeasured - the first run measures them.
6. The plan says docs/TROUBLESHOOTING.md carries the three tester bugs (probe PATH, reserve, sm_86): neither this
   tree's copy nor sguaro/release/1.3.5's does (checked both), and no win2-* branch's does either - the win docstring
   no longer claims it.  If the notes exist somewhere else, the manager may point them out; the steps themselves do
   not depend on them.