# REVIEW-RESULT.md - review of ec20e9978..HEAD (win-gate-host) against PLAN/REPORT-win-gate-host.md

MERGE-WITH-NITS

The diff (tools/release_gate.py +493/-3, tools/test_release_gate.py +292/-13, REPORT-win-gate-host.md new) is a
clean fifth host: every changed line is win-only or docstring, the tests pin the generated commands as text and
pass (82 OK, re-run here), and the report is candid about what is unexercised. One item (1 below) could make the
update-running step fail on every VM run once win2-update lands - unverifiable on this box (no pwsh), but worth
fixing or at least adding to the manager's first-run list. The rest are nits.

## What was checked

- **Feature OFF = byte-identical**: the only deletions in tools/release_gate.py are three docstring lines; the win
  branches (`steps_for` tools/release_gate.py:123-125, `remote_shell` tools/release_gate.py:890-893) return before
  any shared code, and every other host's step generation is untouched. The one intentional behaviour change beyond
  the new host: `win` joins HOSTS (tools/release_gate.py:114-115), so the --release arithmetic and the table now
  count five hosts - disclosed in the report ("win joins the release arithmetic") and covered by the updated tests.
- **Locks/threads/interleaving**: none added. Steps run sequentially over ssh (run_host, tools/release_gate.py:913);
  each is its own PowerShell session, so the fake-nvidia-smi PATH prepend (check/setup only) never leaks into the
  model steps' real card gate - correct.
- **Generated files**: serve/qfn_engine.py and everything under tools/saguaro/ are untouched by the diff.
- **Paths/secrets**: nothing local outside the repo; the scripts name only the VM's paths (the feature's point) and
  the pre-existing public REPO_URL (tools/release_gate.py:96). No secrets.
- **Tests really exercise the change**: 32 new text-pin tests per step plus dry-run/main tests (tools/
  test_release_gate.py:287-517, 715-724). Re-ran `CUDA_VISIBLE_DEVICES= python -m unittest tools.test_release_gate`
  (the plan's module, CPU-only): 82 tests OK, matching the report. No GPU, nothing run outside temp dirs.
- **Report claims spot-checked** (all hold): stamp at build/MAYA-BUILD.json (saguaro.py:129) with `archs`/`lib_dirs`
  (saguaro.py:3197-3201); engine `--version` exits before any device call
  (engines/qfn/src/program/generate.cpp:3091-3095); the download question's default is no under --yes
  (saguaro.py:4638-4643); cuda_lib_dirs returns the Windows DLL bin folders (saguaro.py:2172-2179) so the probe's
  PATH rule is right; the stand-in's line matches setup.py's gpus() parse (setup.py:538-556: 7 fields, display
  popped, arch "86", 8 GB) and the `0, 0` answer matches saguaro.py:5827's memory.used query; qfn_exe() is
  build/qfn/saguaro-qfn.exe (saguaro.py:930-933); page_check.find_browser exists (tools/page_check.py:64, Windows
  Chrome paths at :42-46); the `.update-running` aside rule is indeed absent from this tree (win2-update unmerged -
  the step's fail-on-this-base behaviour is disclosed and correct).

## Findings

### 1. update-running's stamp rewrite may not survive the PowerShell round-trip (verify on the first VM run, or fix)

tools/release_gate.py:663-664: the step reads the stamp with `ConvertFrom-Json` and writes it back with
`ConvertTo-Json -Depth 6` after staling only `src`. With the default `--cuda-arch 86` the stamp's `archs` is the
single-element list `[86]` (and `gpu_ids` `[0]`, `targets` `["saguaro-qfn"]`, possibly a one-entry `lib_dirs`);
if Windows PowerShell 5.1's JSON cmdlets unwrap single-element arrays anywhere in that round-trip (a known hazard
of that cmdlet generation, and the report itself notes 5.1 quirks elsewhere - the UTF8 BOM at
tools/release_gate.py:661), the written-back stamp carries scalars, and refresh_engine then hands an int to
compile_engine (saguaro.py:3723, `compile_engine(meta["archs"], ...)`), failing the update with "the update hit a
bug" on every run - even after win2-update merges. The failure is loud, not silent, and no test here can execute
PowerShell (no pwsh on this box - disclosed). Cheaper fix than relying on the cmdlets' fidelity: replace just the
`src` value in the raw stamp text (the stamp is written with `json.dumps(..., indent=1)`, saguaro.py:3201, so a
one-field textual substitution is safe), leaving every other field byte-identical. At minimum, add this to the
manager's first-VM-run checklist (REPORT's item 5).

### 2. Nits

- tools/release_gate.py:278 - `git checkout $env:GATE_REF`: a ref beginning with `-` would be parsed as a git
  option (`git checkout -- <ref>` would be safer), and after `git fetch origin --tags` the step does not move a
  local branch to origin - the later `--update`'s own checkout_ref likely covers it, but check/setup build
  whatever the checkout holds.
- tools/release_gate.py:446-460 - the server wait loop: `waits = start_timeout // 2` iterations, each costing up
  to 5 s (curl --max-time 5) plus a 2 s sleep, so the real worst-case wait is ~3.5x a.start_timeout while the
  failure message says "did not come up in {a.start_timeout} s". Cosmetic.
- tools/release_gate.py:377-381 - the card gate's `& nvidia-smi ...` has no timeout; a hung nvidia-smi stalls the
  step (ssh carries no server-side timeout). Minor.
- tools/release_gate.py:389 - the explicit-config message interpolates `{a.config}` into a double-quoted PowerShell
  string unescaped (every other interpolation goes through _psq); a path containing `"` or `$` would break the
  script. Low - the manager types the path.

## Not run here (GPU / VM - for the manager, as the report lists)

No ssh to the VM, no PowerShell execution (no pwsh on this box), no engine build, no check/setup/probe/
update-running against a real Windows install, no model steps. The first VM run is the execution test of the
generated scripts - with finding 1's stamp round-trip added to its checklist.