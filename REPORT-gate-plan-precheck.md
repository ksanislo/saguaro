# REPORT-gate-plan-precheck - the pre-tag plan check (gate-plan-precheck, Ken 12-19's plan)

Branch saguaro/q1-gate-plan-precheck on the plan's base rel-140b9 = v1.4.0-beta.9 (ba4dc3f9b). Three
steps, two commits (4ec4a2875 step 1, 2948e9304 step 2) plus this report. No GPU was run: no CUDA/HIP
test binary, no engine probe, no nvidia-smi - the build and the card-side checks are the manager's
(below).

## What changed

### Step 1 - the engine's recorded facts (commit 4ec4a2875)

`saguaro-qfn --plan --settings-file <config> --json --facts <facts.json>` now answers from recorded
device + host facts instead of probing the cards, and `saguaro-qfn --dump-facts` writes that same JSON
from the real probe on a host that has cards.

- engines/qfn/include/strata/core/recorded_facts.hpp (new): the record's shape and its JSON - pure
  header, no GPU. One card line carries the planner's two figures (vram_bytes, numa_node) beside the
  driver's own (usable_bytes, arch); the host carries MemTotal AND MemAvailable, the cgroup limit, the
  per-node shares, the TTM limit and its margin, and the Metal block when the host is unified. The
  reader takes the keys it needs and ignores the others (the file crosses engine versions: the installed
  engine dumps it, the candidate reads it), and refuses what the planner's fixture parser refuses (no
  device and no metal block, no MemTotal, node shares past the total, a card past the node list).
- engines/qfn/src/program/generate.cpp: `--facts PATH` (the --plan facts branch reads the file instead
  of probing - the "no GPU is visible" path's alternative source) and `--dump-facts` (probe, print,
  exit; 2 when no facts can be read). --facts without --plan is refused (a load probes its own machine,
  always - a stale file must not steer the gate at load, PLAT-5). The dump fills the record through the
  SAME probes --plan runs (probe_card_facts / probe_host_facts / probe_metal_facts), so the recorded
  figures are the probed ones exactly; the driver's extra figures (usable bytes, arch, MemAvailable) are
  best-effort for the record. Help text with both flags.
- engines/qfn/tests/core/recorded_facts_test.cpp (new) + engines/qfn/CMakeLists.txt (registered beside
  settings_file_test): the plan's test on a CPU - "the planner with a facts file equals the probed
  answer". The probe itself needs a CUDA context (the manager's card host), so the test pins the pure
  half: the file round-trips every figure, and the planner over the file's facts answers byte-for-byte
  (to_json AND to_string) what it answers over the same facts built by hand - on the production
  fixtures' numbers (mangonel's 4x T4 at its production 16 x 1M and at 4M - over-allocated, every card
  ok, D-041's shape; Paul's 2 x 512K valid; the Mac's unified pool), plus the reader's refusals and the
  unknown-keys rule.

### Step 2 - the tool (commit 2948e9304)

- tools/gate_plan_precheck.py (new): `python3 tools/gate_plan_precheck.py <candidate engine>` - for
  each host (mangonel local; mortar, paul, mac over ssh, read-only; --hosts overrides), read the stock
  install's production configs (config_names' rules: the sidecars and the non-configs out) and the
  host's facts (the host's own installed engine's --dump-facts when it has one, else a probe on the
  host: nvidia-smi / the AMD cards' sysfs, sysctl, /proc/meminfo, the NUMA node meminfo, the TTM
  pages_limit), then run the candidate's planner LOCALLY on each: `--plan --settings-file <config>
  --json --facts <facts>`. One line per config with the numbers - valid / over-allocated (warns, the
  update goes on, D-041) / invalid (the update would stop). Exit 1 if any config would stop an update,
  2 if any host or config could not be checked, 0 otherwise. It never loads a model and never touches a
  GPU process (the collector is driver queries and file reads; the candidate's run is CPU-only with
  --facts). The collector half (`--collect`) is this same file, stdlib-only: mangonel runs it locally,
  the others as `ssh <host> python3 - --collect` with the file's own text on stdin. Work files (the
  configs and facts the candidate reads) go under scratch/gate-plan-precheck/<host>/.
- tools/test_gate_plan_precheck.py (new): the plan's tool test - the three verdict lines from fixture
  verdicts (the over-allocated one is the beta.8 gate's case, tools/test_update_check.py's D-041
  fixture), classify's D-041 rule, the verdict parse, the plan command, the collector on a fake install
  (a stub engine's --dump-facts; the sidecars, the non-config and the shadowed old name out), the probe
  fallback (a PATH without nvidia-smi - no GPU query) and the end-to-end run's lines and exit codes.

## Tests run and their results (all CPU; this agent ran none of the card checks)

- engines/qfn recorded_facts_test: standalone cmake of engines/qfn (no nvcc needed - the CPU targets),
  54 checks ok; with ctest: recorded_facts_test, load_plan_test, settings_file_test 3/3 passed.
- tools/test_gate_plan_precheck.py: 13 tests ok (on the .venv python, /opt/llm/saguaro/.venv/bin/python).
- The tools suite (tools/run_tests.py, .venv python): 3771 tests, 3 failures - ALL pre-existing, none
  touched by this branch: test_rename_upstream's two RealTree checks (37 files tree-wide would change
  under the rename; none of this branch's files are among them) and test_repo_tidy's
  test_no_task_files_tracked (24 REPORT-*.md files tracked at the base commit ba4dc3f9b already - the
  task branches' own reports; this report needs `git add -f` for the same reason). The new test module
  ran inside the suite and passed.
- The tool end-to-end on this host's production config (tests/fixtures/live_configs/
  mangonel-qwen4-1m-x16.json - the manager's copy of the live box's config), with a CPU stand-in for
  the candidate (scratch/demo_planner: the REAL planner + the REAL recorded-facts reader, the demand of
  tests/fixtures/mem_planner/mangonel.txt - the engine build that reads the pack and the GGUF is the
  manager's; no nvcc here). Output:

      mangonel/saguaro-qwen4-35b-a3b-ud-q4_k_xl.json: valid - guaranteed 16 x 1048576
      mangonel/saguaro-qwen4-4m-whatif.json: over-allocated - configured 16 x 4194304, guaranteed 16 x 1228317, short 545.47 GiB (pinned total), 272.74 GiB node 0, 272.74 GiB node 1, 545.47 GiB host - the update goes on with the warning (D-041)
      # 2 config(s) on 1 host(s): 1 valid, 1 over-allocated, 0 invalid, 0 unchecked

  (the 4M line is a what-if - the same config's context raised; mangonel's production 16 x 1M is VALID
  on the current planner's fixture figures - the beta.8 stop was the planner's state then. The invalid
  line's shape, from the test's fixture verdict: `paul/saguaro-qwen4.json: invalid - short 1.00 GiB
  (device 0) - the update would stop`.)

## The command the manager runs before each tag

From the candidate's checkout (the beta install's), on mangonel, after the CUDA build:

    /opt/llm/saguaro/.venv/bin/python tools/gate_plan_precheck.py /opt/llm/saguaro-beta/build/qfn/saguaro-qfn

(Any candidate engine path works; --install names another production install, --hosts another host
list, --timeout the per-host/per-config seconds - default 300.) Exit 1 = an update would STOP on a
config above: fix it before the tag. Exit 2 = something went unchecked (an unreachable host, a config
the candidate could not read - a remote host's model files are read from the paths its config names and
may not resolve on mangonel; the update goes on as before on those, but the precheck did not clear
them). Exit 0 = every config answered, none would stop.

The facts-parity check on a card host (the plan's test 1, the half that needs the driver - the probe
creates a CUDA context, so it is the manager's, not this agent's):

    <candidate> --dump-facts > scratch/facts.json
    <candidate> --plan --settings-file <config> --json        > scratch/probed.json
    <candidate> --plan --settings-file <config> --json --facts scratch/facts.json > scratch/recorded.json
    diff scratch/probed.json scratch/recorded.json   # identical: the recorded facts answer what the probe answers

## Card checks owed (the manager's - this agent ran no GPU)

- The CUDA sm_75 build of saguaro-qfn (no nvcc on this agent's PATH): the step-1 changes are in
  engines/qfn/src/program/generate.cpp and the new header; the build pins them.
- The HIP syntax check (tools/hip_syntax_check.py --rocm ...): no ROCm here. Note it scans the legacy
  src/*.cu tree, which this branch does not touch; the engines/qfn side of a HIP build is covered by
  the build itself (mortar's), not by that check.
- The facts-parity run above on mangonel (and, when convenient, --dump-facts on mortar/paul/mac: the
  installed engines do not carry --dump-facts until the next release ships, so the first precheck runs
  fall back to the tool's own probe - by design, and noted per host in the output).
- The precheck's real run on the production install (above) - the demo here stands in for the engine.

## Open questions

- The plan names the hosts "mangonel local; mortar, paulish, mac via ssh"; the tree's own tools
  (release_gate.py, p3_exit.py) ssh to Paul's box as "paul". The tool defaults to ("mangonel",
  "mortar", "paul", "mac") - if the ssh alias really is "paulish", pass --hosts
  mangonel,mortar,paulish,mac (or say so and the default changes).
- A remote host's config answers only where its model and pack paths resolve on the host running the
  tool (the candidate reads the GGUF header and the pack manifest from them). If /opt/llm/models is not
  shared to mangonel, those configs print "cannot answer" (unchecked, exit 2) - the precheck would then
  want a run per host, or the paths' sharing confirmed.
- The precheck's exit 2 (something unchecked) is this branch's addition: the plan defines exit 1 (a
  stop) only. An unchecked host is loud but never red - the update goes on as before on a config the
  candidate could not read (saguaro.py's do_update: no verdict, the update goes on).
- The recorded facts' extra figures (usable bytes, arch, MemAvailable) are the record only - the
  planner reads none of them. If the manager wants the probe's MemAvailable to bind a verdict, that is
  a planner change (P2's arithmetic), not a precheck one.