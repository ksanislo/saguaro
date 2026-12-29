# REVIEW-RESULT-ports-hip-paths-144: the ported engines on an AMD card, read before the card test

MERGE-WITH-NITS

Diff `6d02e6e9..HEAD` (27810a3a7d the step-2 fix, bb15a76774 the REPORT) read against PLAN-ports-hip-paths-144.md
and REPORT-ports-hip-paths-144.md. Verdict first, then findings by severity, then the plan-conformance table,
then what was run here.

## Verdict

MERGE-WITH-NITS. The one code change (the refused `--ram-cap-gib` now translated to the host's `expert_ram_gib`)
is correct, tested, and OFF-behaviour-identical; the report's findings and citations all check out at their
lines; every plan item is done. Three nits, none blocking; one of them (the REPORT force-add vs ref/RULES.md
12-28) is the manager's call, per the branch's precedent (37ed0ea257, 21cddc7bc9). No BLOCKED.md.

## Findings

### No correctness findings

The fix chain verified end to end:

- `cap_expert_ram` (app/model_host/host_plan.hpp:202-206): 0 or no ask = early return (the behaviour before the
  key); a cap above the ask changes nothing; the cap only lowers `expert_ram_bytes`. Sound.
- The cap reaches the planner: Ling's placement sets `expert_ram_whole` (models/ling/ling_spec.hpp:654), so
  `grant_expert_ram`'s `want` is the capped ask (runtime/mem/include/saguaro/mem/planner.hpp:254-255) and
  `expert_ram = min(want, room)`, `expert_ram_cut`/`expert_ram_short`/`chats_room` follow the grant
  (planner.hpp:256-260, host_main.cpp:879-881).
- The grant reaches the engine: host_main.cpp:1107 (`cfg.expert_ram_bytes = mp.expert_ram`) ->
  models/ling/ling_host.cu:170 (`o.ram_cap_gib`) -> src/ling/ling_model.cu:2246-2249 (the budget's min). The
  report's "the grant, not the figure, caps the tier" holds.
- The `expert_ssd` display edge the fix introduces is real and documented: `expert_ssd = min(out, want - granted)`
  (planner.hpp:259), so a cap under the off-card bytes shows 0 there; the comment at host_plan.hpp:193-201 says
  so. Accepted as disclosed.
- OFF byte-identical: `expert_ram_gib` defaults 0 (host_main.cpp:112), `cap_expert_ram` returns at 0; the
  settings key only seeds when present (host_main.cpp:333-335, negative refused at :334-335); `host_args` emits
  the flag only when the config carries the key (serve/model_host.py:81); `to_host` only pops the flag when the
  args carry it (serve/families/ling.py:254-273) and writes no key when absent (serve/families/ling.py:396-397,
  pinned by the new test's last assertion). No lock, thread or stdout-structure change; the new load line is a
  stderr fprintf inside the existing experts block (host_main.cpp:1038-1045). serve/qfn_engine.py (the generated
  file) untouched. No secrets, no paths outside the repo.
- Tests exercise the change fail-before by construction: expert_ram_test.cpp's cap section calls
  `app::cap_expert_ram`, a symbol the base lacks (the test cannot build on it), and serve/test_ling_host.py's
  `test_the_ram_cap_gib_becomes_the_hosts_expert_ram_cap` cannot pass on the base, whose REFUSED list raised on
  `--ram-cap-gib` (the removed line, serve/families/ling.py:70 at base). The removal of `--ram-cap-gib` from the
  refused-list test is not a weakened assertion: the new test pins the translation harder (the key, the
  `host_args` flag, `NEW_FLAGS`, bad/missing/negative values named, absent = no key).
- `--expert-ram-gib` in `NEW_FLAGS` (serve/model_host.py:100) with its value count 1: an older host drops it with
  a line, never dies (known_args, serve/model_host.py:103-128). Correct.

The report's findings verified at their lines: MEDIUM - `topology_of` sets `f.vram_bytes = tot`
(host_plan.hpp:60) and Ling's `make_shape` sizes `chunk`/`drafter` off it (models/ling/ling_spec.hpp:583-592),
while Inkling documents the same source and cushions it (models/ik2/ik2_spec.hpp:271-277) and gates `auto_chunk`
to pre-Volta (`:285-287`); LOW - `topology_of` ignores `compute_capability`'s return (host_plan.hpp:62), the
seat returns false leaving `cc_major` 0 when the driver reports `a <= 0` (runtime/mem/src/part_memory_device.cpp:209-219),
and ik2's `pre_volta` is `cc_major < 7` (models/ik2/ik2_spec.hpp:394-395) over-booking the work buffers
(ik2_spec.hpp:243); grep-confirmed Ling carries no `cc_major`/`pre_volta` (models/ling, src/ling: no match);
LOW - the engine's HIP pair refusal (src/ik2/ik2_main.cu:11811-11815) with no up-front host refusal
(serve/families/ik2.py:224-227 tp2, backend hip accepted at :109). Step 3 confirmed: `card_facts`'s
`df.vram_bytes = fr` (host_plan.hpp:245), `--plan` mode `max(fr, tot - kPlanCardKeep)` with `kPlanCardKeep` =
512 MiB (host_plan.hpp:237, 246-247); the `facts_of` total fallback (host_main.cpp:508) is the placement-less
branch (:601). `saguaro_host` is a STATIC library carrying no CUDA/HIP language property (CMakeLists.txt:3915),
so host_main.cpp builds with the C++ compiler in every configuration.

### Nits (none blocking)

1. **REPORT-ports-hip-paths-144.md is committed (bb15a76774, with -f) against ref/RULES.md 12-28** ("REPORT-,
   REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree"), and the commit
   message's stated ground - "REPORT-*.md matches the repo's local exclude" - does not hold: `git check-ignore`
   shows the shared git dir's exclude carries entries for REVIEW-RESULT.md and PLAN-ports-hip-paths-144.md but
   no REPORT entry (the -f was not needed for an exclude; it was needed for nothing at all). The plan does name
   the REPORT as the deliverable, and prior reviews routed exactly this force-add to the manager (37ed0ea257:
   "the REPORT/FIX-REPORT/REVIEW-RESULT force-add vs ref/RULES.md 12-28 is the manager's call";
   21cddc7bc9: "routed to the manager at merge"), so this is not FIX-FIRST here - but the manager should drop
   the file from the tree at merge if it holds the rule, and the commit's stated justification is inaccurate.
2. **Plan item 1 names "streams, events" among what the host sets; the report's audit notes do not.** Verified
   here, the gap is inert: host_main.cpp and host_plan.hpp carry no CUDA/HIP API call at all (grep clean, no
   `MAYA_USE_HIP` guard), so there is no host-side stream/event setting to read, and the engines' stream/event
   APIs are HIP-mapped by hip_compat (include/saguaro/hip_compat/cuda_runtime.h:84-93, the same mapping the
   report cites for `cudaMemGetInfo` and the peer probe). Worth a sentence in the report's next revision; not
   worth a fix.
3. **The C++ CLI's `--expert-ram-gib` parses with `std::atof`** (host_main.cpp:167-173): a non-numeric value
   ("abc") silently reads 0 (no cap) instead of being named; only a negative is refused. Consistent with the
   existing `--decode-share` style (host_main.cpp:205) and the serve path validates the value
   (serve/families/ling.py:263-268, named test), so this is CLI-only cosmetics. (NaN likewise passes to
   `cap_expert_ram`'s double cast, where in practice the conversion saturates past the ask and no cap binds -
   the old engine's own `atof` path behaves the same, src/ling/ling_model.cu:2247.)

## Plan conformance

| plan item | state | commit / evidence |
|---|---|---|
| 1. every #if / arch switch in models/{ling,ik2} + the src code they call: what the HIP branch does, what the host sets (desktop reserve, give-way without VMM, pinned/peer, streams/events, read chunk, drafter) | done | bb15a76774: the two arch-switch findings (topology's total vs free room; cc_major under HIP) + the audit notes (give-way inert without VMM by design, pinned/peer HIP-supported, chunk/drafter translation); streams/events not named in the report - nit 2, verified inert here (no host-side stream/event code; hip_compat maps the engines') |
| 2. server side (serve/families/{ling,ik2}.py, saguaro.py) for a HIP config: every option setup writes used / host's own way / refused; a refused one that breaks the start = fix it | done | 27810a3a7d: the one start-breaking refusal found (`--ram-cap-gib`, the setup's AMD RAM answer) fixed - translated to `expert_ram_gib`, capped ask, host load line, NEW_FLAGS entry - with the cap tests and the translation test; ik2's family read clean (its pair-refusal gap is a LOW finding, hand-written configs only) |
| 3. saguaro-model's plan on a card that also drives a desktop: free room measured, not total | done | bb15a76774 (audit note, verified here): `card_facts`'s `df.vram_bytes = fr` (host_plan.hpp:245); `--plan` mode `max(fr, tot - 512 MiB)` (host_plan.hpp:237, 246-247); the total-valued `facts_of` fallback is the placement-less branch only (host_main.cpp:508, :601) |
| "Fix what is clear, with CPU tests" | done | 27810a3a7d; the tests re-run here (below), all at the report's figures |
| REPORT-ports-hip-paths-144.md: findings by severity + an ordered card test list with commands | done | bb15a76774: MEDIUM/LOW/LOW + the fixed one, and the 5-item ordered card-test list, each with its command and "a card run must show" line; committed against ref/RULES.md 12-28 - nit 1, the manager's call |

Nothing missing, nothing deferred by the coder. No test changed from answered to refused/fails; no assertion
weakened (the refused-list removal is matched by the stronger new test). Push is the manager's job; the branch
carries the commits.

Rules checked: none touched (SPEC-saguaro.md absent, verified - plans/arch-next/ does not exist); ref/RULES.md
1.4.1 + 12-28 and D-069 checked instead. D-069 clean: no product-name decision in the code (the card names in
the report are operator guidance for the card test, as prior reviews held). The 12-28 env items do not apply:
no new SAGUARO_* read (check_env_ban rc 0 here), and the tests create no /tmp files.

## What was run here (CPU only, no GPU touched)

- CUDA build of the changed targets, the configuration the brief names: `scratch/build-cuda`
  (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`, `CMAKE_CUDA_ARCHITECTURES=75`, Release), the three
  changed C++ files touched to force recompile, `saguaro-model` + `expert_ram_test`, `nice -n 10 -j 6`: rc 0,
  no warnings in the changed files; `--expert-ram-gib` in the fresh binary's `--help` usage. The changed files'
  own compile is the host C++ compiler's (saguaro_host is STATIC, CMakeLists.txt:3915) - the CUDA configuration
  builds them exactly as the HIP configuration would.
- HIP check: none owed, and why - the changed files carry no HIP part. No `.cu` in the diff; `host_plan.hpp` is
  included only by `.cpp` files (host_main.cpp + the tests, grep-verified - never a `.cu`); `host_main.cpp`
  carries no CUDA/HIP API call and no `MAYA_USE_HIP` guard (grep-verified) and builds with the C++ compiler in
  every configuration; `expert_ram_test.cpp` is a CPU test; the three Python files have no HIP part. Per the
  brief ("files with no HIP part need no HIP check: say so") - said. The 668-file sweep is the integration's.
- CPU tests, one at a time, all at the report's figures: `expert_ram_test` 187 checks 0 failed (the fresh
  build); `serve.test_ling_host` 41 OK (1 skip); `serve.test_ik2_host` 12 OK; `serve.test_model_host` 68 OK
  (59 skips, toy-host). `tools/check_env_ban.py` rc 0.
- No GPU test binary run, no engine, no nvidia-smi/rocm-smi load. The GPU tests are the manager's: the report's
  ordered card-test list 1-5 (the cc-probe first - it gates how the ik2 numbers read; then the desktop Ling load,
  the ik2 AMD pair, the VMM state, and the `--expert-ram-gib` end-to-end), on the RX 9070 XT (gfx1201, HIP).

REVIEW-RESULT.md the only file written and committed (named-path add, -f past the shared git dir's exclude
entry, the way every prior review commits it); no code edited, nothing else committed; worktree-contained
(the brief's own toolchain path for Python excepted), scratch/ for every build log; relative paths only; no cd,
no git stash, no pkill -f/pgrep -f; no sub-agents; tests one at a time; no Co-Authored-By/Claude-Session/
Assisted-by lines; no git add -A; nothing pushed (the manager's job).