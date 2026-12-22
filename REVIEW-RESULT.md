VERDICT: MERGE-WITH-NITS

# Review - gdn-groups-keep-rows (GitHub #32: SAGUARO_BATCH_SELF_COMMIT + SAGUARO_BATCH_GDN_GROUPS together corrupt output)

Reviewed `git diff 115ebcfaac4b09a4d7fd1fe06501795a250963a0..HEAD` (2 commits: `2027682f0` the fix + test,
`7a9dd534c` the report) against PLAN-gdn-groups-keep-rows.md and REPORT-gdn-groups-keep-rows.md, plus the plan's
1.4 cherry-pick `saguaro/q1-gdn-groups-keep-rows-14` (`9f7e44ccf`, parent `766747284` = the tip of
saguaro/q1-int-14r, as the plan names). 3 files, +189/-12. Read-only review; the only file written and committed
is this one. No code edited. Base verified: `115ebcfaa` is the tip of saguaro/q1-rel-1314-base and the fix
commit's parent.

The fix is correct and plan-conformant. The bug is real and exactly as the plan and report describe: pre-fix
(`git show 115ebcfaa:engines/qfn/src/core/verify.cpp`), the grouped GDN call in a keep-rows verify window passed
`false` as the commit flag and left `GdnGroups.keep` default-null, so the kernel ran its ALL_OUT mode
(`<true,false>`, engines/qfn/src/kernels/cuda/verify_kernels.cu:1227-1228): outputs written, recurrent state
NEVER (the write-back at verify_kernels.cu:436-439 requires `!ALL_OUT`), and a keep-rows window runs no commit
graph (verify.cpp:1486) - the window's slots' GDN state stayed stale for every later window. The fix
(engines/qfn/src/core/verify.cpp:1951 `gg.keep[gg.n] = keep_rows ? one_ : nullptr;`, :1955 the commit flag
`keep_rows`) makes the grouped launch take the kernel's `<false,false>` commit mode with `n = *n_keep = 1`
(verify_kernels.cu:374), `t_out_begin 0` → `need_out` true (:388) → the row's output written (:432) AND the state
written after the token (:436-439) - the same mode, arithmetic and thread mapping as the per-slot keep-rows call
(verify.cpp:1963-1966), hence bitwise equal (the harness contract, verify_kernels.hpp:82-83). Every check the
plan names passes on both branches - re-run first-hand here, CPU only, not taken from the report. Three nits,
all report-wording or environment observations, none a code defect, none blocking; the one plan instruction that
cannot be done (read ref-issue32.md - the file is in no tree and no git history) follows the house precedent
already set on the sibling branch and is NOT FIX-FIRST (ruled below).

## Findings (by severity - all nits/observations; none is a correctness bug, none blocks the merge)

### N1 - the report's P40 repro step 1 points at the sm_75 builds; the P40 card itself needs an sm_61 build CUDA 13.1 cannot make (informational, report wording)
`REPORT-gdn-groups-keep-rows.md:117` says "Build either branch's engine (the CUDA sm_75 builds above are the
verified binaries' source)". The sm_75 builds are the plan's compile gate, and the source they verify is right -
but the reporter's P40 is Pascal (sm_61): CUDA 13.1 dropped Pascal and this tree's own `saguaro.cuda_arch_refusal`
refuses sm_61 under 13.1, so the manager's P40 run must build on its card host with the CUDA 12.x toolchain (the
sibling p40-selfcommit-eval branch documents exactly this: its review of `f583294f9` records "the sm_61 build
itself needs CUDA 12.x (13.1 dropped Pascal, the tree refuses it) - so that build, and the A/B itself, are the
manager's card-host work"). The repro's binding content - the loads (1-chat x1500, 8-chats x500), both switches,
greedy, and the comparison rule (both-switches token hashes == SELF_COMMIT-alone, the per-slot reference) at
`REPORT-gdn-groups-keep-rows.md:118-124` - is exact per the plan's parenthetical. One clarifying line in the
repro would spare the manager a wasted build; no action owed by this branch.

### N2 - the 1.3 branch's HIP tool predates the engines/qfn sweep (disclosed by the coder, compensated; not this branch's defect)
On 1.3 `tools/hip_syntax_check.py` covers `src/` only (91 files - the named command, re-run here: rc 0, "91 of 91
clean"), so it does not compile the diff's two files (both in engines/qfn). The coder compensated with a targeted
shim compile of both files under the engine's own HIP host shape (logs
`scratch/gdn-keep-rows/hip-host-verify.log` / `hip-host-batchparity.log`): verified here - 0 errors, 114
pre-existing nodiscard warnings, the second log empty (zero diagnostics). On 1.4 the tool sweeps engines/qfn
(264/264, verify.cpp included) and my re-run is rc 0 - so the changed files' HIP shape is covered by the tool on
the lineage that has it. Merging the 1.4 tool into 1.3 would close the gap (the report's open question 4) - the
manager's call, not this branch's.

### N3 - the 11 EXCLUDE_FROM_ALL CPU test binaries are missing from the default ninja pass on both branches (build-tree observation, disclosed)
The report (open question 3) records the coder's 1.3 first ctest pass as 75 passed + 11 "Not Run", built by name,
re-run 86/86. My 1.4 ctest re-run against the existing build tree (`scratch/build-cpu-14`, built post-fix) ran
all 153 in ONE pass, 0 failed - confirming the eleven binaries are present once built by name and the "Not Run"
is the ninja default-pass shape, not a tree defect. If a CI CPU lane ever wants them in one pass, the targets'
EXCLUDE_FROM_ALL is the knob (as the report says).

## ref-issue32.md (the plan's first instruction) - absent everywhere; precedent rules it not FIX-FIRST, no BLOCKED.md

The plan says "Read ref-issue32.md (the reporter's diagnosis, P40 numbers, their one-line guard)". The file is
absent: not in the worktree, and I verified independently that it is in no git history - an all-ref added-path
scan (`git log --all --diff-filter=A --name-only` for issue32/ref-issue) and a content scan
(`git log --all -S "ref-issue32"`) over all 27,452 commits find no such file ever added; the tree's only
"issue #32" hit is `docs/SETTINGS.md:2440`, QEngine's own issue #32 (unrelated). The house precedent is directly
on point: the sibling p40-selfcommit-eval review (`5094d6c21`, same absence, same repo) ruled it "a file the
coder cannot fix, not a missing plan item: the plan's prose and ref/forced-paul.out carry the loads and the
verdict rule, and the deliverable meets the binding spec. ... No BLOCKED.md (not FIX-FIRST, nothing blocked)".
Same here: the plan's own parenthetical carries the repro spec ("the reporter's 1-chat x1500 / 8 chats x500
loads, both switches, greedy") and `REPORT-gdn-groups-keep-rows.md:112-124` meets it exactly; the diagnosis was
covered by the plan's prose, the code and upstream `05cd12e7a` (verified in the object store: the same two lines
under the STRATA_* names on the rel-02261e lineage - "[Engine] batch window: STRATA_BATCH_GDN_GROUPS now also
works with STRATA_BATCH_SELF_COMMIT"); the reporter's guard is moot (the grouped kernel takes keep counts, so the
plan's fallback never fires, and the report says why at `REPORT-gdn-groups-keep-rows.md:32-39`). The coder
disclosed the absence prominently (open question 1, `REPORT-gdn-groups-keep-rows.md:136-144`). The reporter's
exact load script and pre-fix P40 numbers live in GitHub issue #32, which the manager has. NOT FIX-FIRST; no
BLOCKED.md.

## Checks re-run first-hand (all CPU only; no GPU, no engine, no test binary, no nvidia-smi; one at a time, under nice; logs under scratch/review-gdn/)

* HIP syntax check, the brief's mandatory command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`),
  on BOTH branches (checked the 1.4 branch out to run its checks, then back to saguaro/q1-gdn-groups-keep-rows):
  - 1.3: rc 0, "91 of 91 HIP compiles clean for gfx1201" - equals the report (hip-syntax-13-rerun.log).
  - 1.4: rc 0, "engines/qfn 264 of 264, ggml 56 of 56, models/ 17 of 17, runtime/ 6 of 6, scratch 6 of 6, src/
    186 of 186, tests/ 75 of 75, tools/ 2 of 2 HIP compiles clean for gfx1201" - equals the report; verify.cpp
    and batch_rows_parity.cpp are in the 264 (hip-syntax-14-rerun.log).
* CUDA sm_75 build (cmake -S engines/qfn, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc,
  -DCMAKE_CUDA_ARCHITECTURES=75, -DSAGUARO_ENABLE_CUDA=ON, -DSAGUARO_BUILD_TESTS=ON,
  -DSAGUARO_GGML_DIR=/data/llm/toolchains/llama.cpp-3cf03257; fresh build dirs under scratch/review-gdn/; ran
  under the Makefile generator with -j 32 rather than the coder's ninja - same configure flags, same results):
  - 1.3: configure rc 0; build rc 0 - 0 errors; verify.cpp's only warnings the three pre-existing unused-variable
    ones (side_proj:1440, sidem:1447, f:4189 - the report's lines; the diff touches none of that code); ZERO
    warnings in batch_rows_parity.cpp; saguaro-qfn linked at 117,011,408 bytes - byte-identical size to the
    report's; batch_rows_parity built (cuda-configure-rerun.log, cuda-build-rerun.log).
  - 1.4: configure rc 0; build rc 0 - 0 errors; the same three pre-existing verify.cpp warnings at the report's
    1.4 lines (1479/1486/4231); zero in batch_rows_parity.cpp; saguaro-qfn linked at 117,763,512 bytes - equals
    the report's; batch_rows_parity built (cuda-configure-14-rerun.log, cuda-build-14-rerun.log).
* CPU ctest (re-run against the existing post-fix build trees, scratch/build-cpu and scratch/build-cpu-14):
  - 1.3: rc 0, "100% tests passed, 0 tests failed out of 86" - equals the report (cpu-ctest-rerun.log).
  - 1.4: rc 0, "100% tests passed, 0 tests failed out of 153" in ONE pass - equals the report, and the eleven
    EXCLUDE_FROM_ALL binaries ran too (N3) (cpu-ctest-14-rerun.log).
* env_ban (1.4 only, per the plan; `python3 tools/check_env_ban.py`): rc 0, "env ban: 3127 reads, all in the
  allowlist (2276 pairs)" - equals the report; the diff adds no env read (the gdn_groups_on static at
  verify.cpp:1938-1941 is pre-existing) (env-ban-14-rerun.log).
* check_non_linux: NOT re-run here; the coder's logs verified by content (scratch/gdn-keep-rows/
  check-non-linux.log: rc 0 - 32 of 32 sources, the one documented SKIP the tool's own named skip
  (kernels/cpu/pool.cpp, Mac-approximation world), phase 2: 641 entry points declared, 564 called, all defined
  in every backend; check-non-linux-14.log: rc 0 - 35 of 35, one documented SKIP (metal/src/engine/stream.cpp),
  642 declared / 564 called, all defined). The diff introduces no new cross-platform entry point (both changed
  call sites pass existing kernel entry points), so the re-run risk this check covers is nil; disclosed rather
  than hidden.

## Correctness notes verified in the C++ (feature-OFF unchanged, kernel semantics, test fidelity)

* The bug and the fix, end to end: pre-fix the grouped call passed `false` + null keeps (verified against
  `git show 115ebcfaa:engines/qfn/src/core/verify.cpp`); post-fix (verify.cpp:1951/1955) the grouped launch takes
  the kernel's commit mode with per-group keep counts - `n = *n_keep = 1` (verify_kernels.cu:374), `t_out_begin
  0` → output AND state written (:388, :432, :436-439); the launcher's commit validation (requires non-null keep
  when commit, verify_kernels.cu:1216) is satisfied by `one_` (the device {1}, verify.cpp:1194-1195). `keep_rows`
  implies `one_row_per_slot` (verify.cpp:296-302, :1487) → every group in a keep-rows window is exactly one
  token, so n=1=ntok per group is consistent by construction.
* Per-slot parity: the per-slot keep-rows call (verify.cpp:1963-1966: n_tok=1, n_keep=one_, t_out_begin=0, no
  xq) lands on the same `<false,false>` kernel - the split (:1248), commit-split (:1267) and p40 (:1279) branches
  of the launcher all decline those arguments - so grouped and per-slot run the same arithmetic per group with
  the same per-group offsets (verify_kernels.cu:353-363): bitwise equal, the harness's contract
  (verify_kernels.hpp:82-83).
* Feature-OFF paths unchanged, by argument equivalence: keep_rows=false → `gg.keep[i]=nullptr` (the struct's
  default) and commit=false → byte-equivalent arguments to the pre-fix ALL_OUT launch; GDN_GROUPS off → the
  grouped branch (verify.cpp:1942) is unreachable; SELF_COMMIT alone → the per-slot path (verify.cpp:1957-1967)
  is code the diff does not touch. Both switches off → identical to base.
* No double state write and no overflow: a keep-rows window runs no commit graph (verify.cpp:1486), so the
  in-window write is the only one; windows with te-tb>8 fall to the per-slot loop, which already handled
  keep_rows (the bug was confined to the <=8 grouped branch); GdnGroups' arrays are [8] (verify_kernels.hpp:76-79)
  and the branch is gated te-tb<=8, so gg.n cannot overflow.
* The commit graph's grouped call (verify.cpp:4605-4625) already filled `gg.keep` and passed commit=true - the
  report's claim that the kernel "takes keep counts already" is verified, and the fix re-lands upstream 05cd12e7a
  (verified in the object store: the same two lines, STRATA_* names) against the SAGUARO_* names.
* The test really exercises the change (batch_rows_parity.cpp): the keep-window mode (:204-275) mirrors the
  engine's two calls exactly - grouped with commit=true and gg.keep[i]={1} per one-row group (:232-235, :250)
  against the per-slot call with n_keep={1}, t_out_begin=0 (:255-257) - and memcmps the state AND the row's
  output (the window's logits) (:261-269), for 1/4/8 one-row groups (:296-298). A regression to the old call
  (commit=false, null keeps) would leave the grouped state stale and fail the memcmp. NO assertion weakened: for
  the existing window/commit cases `keeps == commit` (:205), the seed gains only `+ 2*keep_window` = +0 (:212),
  and the output/state-untouched comparison conditions reduce to the originals (:264, :266) - seeds, calls and
  assertions of the five window and three commit cases are unchanged.
* Hygiene: serve/qfn_engine.py untouched (diff --name-only: REPORT + verify.cpp + batch_rows_parity.cpp - the
  generator rule not engaged); no locks, threads or stdout added (the engine change is one kernel-argument pair;
  the harness prints via the pre-existing report()); no paths outside the repo and no secrets in the diff (the
  report's toolchain paths are the plan's own); commits plain - 2027682f0, 9f7e44ccf, 7a9dd534c are single-line
  messages with no Co-Authored-By / Claude-Session / Assisted-by lines; the 1.4 cherry-pick's code diff is
  byte-identical to 1.3's (patch comparison: only pre-existing lineage context differs - routed_cudaMalloc /
  mem_route include, line offsets - and its parent is 766747284, the tip of saguaro/q1-int-14r, as the plan
  names).

## Plan conformance (every item the PLAN requires)

| # | plan item (PLAN-gdn-groups-keep-rows.md) | status |
| --- | --- | --- |
| 1 | Read ref-issue32.md (the reporter's diagnosis, P40 numbers, their one-line guard) | cannot be done - the file is in no worktree file and no git history (verified independently, see the section above); ruled NOT FIX-FIRST per the house precedent 5094d6c21 ("a file the coder cannot fix, not a missing plan item"); the plan's prose, the code and 05cd12e7a carried every decision; disclosed (REPORT open question 1); the manager's GitHub #32 thread holds the reporter's exact script |
| 2 | Fix properly: the grouped call honours keep_rows the way the per-slot call does (commit / keep counts per row), so the grouped kernel still runs in keep-rows windows; if the grouped kernel cannot take keep counts, fall back per window (the reporter's guard) and say why | done - `2027682f0`: verify.cpp:1951 (gg.keep = keep_rows ? one_ : nullptr) + :1955 (commit flag = keep_rows); the fallback never fires and the report says why (REPORT:32-39) - the kernel takes keep counts already (GdnGroups.keep, verify_kernels.hpp:77; the kernel reads n_keep = grp.keep[gi], verify_kernels.cu:362; the commit graph's call verify.cpp:4605-4625 already fills and passes it); verified correct against the kernel semantics (see above) |
| 3 | Test (CPU where the recurrence has a CPU twin, else the existing GDN parity test harness): a keep-rows window with both switches equals the per-slot path's state and logits; each switch alone unchanged | done - `2027682f0`: batch_rows_parity.cpp case 3's keep-window mode (:204-275, :296-298) - grouped commit+keep against the per-slot n_keep call, state AND logits memcmp'd, 1/4/8 one-row groups; "each switch alone unchanged" holds by argument equivalence (verified above) and the existing window/commit cases pin the grouped kernel's other two configurations, unchanged (seeds, calls, assertions); no CPU twin exists (verified: engines/qfn/src/kernels/cpu/ carries no GDN file), so per the plan the existing parity harness is used - its run is GPU, and the plan reserves card time ("No card time"), so the on-card run is the manager's (listed below) |
| 4 | Cherry-pick to 1.4: branch saguaro/q1-gdn-groups-keep-rows-14 off saguaro/q1-int-14r (766747284), same fix + test | done - `9f7e44ccf`, parent 766747284 = the tip of saguaro/q1-int-14r (verified); code diff byte-identical to 1.3's (patch comparison) |
| 5 | Checks per branch: CUDA sm_75 build, CPU ctest, HIP syntax check, check_non_linux (--ggml-dir /data/llm/toolchains/llama.cpp-3cf03257), env_ban (1.4) | done - the coder ran all of them with logs (scratch/gdn-keep-rows/, contents verified); I re-ran first-hand, CPU only: 1.3 HIP rc 0 (91/91), 1.3 CUDA build rc 0 (0 errors, the three pre-existing warnings, saguaro-qfn 117,011,408 B = the report's), 1.3 ctest 86/86; 1.4 HIP rc 0 (full sweep incl. engines/qfn), 1.4 CUDA build rc 0 (0 errors, same three warnings at the report's lines, saguaro-qfn 117,763,512 B = the report's), 1.4 ctest 153/153, 1.4 env_ban rc 0 (3127 reads); check_non_linux taken from the verified logs, not re-run (no new cross-platform entry points - disclosed above) |
| 6 | No card time (the manager runs the P40 check); GPU tests listed for the manager | done - no GPU touched by the coder or by this review; REPORT:126-132 lists batch_rows_parity on CUDA and HIP, the P40 check, and gdn_parity --selftest (optional) |
| 7 | Write the exact P40 repro for the manager in the report (the reporter's 1-chat x1500 / 8 chats x500 loads, both switches, greedy) | done - REPORT:112-124: the two loads, both switches, greedy, and the pass rule (both-switches token hashes == SELF_COMMIT-alone, the per-slot reference; GDN_GROUPS-alone == baseline); the reporter's exact script lives in GitHub #32 (item 1) - the plan's parenthetical carries the spec and the report meets it (N1: one wording note for the manager's card-host build) |
| 8 | Commits plain, no attribution lines | done - 2027682f0, 9f7e44ccf, 7a9dd534c: single-line messages, no Co-Authored-By / Claude-Session / Assisted-by; named-path adds, no git add -A; no push (the manager's job) |

No required item is missing or deferred by the coder: item 1 is impossible for anyone (the file exists nowhere)
and the house precedent rules it a non-item once the deliverable meets the binding spec, which it does. No test
changed from "answered" to "refused/fails"; no assertion weakened.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent in this worktree; tools/review_lint.py absent
- the line is included by hand per the brief, as the sibling review 5094d6c21 did under the same absence).

## GPU tests left to the manager (none run here - the cards serve other work)

* batch_rows_parity on a card, CUDA and HIP builds (ctest -R '^batch_rows_parity$' or the binary directly): the
  three new "gdn_step_norm_groups keep-window, groups of 1/1,1,1/1,1,1,1,1,1,1,1 rows" cases must report
  bitwise, and the existing window/commit cases must be unchanged - the plan's named test for the fix.
* The P40 check per REPORT:112-124 (1-chat x1500, 8-chats x500, both switches, greedy; both-switches run's
  token hashes must equal the SELF_COMMIT-alone per-slot reference's). Manager note (N1): P40 is Pascal sm_61 -
  CUDA 13.1 dropped Pascal and this tree refuses sm_61 under it, so the card-host build needs the CUDA 12.x
  toolchain (the sibling p40-selfcommit-eval branch documents the same); the sm_75 builds re-run here are the
  plan's compile gate, not P40 binaries.
* gdn_parity --selftest (optional, adjacent - the kernels it covers are unchanged; not owed by this diff).
* The reporter's exact load script and the pre-fix P40 numbers: GitHub issue #32 (the manager has it;
  ref-issue32.md exists nowhere - see above).

## Run discipline

No GPU, no engine run, no GPU test binary, no nvidia-smi; builds and CPU tests only, under nice, one at a time.
Everything inside the worktree; my logs and build trees under scratch/review-gdn/ (gitignored). Relative paths
only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; no questions asked. I checked out
saguaro/q1-gdn-groups-keep-rows-14 to re-run its named checks first-hand, then checked this branch back out
(final state: saguaro/q1-gdn-groups-keep-rows at 7a9dd534c, working tree clean). REVIEW-RESULT.md is the only
file written and committed (git add -f past the shared exclude that names it - the house way); no code edited;
no attribution lines; no git add -A; no push (the manager's job). No BLOCKED.md: the verdict is not FIX-FIRST
and nothing required of this review is blocked.