# REVIEW-RESULT - selfcommit-default-145 (base 63563bcf70..HEAD 02c73258c2, four commits)

VERDICT: FIX-FIRST

The step-1 change does not compile - verified with the branch's own CUDA build and the HIP syntax check, both
re-run here CPU-only - and the plan's required tests for the new defaults do not exist at all. Two HIGH grounds,
both coder-fixable, so no BLOCKED.md. The rest of the diff (step 2's helper, the docs, the regenerated tables) is
sound in shape; N1/N2 below are the fixes' neighbours.

## Findings

### F1 HIGH - build break: verify.cpp's forward declaration shadows Verifier; the whole TU fails (FIX-FIRST)

`engines/qfn/src/core/verify.cpp:296` adds `class Verifier;` INSIDE `namespace strata::core { namespace { ... } }`
(opened at :118/:119, closed at :532). That declares an incomplete
`strata::core::{anonymous}::Verifier` - a DIFFERENT type from the real `strata::core::Verifier`
(engines/qfn/include/saguaro_qfn/core/verify.hpp:98, already visible through the :12 include) - and anonymous-
namespace names are visible in the enclosing namespace, so every later unqualified `Verifier` in the TU becomes
ambiguous or incomplete. Measured, not argued:

- CUDA build of the plan's targets (saguaro-model + saguaro-qfn, nvcc 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DSAGUARO_QFN=ON -DSAGUARO_QFN_HOST=ON`, -j6, configured fresh at scratch/rv/build-cuda against the pinned
  ggml): `strata_engine.dir/src/core/verify.cpp.o` FAILED - 2206 error lines, the first at verify.cpp:315
  ("invalid use of incomplete type 'const class strata::core::{anonymous}::Verifier'"), then :537/:546 (pre-
  existing functions now see the anonymous type), then :606 "reference to 'Verifier' is ambiguous" and every
  member after it (`last_batch_`, `h_flag_`, ... "not declared in this scope"). Log: scratch/rv/cuda-build.log
  (:2151 FAILED, configure scratch/rv/cuda-configure.log rc 0). The ONLY failed edge of the 452-task build: the
  step-2 TUs compile clean under the same CUDA configure (qfn_draft.cpp.o, qfn_engine.cpp.o x2 targets, rc 0).
- HIP -fsyntax-only (configured once per the brief, tools/hip_syntax_check.py's own prepare + run_configure,
  rocm-7.1-syntax, gfx1201, the ggml pin; the 668-file sweep stopped at the database - integration runs it):
  verify.cpp 1/1 entries FAIL with the identical errors (scratch/rv/hip-changed.log, full stderr
  scratch/rv/hip-verify-full.log); qfn_draft.cpp 1/1 and qfn_engine.cpp 2/2 entries OK.
- The break is the branch's: the base file (git show 63563bcf70:...verify.cpp, scratch/rv/verify-base.cpp)
  compiles rc 0 with the same HIP entry's flags.
- Even without the shadowing the design cannot compile: `batch_self_commit_on` (verify.cpp:312-317) is a free
  function reading `v->g_`, `v->lb_`, `v->le_` - all private (verify.hpp:797, :750, after the single `private:`
  at :526) - and verify.hpp carries no friend declaration (grep: 0). The call sites (:1538-1539, :4724, :4801,
  :4830, :5572, :5584) all pass `this` from member functions, so the decision belongs in the class: make
  `batch_self_commit_on` a (private) member of Verifier, or pass lb_/le_/n_layers as plain values to a free
  function; the :296 forward declaration goes away either way. The intended semantics themselves are right -
  manual branch `e[0] != 0 && e[0] != '0'` is byte-equal to the old `env_on` (verify.cpp:278-281), the layout
  test `lb_ == 0 && (le_ < 0 || le_ == n_layers)` is one-card vs layer split, and every call site is post-init
  (g_ set at :913 in init, before init_slots' :4724 log and all window paths), with the nullptr/g_-null guard
  off-before-init matching the old static false.

F1 is why the plan's ctest / server-test gates could not run either: the broken TU is the engine core every
engine-linked target builds (REPORT-selfcommit-default-145.md:86-88 "Could not run" - the build fails, it does
not merely take long; and :83-85 "hipcc not available" - the syntax toolchain the harness names IS here and was
used, see above).

### F2 HIGH - the plan's required tests do not exist (FIX-FIRST)

Plan item 4: "Tests: unset / 0 / 1 on one card and on a split for both settings (qfn_spec_test or the draft test
that is there)." The diff (git diff --stat 63563bcf70..HEAD) touches NO test file: no test covers
SAGUARO_BATCH_SELF_COMMIT or SAGUARO_PIPED_MTP_MAX's default anywhere - grep of models/qfn/tests/*,
engines/qfn test sources and tools/test_* finds neither setting in a test of the default (the only hits are
config fixtures setting values, tools/test_setup_qfn.py:1759 and tests/fixtures/mem_planner/mangonel-config.json:77).
qfn_spec_test (the plan's first-named home) builds and passes here (rc 0, standalone CPU build) but pins
qfn_spec.hpp's declarations (models/qfn/tests/qfn_spec_test.cpp:1-6) - it cannot exercise either setting.
The commit 02c73258c2 "step 4-5: tests and report" adds only the report and two regenerated tables. The REPORT
admits the gates were not run (:76-88) but the tests were never written - a required item missing is FIX-FIRST
whatever the reason (brief, plan conformance). The test must cover, per the plan: unset / 0 / 1 x one card /
layer split x both settings - and with F1 open it cannot pass until the decision compiles, so fix F1 first.
No existing test flipped or weakened (no test file is touched - the brief's test-weakening ground does not arise).

### N1 MEDIUM - the start line claims the defaults even when a hand value is in force (qfn_engine.cpp:4604-4609)

The new suffix prints whenever `stages.size() <= 1`: `" (defaults: selfcommit on, MTP_MAX 4)"` - with
SAGUARO_BATCH_SELF_COMMIT=0 or SAGUARO_PIPED_MTP_MAX=8 set by hand the same line still says the defaults are in
force, and on that same line "at most %d decode (SAGUARO_PIPED_MTP_MAX)" prints the real value, so the line can
contradict itself (prints "at most 8 decode (SAGUARO_PIPED_MTP_MAX) ... (defaults: ... MTP_MAX 4)"). Plan item 3
requires the line to say "which defaults are in force" - when an env wins, the env is in force. Read the two envs
(or the decided values) and name what is actually in force; also note the selfcommit half of the claim duplicates
verify.cpp's own :4724 line (", one-row windows keep their rows"), which does reflect the real decision.

### N2 MEDIUM - the helper changes hand-set non-positive behaviour, and the new doc row says otherwise (piped_mtp_default.hpp:11-18)

`piped_mtp_max_default` maps any non-positive hand value to 2. Today (base): qfn_draft.cpp:186 did
`std::max(1, std::atoi(x))` (SAGUARO_PIPED_MTP_MAX=0 -> 1) and qfn_engine.cpp:4150 did plain `std::atoi(x)`
(0 -> 0). The plan says "4 on one card, and what it is today otherwise", and this branch's own new
docs/SETTINGS.md row says "0 and other values set by hand win" - for 0 neither the code (2) nor the old draft
behaviour (1) lets 0 win. Either keep today's clamp per site, or say in the row that a non-positive hand value
falls back to the default. Also: piped_mtp_default.hpp has no trailing newline (trivial). The one-card test
itself is consistent across both sites (qfn_draft.cpp:185 `last <= 1` with `last = st.stages.size()` at :175;
qfn_engine.cpp:4150 `stages.size() <= 1`), one helper as the plan requires, families/qfn.py SPLIT_ENV stays 4
(families/qfn.py:203, untouched) and serve/qfn_engine.py is untouched (not in the diff).

### N3 LOW - observation: "one card" is read as layer coverage, not card count

The decision (`lb_ == 0 && le_ == -1/n_layers`; `stages.size() <= 1`) resolves the split_same layout (two stages
on one card, models/qfn/qfn_engine.hpp:141) to "split" -> off / 2. That matches the plan's "off on a layer
split" wording and both new call sites are consistent, but the plan's D-069 sentence says "decided by the number
of cards" - worth a glance from the manager since the measurements (one card vs four T4s) did not cover
split_same. Not a defect against the plan's letter; no card name is read anywhere (D-069 clean).

### N4 LOW - observation: the batch notes stay silent for the now-default selfcommit windows

generate.cpp:7917-7922 and :7937-7942 gate the sm61_batch_gdn / sm61_batch_attn notes on the env being
explicitly set (`getenv(n) != nullptr && atoi(v) != 0`). With selfcommit on by default (env unset), the
kSelfCommit window counters run but the notes never print unless a hand value is set. Pre-existing code,
observability only - the decision and the counts are unaffected.

## Checks that passed (no finding)

- Feature-OFF invariance: env=0 takes the first branch of batch_self_commit_on (verify.cpp:313) - byte-equal to
  the old env_on result; unset on a layer split returns false as the old static did; the OFF paths
  (keep_rows/lone/rowwise at :1538-1540, the commit-graph skips) are the base's by construction. The only
  behaviour changes are the intended ones (unset+one-card default on / 4) plus N2's degenerate values.
  BATCH_GDN_GROUPS stays a hand-set opt-in (verify.cpp:2032-2033, untouched by the diff).
- Locks/threads/stdout: no lock introduced; batch_self_commit_on re-reads getenv per call (read-only; the only
  setenv calls in the tree are test code pinning env before engine start - same exposure class as the old static
  read); both touched fprintf sites are single calls, no interleaving change.
- Generated files: serve/env_switches.py regenerated by its generator (tools/gen_env_switch_table.py --check
  rc 0, log scratch/rv/gen_env_switches.log); config/env_reads_allow.txt via check_env_ban --write (the tool's
  own --check below rc 0; it also picks up the pre-existing tools/gate/small_ram.py pair - the whole file is
  regenerated, the prior reviews recorded that site as base debt); docs/SETTINGS.md hand-edited but
  tools/gen_settings_doc.py --check rc 0 (scratch/rv/gen_settings.log). serve/qfn_engine.py untouched.
- tools/check_env_ban.py rc 0: "3207 reads, all in the allowlist (2353 pairs)" (scratch/rv/check_env_ban.log) -
  the moved reads re-paired correctly (verify.cpp + piped_mtp_default.hpp in, the two old qfn_draft/qfn_engine
  pairs out, diff of config/env_reads_allow.txt).
- tools/names_check.py --check rc 1 with the SAME 63 problems as at base (the two prior reviews recorded 63 at
  the same base): none names a file this branch changed - the only qfn_draft.cpp hit is the pre-existing
  SAGUARO_QFN_STEP_TRACE read at :144 (scratch/rv/names_check.log). The new reads' names are already classified
  (no SAGUARO_BATCH_SELF_COMMIT / SAGUARO_PIPED_MTP_MAX / piped_mtp_default.hpp problem line). The gate is red
  for base debt, not for this branch - recorded, not a finding here.
- No paths outside the repo, no secrets, no card product name in any added code line (the 9070 XT / P40 mentions
  are measurement provenance in CHANGELOG.md / docs/SETTINGS.md, not decisions - D-069 clean).
- qfn_spec_test built standalone and run: rc 0 (scratch/rv/qfn_spec_test) - but see F2, it exercises neither setting.

## Plan conformance

| # | Plan item (PLAN-selfcommit-default-145.md) | Status |
|---|---------------------------------------------|--------|
| 1 | SAGUARO_BATCH_SELF_COMMIT default by layout in verify.cpp (unset = on one card / off split, hand 0/1 win, BATCH_GDN_GROUPS stays off) | committed b5c2f8b5ea - missing: does not compile (F1); the intended logic is right in shape, the step is not delivered working |
| 2 | SAGUARO_PIPED_MTP_MAX read through ONE helper, 4 on one card / today otherwise; SPLIT_ENV stays 4; serve loop untouched | done (4a936c8978) - with N2 (hand non-positive values changed vs today; the new doc row claims 0 wins) |
| 3 | Start line names the defaults in force; docs/SETTINGS.md rows; one CHANGELOG line under 1.4.5 | done (1fd931f862) - with N1 (the line claims the defaults even under a hand override) |
| 4 | Tests unset/0/1 x one card/split x both settings; ctest; server tests; CUDA build saguaro-model + saguaro-qfn (arch 75); HIP syntax; check_env_ban; names_check --check | missing (F2): no test code exists; ctest/server tests blocked by F1; CUDA build re-run here FAILS at F1; HIP re-run here: verify.cpp FAILS at F1, qfn_draft/qfn_engine clean; check_env_ban rc 0; names_check --check rc 1 with 63 pre-existing problems only |

Nothing was deferred by the coder with a reason the brief excuses; F1 and F2 are both coder-fixable (a member
function or plain-argument decision helper; the plan's test matrix), so no BLOCKED.md - the grounds are not a
manager action, not a missing tool (nvcc 13.1, the rocm-7.1-syntax toolchain, cmake, ninja all present and used),
not a scope decision.

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified - no plans/ dir); ref/RULES.md
(the env-read ban - check_env_ban rc 0; generated files only via their generators - both --check rc 0) and the
brief's D-069 checked instead (the decision reads layout - lb_/le_/n_layers, stages.size() - never a card's
name); tools/review_lint.py run on this file.

## Card runs owed (the manager's - none run here, per the brief)

1. After F1/F2 are fixed: the plan's measurement re-confirmed with the DEFAULTS in force (not hand-set env):
   one card 4/1 vs the old default (the +3 to +17 % from 4 chats up, level at 1-2) and the layer split MAX=4
   stays / MAX=8 loses - the plan's ref/*-run*.out figures were taken on 1.4.4 with the settings set by hand;
   the quality check (KL, 48 questions) is recorded PASSED in the plan and needs no re-run.
2. The full 668-file HIP sweep at integration (this review ran configure + the changed files' entries only, per
   the brief; the database is at scratch/rv/hip/configure).
3. ctest + the server tests once F1 is fixed (blocked here by the build break, not by choice).
4. The N3 split_same glance if the manager wants the "number of cards" wording honoured literally.

## Process

REVIEW-RESULT.md the only file written and committed (named-path git add -f, the standing pattern - the
manager's merge drops it); no code edited, nothing else committed. Every gate above re-executed here CPU-only
with no GPU of any kind: no GPU test binary, no engine run, no nvidia-smi/rocm-smi load. CUDA: fresh configure
(scratch/rv/build-cuda) + the plan's two targets, -j6, plus the three changed-TU objects built individually to
prove step 2 clean under the same configure. HIP: the tool's own prepare + run_configure once (scratch/rv/
hip_configure_only.py; the sweep stopped at the database), then -fsyntax-only through the tool's own
entry_command on only the branch's changed files (scratch/rv/hip_check_changed.py; piped_mtp_default.hpp has no
direct entry - a header, reached through qfn_draft.cpp's and qfn_engine.cpp's includes, both clean; CHANGELOG.md,
docs/SETTINGS.md, config/env_reads_allow.txt, serve/env_switches.py are not C-family - no HIP part needed, said
per the brief). Base-vs-branch proof: scratch/rv/verify-base.cpp through the same HIP entry, rc 0. Test modules
one at a time (qfn_spec_test standalone; ctest/server tests not runnable under F1). Relative paths only; no cd
out, no git stash, no pkill -f/pgrep -f; scratch/rv/ for every log; no sub-agents; no Co-Authored-By /
Claude-Session / Assisted-by lines; no git add -A; nothing pushed (the manager's job).