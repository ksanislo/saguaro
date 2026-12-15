# REPORT-sm61-grp-default - SAGUARO_SM61_EXPERT_GRP is the P40 (sm_61) default

Task: PLAN-sm61-grp-default.md. Base: `int-1310d` (aaf9e5805a). Ken's call (12-15): the #16 grouped dp4a expert
kernel becomes the default on sm_61 (Q4_K / Q5_K / Q6_K / Q8_0). One commit (b9882638db) plus this report. CPU
tests only - no GPU of any kind was touched (no CUDA/HIP test binary, no engine, no nvidia-smi); the two test
binaries below are plain host C++ built off-card.

## 1. What changed

`SAGUARO_SM61_EXPERT_GRP` joins the sm_61 per-arch defaults table - the `mj == 6 && mn == 1` entry of
`nv_default_env()` in `engines/qfn/src/core/nv_defaults.cpp`, the one `arch-sm61-decode` filled - as
`{"SAGUARO_SM61_EXPERT_GRP", "1"}`. The kernel's read site is untouched: `sm61_expert_grp_on()`
(`sm61_expert_grp.cuh:179-187`) reads the env once per process, and `apply_nv_defaults()` runs at start
(`engines/qfn/src/program/generate.cpp:3895`) before the first kernel call, so the table's `setenv` lands before
the read. `apply_nv_defaults()` skips any switch the user already set (`nv_defaults.cpp:108`), so
`SAGUARO_SM61_EXPERT_GRP=0` still turns it off and `SAGUARO_SM61_DEFAULTS=0` still turns the whole table off.

The row's evidence, as the plan names it: P40 decode +4-5 % (UD-Q4_K_XL), and the GPU parity test's PASS at
per-case relative L1 ~1e-7 - the summation order only. `ref/REPORT-sm61-grp-kl-gap.md`'s CPU reference puts every
type's grp-vs-default relative L1 at ~1e-7 with no type standing out, and rules out every other candidate
difference (§4); the card's KL 0.0515 is that ~1e-7 re-ordering amplified by the fused call's q8_1 requantisation
and the 41-layer tail, not a second computational difference. Ken's point, carried into the row and the table
comment: the KL against the old kernel is not the right bar for a rounding-order change - the comparison is against
the BF16 model. The table's own admission rule (`nv_defaults.cpp:70-74`) already admits a member whose output stays
within the rounding spread, so the row is consistent with the table as written.

## 2. Files (commit b9882638db)

| file | change |
|---|---|
| `engines/qfn/src/core/nv_defaults.cpp` | the sm_61 table gains `{"SAGUARO_SM61_EXPERT_GRP", "1"}` with the row's evidence in the comment |
| `engines/qfn/src/core/nv_defaults_test.cpp` | the sm_61 size checks 5 -> 6 (two places), a new `has()` check for the member, the header and sm_61 comments follow |
| `engines/qfn/src/kernels/arch_kernel_map_test.cpp` | the sm_61 size check 5 -> 6 and its message |
| `engines/qfn/src/kernels/cuda/sm61_expert_grp.cuh` | the header comment's "(off by default)" -> on by default on sm_61 since 1.3.10 (comment only) |
| `docs/SETTINGS.md` | the row's default cell -> "on on sm_61 (1.3.10; ...)", a sentence giving the row's go and the KL-vs-old-kernel point, and "`0` or unset keeps the current kernels" corrected to "`0` keeps ...; unset takes the table's default" |
| `CHANGELOG.md` | one line under 1.3.10 (unreleased), measured claims only |
| `NOTICE.md` | the credit paragraph's two "default off" statements follow (re-wrapped) |

Untouched, deliberately: `serve/env_switches.py` and `serve/qfn_engine.py` (the switch is already in the generated
name-only table; `serve/qfn_engine.py` is never hand-edited anyway), `tools/test_repeatable_switches.py` and
`bench/card-1310/ports.py` (name-only lists), `engines/qfn/CMakeLists.txt` (the parity fixtures set the env per arm),
`tools/card_tests/p40_sweep.sh` (its `TABLE=0` default sets `SAGUARO_SM61_DEFAULTS=0`, so its arms never see the new
member - `p40_sweep.sh:1198`).

## 3. Tests run and their results (CPU only)

The plan names no test module; the two that pin the table are the ones the change touches, run one at a time, built
with the project's `-std=c++20 -Wall -Wextra -Werror` (no GPU, no nvcc):

- `nv_defaults_test` (`engines/qfn/src/core/nv_defaults_test.cpp` + `nv_defaults.cpp`, built to
  `scratch/nv_defaults_test`): **OK**. The sm_61 table is 6 members, `SAGUARO_SM61_EXPERT_GRP=1` is in it, and
  `SAGUARO_SM61_DEFAULTS=0` still empties it while leaving sm_60's table alone.
- `arch_kernel_map_test` (`engines/qfn/src/kernels/arch_kernel_map_test.cpp` + `nv_defaults.cpp`, built to
  `scratch/arch_kernel_map_test`): **OK**. Its sm_61 row prints the six members
  (`SAGUARO_PATTN_SM60=1 SAGUARO_DENSE_F32=1 SAGUARO_KQ_SPLIT=1 SAGUARO_EXPERT_V2K=1 SAGUARO_SM75_Q8ROWS1=1
  SAGUARO_SM61_EXPERT_GRP=1`), and every other arch's table is unchanged.

No full engine build was run (the only CUDA-source change is a comment in `sm61_expert_grp.cuh`; the two host test
binaries compile `nv_defaults.cpp` under `-Werror`). No GPU test was run here - see §5.

## 4. GPU owed to the manager (none run here)

1. **The default flip on a real P40.** Run the engine on the P40 with no env set and confirm (a) the start-up line
   lists `SM61_EXPERT_GRP` among the table's members, (b) the kernel's `saguaro sm61-expert-grp:` line appears (the
   switch is actually taking effect on the covered shapes), and (c) the decode +4-5 % reproduces against
   `SAGUARO_SM61_EXPERT_GRP=0` (the plan's evidence line; the reporter's +15..+24 % stays "the reporter's numbers
   until our P40 re-measurement").
2. **The accuracy gate Ken named** - the KL / checkable-question set against the BF16 model, not against the old
   kernel. The old kernel's KL (ref/kl-compare.txt: mean 0.0515, top-1 94.63 %) is the amplified re-ordering
   `ref/REPORT-sm61-grp-kl-gap.md` §5 describes, not the bar.
3. **The GPU parity test on this commit**, if a fresh run is wanted: `ctest --test-dir <build> -R sm61_expert_grp -V`
   (`ref/REPORT-sm61-grp-kl-gap.md` §7.1). The plan's evidence line already records its PASS; this is a re-run, not
   an open question.

## 5. Open questions

- The start-up log line reads "%zu exact speed switches on by default" (`nv_defaults.cpp:123`) and is shared by all
  four arch tables; the sm_61 table now carries one non-bitwise member, so "exact" is loose there. The table's own
  comment (`nv_defaults.cpp:70-74`) already states a member's output need only stay within the rounding spread, so
  the row is consistent with the table as written; the log line was left alone (shared across arches, the plan does
  not ask for it). Flagging it for the manager.
- The plan's evidence "P40 decode +4-5 %" is the plan's own figure (the manager's P40 measurement); the CHANGELOG
  and the SETTINGS row cite it as such. The reporter's +15..+24 % (v2) stays attributed to the reporter.
- Whether the manager wants the parity re-run (§5 item 3) on this commit, or the recorded PASS stands.

## 6. Constraints observed

No GPU of any kind was touched (no CUDA/HIP test binary, no engine, no nvidia-smi); no nvcc or ROCm on this box. No
sub-agents; no questions asked; relative paths only; no `cd`, no `git stash`, no `git add -A` (the seven files were
added by named path); `scratch/` (the two test binaries) stays out. The change is one commit (b9882638db) plus this
report, force-added past the shared `info/exclude` that names it, the house way. No attribution lines.