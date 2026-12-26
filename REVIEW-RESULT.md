MERGE-WITH-NITS

# REVIEW-RESULT - nc-speed2-review-142 (re-review of the fix commits)

Reviewed `git diff f396d4532c2611f0bb9b10e2fb04e86094830ccb..HEAD` (7 commits, 3 files,
all markdown: `docs/research/NC-SPEED2-REVIEW-142.md`, `REPORT-nc-speed2-review-142.md`,
`FIX-REPORT.md`) against `PLAN-nc-speed2-review-142.md`, `REPORT-nc-speed2-review-142.md`
and `REVIEW-BRIEF.md`. This diff reviews `saguaro/q1-nc-speed2` vs merge-base
`1f23c69b58` of `saguaro/q1-int-141k` (5 commits, 11 files); citations below were
re-checked against that branch, not the fix messages. The previous review's M1-M4 and
N1/N2 are fixed; the review's own verdict on the underlying branch - **fix first** on
F1/F2/F4 - still stands and is correctly reported. No code, generated file
(`serve/qfn_engine.py` untouched), lock, thread or stdout change in this diff.

Builds/tests: this diff touches no `.cu`/`.cuh`/HIP file and no generated file, so
there is no changed CUDA target to build and no changed file to HIP-syntax-check -
files with no HIP part need no HIP check. The plan names no test module and forbids
builds and card runs, so none was run and no GPU was used. The underlying branch's
`moe_gpu.cu` CUDA/HIP/sm_61 builds and card runs remain listed for the manager in the
review doc (`docs/research/NC-SPEED2-REVIEW-142.md:91-100`); they are not changed by
this diff. No required step was unreachable, so no `BLOCKED.md`.

## Findings (nits only)

1. `REPORT-nc-speed2-review-142.md:4` still says the review doc is 99 lines; it is
   100 lines (`wc -l`). `REPORT-nc-speed2-review-142.md:6` still says "No other file
   touched"; `FIX-REPORT.md` and the fix commits to the review doc/report are now
   part of the branch. Cosmetic staleness in the report, not in the review.
2. `docs/research/NC-SPEED2-REVIEW-142.md:52` cites `intrinsics.hpp:130,307` for all
   of `__byte_perm`/`__dp4a`/`__shfl_xor_sync`/`__ldg`; `:130` and `:307` are the
   `__byte_perm` defines (`__dp4a` is at `:306`, gfx906 path at `:70`). The
   portability conclusion holds - verified `nc_dp4a` at `moe_gpu.cu:789-799` - but
   the citation is imprecise.
3. `docs/research/NC-SPEED2-REVIEW-142.md:31` says "the last block's read ends
   exactly at `w_row` for every block"; only the last block ends exactly at `w_row`,
   earlier blocks end strictly before it. The M1 conclusion is correct: with
   `nb = a.in / 32` (`moe_gpu.cu:1254`), `w_row = 17*nb` (`moe_types.hpp:92`), and
   `launch_stage` returning false unless `a.w_row % 4 == 0` (`moe_gpu.cu:1318-1319`),
   every reachable shape has `nb % 4 == 0` and `in=800` (`nb=25`, `w_row=425`) is
   declined before the kernel; I re-verified the five-word read at `:1267-1268`.
   `REPORT-nc-speed2-review-142.md:9` also names an absolute toolchain path
   (`/data/llm/toolchains/...`) - a report mention, not a code path; harmless here.

## Fixes verified

- M1/F3 withdrawn (`docs/research/NC-SPEED2-REVIEW-142.md:28-32`): launcher guard
  and `w_row = 17*nb` as above; the tail-guard precondition was dropped from
  `:86-88`. The block kernel's missing guard is now recorded as a fragility, not a
  fault.
- M2 citations (`:17-18,31`): `models/nemochonk/kernels/mm_il_table.hpp:59,67,73,152-160`
  and `models/nemochonk/tests/moe_read_device_test.cpp:21` (`lat=768, ffn=4096`) now
  resolve. `moe_read_device_test.cpp:58-59` (2% L2) and `speed_ab_main.cpp:268` also
  resolve.
- M3/F2 second bypass (`:19-26`): `:1321` requires `!a.fuse`; `a.fuse` is set on the
  fused decode path (`moe_gpu.cu:1776,1784,1808`) when `fuse_quant_on()`
  (`nc_fuse.hpp:15-18,24`, off unless `NEMOCHONK_FUSE_QUANT` is set) and shapes fit
  `kFuseShmMax` (`nc_fuse.hpp:28`). Neither `speed_ab_main.cpp` nor
  `moe_read_device_test.cpp` pins `NEMOCHONK_MMVQ_IL`/`NEMOCHONK_FUSE_QUANT` (no
  `getenv`/`il_tune` in either), so the pin-both-off fix in the review covers both.
- M4 loosened assertion (`:75-80`): base hard caps at `draft_width_test.cpp:236-237`
  became nine-run means `late <= 8 && later <= 1.5` over `n = 300..308` at
  `:244-256`; a single bad run can now pass. Flagged, with the justification left
  as the condition to prove.
- N1/N2 (`:67-69,49-51`): 7% bound cited at `:226-233` and the `gain > t.least`
  bound at `:300-301,315`; overflow bounds now give both kernels - block
  32 products, `<= 48,768` (`d` reset per block, `:1271-1275`), rows up to 128
  products for `in=4096`, `<= 195,072` (`:1202,1222`). No int32 overflow either way.

## Underlying faults still stand (review verdict unchanged)

- F1 (`:10-14`): `draft_width.cpp:57` + `host_loop.cpp:1058` - the gate is
  unturnoffable and unlogged; `ref/RULES.md:7` requires a switch and a load log line.
- F2 (`:16-26`): `moe_gpu.cu:1401-1408` returns via `launch_mx_rows` before
  `launch_stage` (`:1422`) when `il_on()` (`mm_il_table.hpp:154-160`) and the MXFP4
  cell names rows; `kGvArch` lists only cc 75/61/1201 (`:80-84`), so sm_80+ is
  unaffected.
- F4 (`:34-38`): `moe_gpu.cu:1686-1692` reads `NEMOCHONK_GV_STAGE` silently;
  `:1244-1246` names no KL check; the only numeric guard is the 2% L2 at
  `moe_read_device_test.cpp:59`.
- Sound, re-checked: gate self-correction (`draft_width.cpp:56-60,73`;
  `host_loop.cpp:71-72,1267-1269`); switch-off falls to the same rows path;
  no new buffers (give-way lending is the skipped ep item); Glimmer judged
  (`:65-71`); D-069 - no decision keys on a product name, cards appear only as
  measured/tested targets.

## Plan conformance

| PLAN item | status |
|---|---|
| PLAN:2 reading only: no code change, no build, no card run; `ref/RULES.md` binds | done (bdb2691984, fixes a1135c8ee5..117ac77b94, 9dce37ac9d - three `.md` files only) |
| PLAN:3 read the diff as a new reviewer; author's notes in `ref/` | done (review `:5-6`: merge-base `1f23c69b58`, 5 commits) |
| PLAN:3 expert split by use after a give-back (ep_on): skip, already taken for 1.4.1 | done (review `:6-7`, skipped, not judged) |
| PLAN:3 draft-width rule | done (F1, F5, `:58-61`; Glimmer at `:65-71`) |
| PLAN:3 expert kernel with aligned words (`NEMOCHONK_GV_STAGE=2`) | done (F2, F3 withdrawn, F4, `:44-51`) |
| PLAN:3 draft-width rule also applies to Glimmer: judge that too | done (`:63-71`, N1 citation fixed) |
| PLAN:4 every fault: file:line and a concrete failure case | done (F1/F2/F4, `:10-38`; F3 withdrawn with proof) |
| PLAN:4 switch-off and other card classes (sm_61, HIP, Metal) | done (`:52-57`) |
| PLAN:4 memory freed or lent while a recorded step still uses it | done (`:54-57`: no new buffer) |
| PLAN:4 whether each test would fail without the change | done (`:73-82`, M4 loosening flagged) |
| PLAN:4 what is missing before it can be on by default | done (`:84-89`; F3 precondition removed) |
| PLAN:5 `docs/research/NC-SPEED2-REVIEW-142.md`, at most 100 lines, verdict first, faults next | done (100 lines, verdict `:3`, faults `:8-42`) |
| PLAN:5 `REPORT-nc-speed2-review-142.md`, 10 lines | done (10 lines; two stale lines - nit 1) |

No plan item is missing or deferred, and no assertion was weakened in this diff.

Rules checked: none touched - this diff is three markdown files and reaches no SPEC
rule in `plans/arch-next/SPEC-saguaro.md` (not present in this worktree); checked
instead against `ref/RULES.md:7` (switch + load log line + KL check, cited by F1/F4)
and `REVIEW-BRIEF.md` D-069 (no product-name decision - none found).
