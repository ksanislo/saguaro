# REPORT-int-ds4-1310.md - the DS4.1 Flash speed ports merged for the DS4 card batch

Branch `saguaro/q1-int-ds4-1310`, base int-1310b (482bf006e0). The plan (PLAN-int-ds4-1310.md, untracked per the
house rule) carried out in order: four `--no-ff` merges, the agent-file cleanup, the CUDA build check + the CPU
ctest targets, this report. No GPU was used: no engine run, no card load, no `nvidia-smi`; the build compiled the
CUDA sources only. No sub-agents; relative paths only; scratch under `scratch/`.

## 1. The merge list (the plan's order, each with its own merge commit)

| # | branch (tip) | merge commit | what it carries |
| --- | --- | --- | --- |
| 1 | `saguaro/q1-ds4-arch-tables` (e966adac96) | 852437432e | the per-architecture defaults tables mechanism: empty-today rows for sm_61 / sm_75 / gfx12 with the candidate audit in each row's comment, the user-wins `apply_ds4_defaults` called from `ds4_main.cpp` after the `--pack-info` / `--version` returns and before the model's load (every visible card the one arch, QFN's rule; the HIP branch tightened to all-same-arch), the three literal-`getenv` off-switches `SAGUARO_DS4_SM61_DEFAULTS` / `_SM75_` / `_GFX12_`, `ds4_arch_defaults_test`, the SETTINGS section, the regenerated `env_switches.py` |
| 2 | `saguaro/q1-ds4-zero-copy-combine` (5bbd30fb37) | 5ce6160c2d | `SAGUARO_DS4_ZERO_COPY_COMBINE` (default off): the host-routed decode's expert sum reads the CPU lane's weighted part in the pinned host-mapped `h_part` block instead of copying into `d.cpu_part` first (`hmap` where `halloc` was, a seq_cst fence where the copy was, `combine` reading `h_part`) - QFN's `SAGUARO_ZERO_COPY_COMBINE`'s DS4 half; the async path and the prompt combine need no change (both already zero-copy) |
| 3 | `saguaro/q1-ds4-lookup-skip` (31e334c6ab) | 8703dd4d22 | `SAGUARO_DS4_SFX_SKIP` (default off): a round whose prompt lookup holds a long reliable match skips its DSpark block draft launch - Basalt #2403's port through QFN's `SAGUARO_SFX_SKIP`; `fill_tokens` / `replaces_launch` in `maya::spec::SuffixDrafter` (QFN's grammar argument dropped, this tree has none), the pure gate `ds4_sfx_skip.hpp` + `ds4_sfx_skip_test`, the skip wired into `round()`'s draft chain with `Lookup::t_mtp` and `Model::drafts_sampled_at`, the start-up note, the CHANGELOG bullet, the NOTICE credit |
| 4 | `saguaro/q1-ds4-prefetch-recent` (77c3f9c825) | 04080a9f88 | `SAGUARO_DS4_PREFETCH_RECENT` (0 / unset = off; N = 1..64): the conversation's most recent picks a layer keeps lead the decode guesses - the lookahead's prefetches (`ahead_ask`) and the ring's copies (`xp_ask`), newest first, then the profile's heat, ahead of the router-gate guesses; QFN's `qfn_prefetch.cpp` record / `list_locked` ported as `ds4_prefetch_recent.hpp`; `pf_recent` / `pf_recent_hit` counters and the end-of-run line; the two new `ds4_store_test` cases; the SETTINGS row |

Merge 1 was clean by construction (HEAD was the branch's base). Merges 2 and 4 auto-merged every shared file
(`docs/SETTINGS.md`, `serve/env_switches.py`, `src/ds4/ds4_main.cpp`, `src/ds4/ds4_model.cu`,
`src/ds4/ds4_model.hpp` - the branches' hunks sat far enough apart). Merge 3 auto-merged everything except the one
conflict below.

## 2. Conflicts and how they were resolved

One conflict in the whole sequence, merge 3: **add/add on `REVIEW-RESULT.md`** - arch-tables and lookup-skip each
added their own review result at the same path. Ours: "ds4-arch-tables: REVIEW-RESULT.md - the review of
482bf006..HEAD against the plan and the report: MERGE-WITH-NITS". Theirs: "ds4-lookup-skip: REVIEW-RESULT -
MERGE-WITH-NITS. Reviewed git diff 482bf006e05f4410fa4501245d7d1528f2b0156d..HEAD (the five step commits + the
report)". Both sides' content is quoted in the merge commit (8703dd4d22). Resolution: **ours kept** - the plan's
rule "Do NOT bring agent files (REPORT-*/PLAN-*/REVIEW-*/scratch/) into the tree" overrides the keep-both-sides'
intent for this file class, so neither side's review survives the merge anyway; both live on in their branches'
history (e966adac96, 31e334c6ab) and nothing is lost. No code conflict occurred: no two branches edited the same
lines of any source file.

## 3. The agent-file cleanup (the plan's clause)

The merges brought in `REPORT-ds4-arch-tables.md`, `REPORT-ds4-zero-copy-combine.md`,
`REPORT-ds4-lookup-skip.md`, `REPORT-ds4-prefetch-recent.md` and `REVIEW-RESULT.md` (the conflict's kept-ours
landing). Commit 44e938c0bb `git rm`s all five - the final tree is clean of `REPORT-*` / `PLAN-*` / `REVIEW-*` /
`scratch/` (`git ls-files` checked: zero matches). Each file lives on in its branch's history. No `PLAN-*` or
`scratch/` file was ever tracked on this branch; `PLAN-int-ds4-1310.md`, `ref/` and `scratch/` stay untracked
(scratch/ holds this run's build tree and logs).

## 4. What changed (files, 482bf006e0..HEAD, +973/-9 over 17 files)

`CHANGELOG.md` (+10, the lookup-skip bullet, merged with the branch), `CMakeLists.txt` (+15: `ds4_arch_defaults_test`,
`ds4_sfx_skip_test`, `ds4_arch_defaults.cpp` into maya-ds4), `NOTICE.md` (+5, the Basalt #2403 credit's DS4 port),
`docs/SETTINGS.md` (+22: the arch-tables section, the zero-copy row, the prefetch-recent row),
`include/maya/spec/suffix_drafter.hpp` (+16), `serve/env_switches.py` (+6: the six new switch names),
`src/ds4/ds4_arch_defaults.{hpp,cpp}` (new, +166), `src/ds4/ds4_main.cpp` (+99: the tables' call, the skip in
`round()`, the start-up notes, the recent-pick end-of-run line), `src/ds4/ds4_model.cu` (+145: the zero-copy
combine, the recent-pick wiring), `src/ds4/ds4_model.hpp` (+9), `src/ds4/ds4_prefetch_recent.hpp` (new, +98),
`src/ds4/ds4_sfx_skip.hpp` (new, +55), `src/ds4/ds4_store.hpp` (+2, the queue's comment),
`tests/ds4_arch_defaults_test.cpp` (new, +94), `tests/ds4_sfx_skip_test.cpp` (new, +137),
`tests/ds4_store_test.cpp` (+103: the two recent-pick cases). `serve/qfn_engine.py` untouched (empty diff vs the
base, checked); `serve/env_switches.py` is the generator's output (`tools/gen_env_switch_table.py --check` rc 0 on
the merged tree, re-run after the merges).

## 5. Build check (the plan's: src/ds4 for CUDA, sm_75, in a NEW build dir)

- Configure: `cmake -S . -B scratch/build-int-ds4-1310 -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_NATIVE_EXPERTS=ON -DMAYA_BUILD_TESTS=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda-13.1` - rc 0. The
  production line (saguaro.py's) with `MAYA_BUILD_TESTS=ON` for the ctest targets; the pinned llama.cpp fetched by
  FetchContent at `third_party/ggml/VERSION.txt`'s commit 3cf03257f (network reachable; ggml built into the tree).
- Build: `cmake --build scratch/build-int-ds4-1310 --target maya-ds4 ds4_arch_defaults_test ds4_sfx_skip_test
  ds4_store_test -j 24` - **rc 0**, 113 steps. All 13 maya-ds4 translation units compiled (the six CUDA ones -
  `ds4_model.cu`, `ds4_kernels.cu`, `ds4_vision.cu`, `ds4_gguf.cu`, `ds4_iq.cu`, `ds4_lt.cu`,
  `ds4_peer_calibrate.cu` - under nvcc 13.1 for sm_75, the rest C++), `saguaro-ds4` linked (58 MB). This discharges
  every branch's "the engine build is owed" item (arch-tables, zero-copy, lookup-skip, prefetch-recent each left
  their `ds4_main.cpp` / `ds4_model.cu` / new-header compiles to a box with a toolkit).
- Warnings: 41 warning lines, every one in a file no branch touches (`exl3.cu` 14, `weights.cpp` 9, `glm_fast.cu`
  8, `ds4_kernels.cu` 7, `shared_expert.cu` / `s2_gemv_quads.cu` / `glm_ffn.cu` 1 each - all pre-existing); zero
  warnings in `ds4_main.cpp`, `ds4_model.cu`, `ds4_arch_defaults.cpp` or any new header. Log: `scratch/build.log`,
  `scratch/configure.log`. No GPU touched by any step (compile only).

## 6. CPU tests run and their results (the plan's: the ctest targets the four branches added; one at a time)

| target | from | result |
| --- | --- | --- |
| `ds4_arch_defaults_test` | arch-tables (new) | ctest 1/1 Passed |
| `ds4_sfx_skip_test` | lookup-skip (new) | ctest 1/1 Passed |
| `ds4_store_test` | prefetch-recent (the existing target gains `test_prefetch_recent_book` + `test_prefetch_recent_queue`) | ctest 1/1 Passed; the binary re-run once directly to confirm the two new cases execute (main calls both, tests/ds4_store_test.cpp:1376-1377): "ds4_store_test: ALL OK", rc 0, O_DIRECT opened and the refused-read fallback exercised |
| (none) | zero-copy-combine added no test target - its exactness is the card A/B's | - |

Also run (tool checks, not test modules): `tools/gen_env_switch_table.py --check` rc 0 on the merged tree (the
merged `env_switches.py` is exactly what the generator produces from the merged sources - the one generated-file
risk the merges could have introduced). The branches' own Python suites (settings_doc, legacy_env_warn,
repeatable_switches, api_doc, ...) were run on their branches at review time and are not re-run here: the plan
names the ctest targets only, and the merge changed no Python-test input beyond the generated file verified above.

## 7. ONE combined card plan for the manager (the plan's ask)

**Config: 4x T4 EP** (`SAGUARO_DS4_EP` on), DS4.1 Flash GGUF, greedy. All arms run with `--suffix-draft` (the
`SAGUARO_DS4_SFX_SKIP` precondition - the lookup's proposals verify, so its own bytes are unchanged and the lookup
becomes common to every arm, isolating each switch). Each arm: **1 / 2 / 4 chats decode + 32K read**; record decode
tok/s; **greedy byte-compare vs the baseline**. The four switches:

- **A** `SAGUARO_DS4_SM75_DEFAULTS` (the arch-tables mechanism; default on, table EMPTY today)
- **B** `SAGUARO_DS4_ZERO_COPY_COMBINE` (default off)
- **C** `SAGUARO_DS4_SFX_SKIP` (default off)
- **D** `SAGUARO_DS4_PREFETCH_RECENT` (default off; arm value 8, in the 1..64 range)

| arm | env | expected vs baseline |
| --- | --- | --- |
| 0 baseline | B, C unset; D unset; A default | the reference run |
| 0b (smoke) | + `SAGUARO_DS4_SM75_DEFAULTS=0` | byte-identical by construction (the empty table's off-switch changes nothing either way; the start-up line names what was set) |
| 1 | B=1 | byte-identical, **no speed change under EP** - EP refuses `DS4_SYNC` (ds4_model.cu:18299) and the default async decode is already zero-copy, so the switch is a no-op here; its real measurement is the branch's `DS4_SYNC`-only load in §8 |
| 2 | C=1 | byte-identical (verification is exact for any window); speed only where the lookup holds a long reliable match - which can only happen in the **1-chat** decode arm (the serve loop passes the lookup only for one conversation); the trust gate warms only after measured held lookup windows, so short runs may show zero skips - watch the DONE line's `lk_kept`/`lk_offered` and `DS4_ROUND_LOG`'s lookup rounds; a lookup-friendly decode (tool calls, code, quoted context) is what shows the gain |
| 3 | D=8 | **placement class**: the same experts are computed, only fetched / staged earlier or on another lane - near-tie greedy flips are expected where the GPU ring computes a guessed expert (the sum order moves; `DS4_PREFETCH`'s own precedent: decode KL 0.0082 vs the 0.0074 floor). The byte-compare is the gate; where text differs, the decode KL vs a placement-change reference build is the judge, not exactness. Needs `SAGUARO_DS4_AHEAD` or `SAGUARO_DS4_PREFETCH` on - with the config's shipped gate state; if neither is on the switch turns itself off at start (the log says so) and the meaningful comparison is the branch's gate-shape cross (§8). Read: the start line, the `DS4_PREFETCH` line's CPU-lane-miss share served (25-28 % today - the metric the signal should push up), and the new `recent-pick guesses: N handed, M of the picks ... were theirs` line |
| 4 all on | A default + B=1 + C=1 + D=8 | the combined run; the caveats compose (1-chat-only C, placement-class D, no-op B, no-op A) |

The 2/4-chat arms and the 32K read are byte-equality checks of the unchanged path for C (the skip cannot fire
there) and for B (EP never takes the host-routed path); they carry D's placement caveat on every arm.

## 8. GPU tests owed to the manager beyond §7 (the branches' own loads)

**arch-tables** (the mechanism's per-arch loads - the table rows stay empty until these run):
1. the per-arch regression loads: sm_61 (P40), sm_75 (T4), gfx12 (RX 9070 XT) - the start-up line, the mixed-box
   no-apply check (a mixed box keeps the old defaults);
2. the member A/B that fills the rows per QFN's admission rule (measured exact AND faster on the arch; each member
   droppable with `NAME=0`) - the candidates and their classes are in `ds4_arch_defaults.cpp`'s row comments and
   the SETTINGS section.

**zero-copy-combine** (the §7 arm 1 cannot show anything - the branch's report §4 is explicit):
1. load smoke: a DS4.1 load with `SAGUARO_DS4_ZERO_COPY_COMBINE=1` and `SAGUARO_DS4_SYNC=1`, confirming `hmap`'s
   host-mapped `h_part` succeeds on the box and one decode step completes;
2. the real A/B: `DS4_SYNC=1`, **no EP**, `--tp 1` with no `--threads` (`par` false - `--tp 4` or `--threads` makes
   every window async and the switch a no-op again); 1/2/4 chats decode, greedy byte-compare off vs on; a repeat on
   the RX 9070 XT box if one is free (QFN's upside was there, +1.1 %) and on 2x P40 (QFN saw noise). Interpretation
   note: `DS4_SYNC` gives up the async path's overlaps and CUDA graphs, so absolute decode is well below the default
   configuration's - the A/B is still valid (same configuration, one switch).

**lookup-skip**:
1. the four-arm A/B: `SAGUARO_DS4_SFX_SKIP` off/on crossed with `SAGUARO_DS4_DRAFT_COST` off/on (4x T4 EP), 1/2/4
   chats + 32K read, byte-compare, decode not slower - the trust gate's `kTrustN` warm-up caveat applies;
2. the optional sampled-drafts witness: `SAGUARO_DS4_DSPARK_SAMPLE=1` with the skip on - no skipped round may
   appear (drawn drafts keep their launch).

**prefetch-recent**:
1. the `DS4_PREFETCH` gate-shape cross (bench/ds4-pf2, the manager's card-box tooling, not in this tree): solo /
   n2 / 57K read / beside x recent off/on (8 loads; sweep 4/8/16 if it pays), decode tok/s and the reads' indirect
   effect (the store's guess queue warms sooner);
2. EP on and off (the ref report's open question 4: the ring should not assume EP-off; the `xp_ask` recent pass
   carries the same `ep_swappable` filter as the gate's);
3. the multi-conversation question the n2 / beside arms answer: the ring is one global table per layer with no
   solo-gate equivalent on DS4's side - if the signal hurts under multi-chat, porting QFN's solo gate (a
   conversations-decoding count from the serve layer) is the follow-up.

**Builds owed:** none - §5's build discharges every branch's full-`maya-ds4`-build item (sm_75, nvcc 13.1, rc 0).
The HIP compile of the merged `ds4_main.cpp` / `ds4_model.cu` (the `#if defined(MAYA_USE_HIP)` tables branch and
the arch-tables' HIP path) stays owed if a ROCm box is in the batch - nothing here compiles HIP.

## 9. Open questions (for the manager)

1. **CHANGELOG:** the 1.3.10 section carries the lookup-skip bullet (merged with the branch) but no bullets for
   arch-tables, zero-copy-combine or prefetch-recent. The house pattern is one measured-claims-only bullet per
   merged item and none of the three has a card measurement yet (prefetch-recent's own report: "CHANGELOG: owed at
   merge, with the measured numbers once the card A/B is in"). The plan names no CHANGELOG work, so none was added -
   confirm: add the three unmeasured bullets now (the lookup-skip bullet's "not yet measured" wording is the
   precedent) or wait for §7's numbers.
2. **VERSION** stays 1.3.10-beta.2 (the plan names no bump; int-1310b's review untracked beta.1's report the same
   way this run's cleanup untracked the four branch REPORTs).
3. **The D arm's judge:** confirm the placement-class ruling (greedy byte-compare as the gate, KL vs a
   placement-change reference build where text differs; `ref/PERF-LEDGER.md` is not in this tree).
4. **B under EP is unmeasurable** (the branch's report: the honest verdict is "present, not missing" for the
   shipped configuration - DS4's async decode and prompt combine are both already zero-copy). Confirm the manager
   runs the §8 `DS4_SYNC`-only arms or accepts that verdict.
5. **C's isolation needs `--suffix-draft` on every arm** (§7) - confirm the card batch can carry it (the lookup's
   own cost is then common to baseline and arm).
6. **D's gate precondition:** the shipped EP config's `DS4_AHEAD` / `DS4_PREFETCH` state decides whether §7's arm 3
   exercises the signal or the switch self-disables at start - confirm the config's gate state.
7. **The arch-tables' rows are empty by design:** the member A/B (§8) is the card task that fills them; sm_70 and
   gfx11 rows are not shipped (the branch's report's open question - confirm none is wanted).
8. **The merged branch REPORTs' small disclosures** ride along as the branches left them (arch-tables' five nits +
   three observations; lookup-skip's three nits - the unguarded `t_mtp` store, the skipped round's DC cost observed
   without this round's `set_context`, `ds4_sfx_skip.hpp`'s missing trailing newline; zero-copy's two open items -
   whether `DS4_SYNC` is worth measuring at all, whether `d.cpu_part`'s allocation should be skipped when the
   switch is on; prefetch-recent's multi-conversation ring and the heat step's worth). All are speed-only or
   off-path; none blocks the card batch.

This report is committed per the task's instruction, force-added past the shared `info/exclude` that names
`REPORT-*` (the house way, as int-1310b's report and every branch report were); the release step untracks it as
that run untracked 1.3.10-beta.1's.