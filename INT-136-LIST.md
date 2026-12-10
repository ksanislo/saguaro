# INT-136-LIST - the 1.3.6 integration list (task, branch, tip sha, what)

Task: `PLAN-int-136.md`. Role: coder. Base: `saguaro/release/1.3.5` (v1.3.5-rc1 + the gate fixes, tip
`b6d39b486`; the worktree's branch `saguaro/q1-int-136` was found at `ec20e9978` and was fast-forwarded
to the base before any work). No GPU anything. No attribution lines.

## How this list was made (disclosed - the plan's source file is missing)

The plan names `./CARD-BATCHES.md` ("copied here") as the task source. **It is not in the worktree** -
not at the root, not under `ref/`, not in any branch's tree, not in git history (the pickaxe and
`log --all` are empty for it; `saguaro/q1-rc135-cardplan:REPORT-rc135-cardplan.md` records the same
finding for its own run: the file lives at `plans/q1/CARD-BATCHES.md`, outside the repo, with no git
copy). The copy the plan expected never landed. The list below is therefore reconstructed from the
plan's own filter criteria, applied to the repository:

1. every local branch `saguaro/q1-*` (597 of them) whose tip is **not** an ancestor of
   `saguaro/release/1.3.5` (`git merge-base --is-ancestor`) - 201 candidates;
2. of those, every branch whose **review passed** - a `REVIEW-RESULT.md` on the branch whose final
   verdict is MERGE or MERGE-WITH-NITS (113), plus `q1-s1-p40-qfn-rows` (FIX-FIRST fully discharged by
   its fix commits + FIX-REPORT - the house FIXED convention the port batch's own tool uses), plus the
   three branches `saguaro/int-135`'s merge commits record as passed-review per the manager's
   PLAN-int-135 (`q1-bl46-ik2-amd-decode-rows`, `q1-docs-sweep-1`, `q1-gate-macos-build`);
3. minus the plan's skips: MANAGER-marked lines (undetectable without the file - none of the candidates
   identifies itself as manager-only work; the rc/gate branches in 1.3.5's own history are not q1-*
   task branches), design-docs-only (the plan names `q1-burst-b-attn`; no other candidate is a design
   doc without an implementation sibling that is itself unreviewed - the arch14 design docs are kept,
   noted below), and anything named superseded/dup (detected below by ancestry and content: the
   `-rebase` pairs, the subsumed `x7`/`u92-merge`/`mp4`/`q36-p01`/`burst-b1`, the superseded `n3`/
   `int-135d`/`audit-135`).

Every skip carries its reason below. If the manager's `CARD-BATCHES.md` differs from this
reconstruction (a MANAGER mark, a superseded name, a batch the file groups differently), the merges
are individually revertable and the list is the place to correct.

Merge order: **oldest review first** (the review artifact's commit date, UTC), the plan's rule.

## The merge list (109, in merge order)

| # | task | tip | verdict | review | what |
|---|------|-----|---------|--------|------|

| 1 | pr1225-iq2-dequant | `85b6d1339` | MERGE-WITH-NITS | 11-25 | Port of project-maya PR #1225 by Claude Code (upstream PR text credits it to Claude Code): IQ2_XXS... |
| 2 | p13-host-names | `065c416d6` | MERGE | 11-25 | P13 review: MERGE - the ten mentions read as the 9070 XT box with meaning and dates kept;... |
| 3 | p125a-shutdown-hang | `3a7a44317` | MERGE-WITH-NITS | 11-27 | P125a: why the QFN server took > 6 min to exit after a cancelled 76K read - report only (the... |
| 4 | p125e-ik2-elastic-1 | `5d7bf6f48` | MERGE-WITH-NITS | 11-27 | card tests: ik2_kv_start points ik2's own *_SLOT_DIR at the test's sessions folder (ik2 has no... |
| 5 | p126a-cli-monitor | `cbb8b18c8` | MERGE-WITH-NITS | 11-28 | P126a step 1: serve/testdata/metrics-sample.json - a fixed GET /metrics answer (the shape of... |
| 6 | p124y2-park-fallback | `44187f2f0` | MERGE-WITH-NITS | 11-28 | P124y2 step 1: the refused-adopt -> fresh-capture trace, line by line - every owner in the 28 ms... |
| 7 | a2-p40-qfn-audit | `f47bcc9b7` | MERGE-WITH-NITS | 11-29 | A2 P40 audit (read-only): the sm_61 kernel table (what runs, what traps, what is DP4A), the ranked... |
| 8 | pr-eval-2 | `a0a0148bc` | MERGE | 11-30 | PR-eval-2 report fix 1/3, arithmetic of its own: the #1307 diff is 6 hunks, not 8 - 2 fail... |
| 9 | s8-ds4-park-offthread | `6eb442c7a` | MERGE-WITH-NITS | 11-30 | S8 step 1 (REPORT): where saguaro-ds4's park/restore runs today and what it costs the serve thread... |
| 10 | mp1-metal-parallel-audit | `e3b710ad4` | MERGE-WITH-NITS | 11-30 | MP1 audit report: Metal QFN parallel decode - read-only, no code change. Blockers with anchors:... |
| 11 | ik3-ik2-tp-pipeline-audit | `ccf1dc1f8` | MERGE-WITH-NITS | 12-01 | IK3 audit (read-only, design only - no engine code): Inkling 2 Mini as two TP-2 pipeline stages on... |
| 12 | pr-eval-3 | `ad3f48483` | MERGE-WITH-NITS | 12-01 | PR-EVAL-3 report (force-added past the shared REPORT-*.md exclude, the house way): the 23 PRs newer... |
| 13 | a2-parity-refresh | `bf58c98e8` | MERGE-WITH-NITS | 12-02 | REPORT a2 parity refresh (added with -f, the house way for *REPORT-*.md): the A1 table redone on... |
| 14 | u90-preview | `937583565` | MERGE-WITH-NITS | 12-02 | U90-PREVIEW step 1: the 20 upstream commits of v1.1.89/v1.1.90 read one by one (range dev-v1.1.89... |
| 15 | mp5-metal-yarn | `2b944f35f` | MERGE-WITH-NITS | 12-02 | MP4 P1+P2 (Metal, code): the decode window runs one ConvState per conversation, and a batch step is... |
| 16 | pr-take-4 | `25ce642bf` | MERGE-WITH-NITS | 12-02 | upstream #1446: glm CPU lane's two opt-ins - SAGUARO_GLM_CPU_PIN_1S=1 pins the lane's worker pool... |
| 17 | a2-parity-127 | `ae4dd27f8` | MERGE-WITH-NITS | 12-02 | a2 step 1: copy the 1.2.5 audit (a1) into ref/ - re-extracted from git history at c2545e56b (the a1... |
| 18 | n2-qwen38-27b | `8172104d2` | MERGE-WITH-NITS | 12-03 | N2 step 1 (planning survey): ref/q38-dense-notes.md - the Qwen3.8-27B (qwen35 dense) facts the... |
| 19 | n4-polystrata-models | `7af740b17` | MERGE-WITH-NITS | 12-03 | n4 step 0: the PolyStrata ground truth into ref/polystrata/ - the plan's reference clone... |
| 20 | n1-qwen36-35b | `55600e9cb` | MERGE | 12-03 | N1 step 1 (q36 roadmap, evidence): ref/q36-notes.md - the qwen35moe vs qwen4exp diff from the... |
| 21 | n2b-qwen38-27b-refs | `c87621b05` | MERGE-WITH-NITS | 12-03 | N2b step 1 (planning): ROADMAP-qwen38-27b.md part 1 - the decision and the shapes, now with the... |
| 22 | q36-p5-pictures | `199c291f8` | MERGE-WITH-NITS | 12-03 | P0: restore Qwen3.6-35B-A3B comparison tools from history (q36_lgcmp.py KL/top-1, q36_vision_cmp... |
| 23 | x11-ds4-q6k | `a9f453515` | MERGE-WITH-NITS | 12-03 | X11 1/5: src/ds4/ds4_q6k_mmv.hpp - the tuned dense Q6_K mat-vec's arithmetic, host and device... |
| 24 | x13-qfn-poly-gains | `f7460a274` | MERGE-WITH-NITS | 12-03 | X13 step 1: take PolyStrata's STRATA_POLY_STAGED_TILES into the q36 prompt MMQ as... |
| 25 | x8-glm-prefetch | `752db01c5` | MERGE-WITH-NITS | 12-03 | X8 step 1: the SAGUARO_GLM_IDLE_PREFETCH rules, host-side - maya::core::live_pf_credit and... |
| 26 | n3b-gemma4-refs | `ae9769212` | MERGE-WITH-NITS | 12-03 | n3b step 1: ROADMAP-gemma4.md (root, the n3 deliverable's place) - the first pass... |
| 27 | q36-p3-pause | `3e6ab09d2` | MERGE-WITH-NITS | 12-03 | P0: restore Qwen3.6-35B-A3B comparison tools from history (q36_lgcmp.py KL/top-1, q36_vision_cmp... |
| 28 | u92b-ik2-port | `7d0d2650b` | MERGE-WITH-NITS | 12-03 | maya-ik2: the drafting window from the drafter's own probability of each draft, a draft vocabulary,... |
| 29 | p4-priority-reads | `6e78ea891` | MERGE-WITH-NITS | 12-03 | P4 step 1/4: a high-priority request from its model id (<model>:high / :normal / :low) |
| 30 | q36-p2-saves | `528f1f4d7` | MERGE-WITH-NITS | 12-03 | P0: restore Qwen3.6-35B-A3B comparison tools from history (q36_lgcmp.py KL/top-1, q36_vision_cmp... |
| 31 | s1-p40-qfn-rows | `0c86a5e98` | FIX-FIRST -> FIXED (FIX-REPORT) | 12-04 | S1 step 1: include/strata/kernels/q8il.hpp - the Q8_0 batched-row dot, host and device... |
| 32 | s4-p40-read-path | `5de473925` | MERGE-WITH-NITS | 12-04 | S4 step 1: the sm_61 audit of everything engines/qfn compiles for the Pascal pass (the harness:... |
| 33 | s3-9070-cpu-lane | `40021725b` | MERGE-WITH-NITS | 12-04 | S3 1: the estimates page - what each CPU-lane lever is worth on the 9070 XT, from the survey... |
| 34 | x7b-glm-rows-fix | `0a2441665` | MERGE-WITH-NITS | 12-04 | X7.1: the elastic-back rules of a batched verify round (maya/core/mtp_rows.hpp), CPU-tested - the... |
| 35 | a4-checklist-audit | `7ff1ba8d3` | MERGE-WITH-NITS | 12-05 | A4 report: the checklist audit (sections 2-4) of GLM, DeepSeek, QFN, Inkling and MiniMax - the... |
| 36 | f11-wrong-model-answers | `be23a50b8` | MERGE-WITH-NITS | 12-05 | F11 step 2: the rule - a request naming another model is never answered by the loaded one, on every... |
| 37 | i8-kld-qwen4-arm | `d74c7e3fe` | MERGE-WITH-NITS | 12-05 | vs_llamacpp: a Qwen4 arm (GitHub #4: Qwen4's KLD was never measured, and 1.3.0 runs Qwen4 on... |
| 38 | i6-vision-qwen4-pretokenizer | `7d01272aa` | MERGE-WITH-NITS | 12-05 | vision-qfn no longer prints 'unknown pre-tokenizer type: qwen4' at every start: the header copy... |
| 39 | f10-parallel-restores | `40f58460b` | MERGE-WITH-NITS | 12-05 | qfn session-dir: F10 parallel restores - a reader pool (submit_fetch/take_fetch_job/fetch_loop)... |
| 40 | k4b-glm-hip-58-granules | `efa9adb74` | MERGE-WITH-NITS | 12-05 | k4 GLM HIP: the elastic zeroing fill is synced and its refusal attributed at the granule... |
| 41 | docs-sweep-1 | `2f0422daa` | passed per PLAN-int-135 record (int-135 merge c20d525d7) | 12-06 | MODELS: DeepSeek and ERNIE NVIDIA reach is Pascal 6.1 on, not Volta/V100 (DS4_MIN_CC /... |
| 42 | gate-macos-build | `57418b475` | passed per PLAN-int-135 record (int-135 merge f41f49763) | 12-06 | gate-macos-build step 2: tools/check_non_linux.py - the cheap local half of the Mac build's catch:... |
| 43 | bl25-glm-sm61-audit | `d27f6226c` | MERGE-WITH-NITS | 12-06 | bl25 step 1: GLM-on-Pascal audit, deliverable 1 - the kernel table. Every decode and prompt kernel... |
| 44 | bl20-ds4-elastic-tp | `fed439df1` | MERGE-WITH-NITS | 12-06 | ds4: elastic KV's take gates accept a tensor-parallel group's layers (bl20 step 2). el_layers_ok no... |
| 45 | bl46-ik2-amd-decode-rows | `79880573c` | passed per PLAN-int-135 record (int-135 merge d1e4122dd) | 12-06 | ik2 (AMD): a token's and a window's IQ1_S / IQ2_XXS experts on their own kernels... |
| 46 | ds4-ep-setup | `21309c891` | MERGE | 12-06 | ds4-ep-setup step 1: the setup writes SAGUARO_DS4_EP=1 where the engine's own EP preconditions hold... |
| 47 | minp-134 | `136cb75ca` | MERGE-WITH-NITS | 12-06 | minp-134: tools/card_tests/minp_sweep.sh - is --spec-min-p 0.7 the right default on every backend?... |
| 48 | bl47-ik2-amd-prompt-kernels | `08469c71f` | MERGE-WITH-NITS | 12-07 | ik2 prerequisite: the IQ expert-kernel half of upstream f5ced7d03 on AMD's matrix cores (HIP only)... |
| 49 | p100-sm60 | `e21ef6d72` | MERGE-WITH-NITS | 12-07 | qfn/qwen4: offer the Tesla P100 (cc 6.0) - MIN_CC 60, an sm_60 raw-__dp4a pass in check_pre75, a... |
| 50 | bl5-mm3-saves-tp | `65e0c6062` | MERGE-WITH-NITS | 12-07 | P40 sweep (the issue #4 tester, 2x P40): a layer-split config now sweeps as one unit - every card... |
| 51 | bs1p5-suffix-drafter | `2605da3be` | MERGE-WITH-NITS | 12-07 | spec: the suffix drafter also indexes 8-grams, a dirty reset and an incremental sync (basalt... |
| 52 | bl49-ik2-lane-selftune | `bf24f460b` | MERGE-WITH-NITS | 12-07 | Inkling 2, lane parity: the CPU lane's down pieces read their input from the worker's own copy on... |
| 53 | k4c-glm-hip-card | `a41fadf6f` | MERGE | 12-07 | k4c: the prepared GLM HIP 58-granule card batch - tools/card_tests/k4c_glm_start_batch.sh, the... |
| 54 | bs1p4-ple-reader | `a03606132` | MERGE-WITH-NITS | 12-07 | PLE reader robustness (basalt ce7c648a, the PLE part): the row cache inserts with a single lookup;... |
| 55 | int134b-repeatable-env | `e41a11493` | MERGE-WITH-NITS | 12-07 | int-134b-repeatable-env: the report - bl33's --repeatable entry points all start from serve, and... |
| 56 | int134b-bl38fix | `1347e1508` | MERGE-WITH-NITS | 12-07 | gemm-autotune table: home it in the config's var dir, not the expert profile's folder |
| 57 | repeatable-env-nits | `14b3f385c` | MERGE | 12-07 | repeatable-env nits step 1: repeatable_env_on's \d is now ASCII (re.ASCII) - C's atoi stops at the... |
| 58 | arch14-platform-dup | `4e4228895` | MERGE | 12-07 | docs/design/arch14: platform-dup inventory - every duplicated OS/platform function (pinned alloc,... |
| 59 | arch14-cpu-simd | `060e724a3` | MERGE-WITH-NITS | 12-07 | arch14: CPU SIMD inventory - docs/design/arch14/cpu-simd.md |
| 60 | arch14-legacy-names | `672473f63` | MERGE-WITH-NITS | 12-07 | arch14-legacy-names: the inventory - every legacy Strata/Maya name in the tree, with counts per file |
| 61 | arch14-kernel-libs | `68754bc77` | MERGE-WITH-NITS | 12-07 | arch14: kernel-libs inventory - per-arch .cu sources, libstrata_kq*, HIP gfx targets, PTX/JIT... |
| 62 | arch14-summary | `35bda6e88` | MERGE-WITH-NITS | 12-07 | arch14-summary: docs/design/arch14/SUMMARY.md - the 1.4 work items grouped, with rough agent-hours... |
| 63 | arch14-ondisk-formats | `5f5f645f4` | MERGE-WITH-NITS | 12-07 | docs/design/arch14: ondisk-formats inventory - every on-disk format the engines and the server... |
| 64 | up-strata-1207 | `1ded45594` | MERGE-WITH-NITS | 12-07 | REPORT-up-strata-1207: the upstream intake survey of Niko1221/Strata - top 10 PORT candidates... |
| 65 | up-basalt-1207 | `22861ebdc` | MERGE-WITH-NITS | 12-07 | REPORT-up-basalt-1207.md (added with -f past the shared REPORT-*.md exclude at info/exclude:703,... |
| 66 | mac-spec-syncs | `0111ae9a9` | MERGE-WITH-NITS | 12-07 | docs: the Metal spec-round sync census and the fused-round design |
| 67 | up-maya-1207 | `44e0be4bf` | MERGE | 12-08 | REPORT-up-maya-1207: upstream intake survey of mw00/project-maya (aad6b12c5/v1.1.90..origin/main:... |
| 68 | mac-mtl4-encode | `4138a2bfb` | MERGE-WITH-NITS | 12-08 | docs: the Metal 4 command-encoding census and the baked-argument-table design |
| 69 | up-poly-1207 | `163400f8c` | MERGE-WITH-NITS | 12-08 | up-poly-1207: PolyStrata upstream intake survey report |
| 70 | burst-b2 | `08d1ae41d` | MERGE-WITH-NITS | 12-08 | burst-b1: drop burst-a's task files after the merge (house pattern cf. 6138a04be) |
| 71 | ple-disk-stalls | `846034be8` | MERGE-WITH-NITS | 12-08 | ple-disk-stalls re-review: REVIEW-RESULT.md - MERGE-WITH-NITS over ec20e9978..HEAD (the task's four... |
| 72 | port-mmap-page-bound | `7d8df34f5` | MERGE-WITH-NITS | 12-08 | SSD expert page cache (basalt PR 1781), 1/5: the FileExpertSource declarations |
| 73 | port-basalt-glm-kv-int8 | `1a01f90bf` | MERGE-WITH-NITS | 12-08 | port-basalt-glm-kv-int8: ALREADY-HAVE - basalt PR 1556's --kv int8 for GLM 5.3 Flash is in this... |
| 74 | port-idx-fp16-rope-lazy | `af69a6328` | MERGE-WITH-NITS | 12-08 | port-idx-fp16-rope-lazy step 1: the API and the sizing, from PR #8319 (Strata) - SAGUARO_IDX_FP16's... |
| 75 | port-ds4-decode-graphs | `c705bea99` | MERGE-WITH-NITS | 12-08 | Port project-maya#1590: DS4 decode windows as CUDA graphs (SAGUARO_DS4_GRAPHS, opt-in, off) |
| 76 | port-ds4-layer-yield | `10784bfed` | MERGE-WITH-NITS | 12-08 | port-ds4-layer-yield step 1: the model side, from PR #1390 (upstream ce1a0d426, ported) -... |
| 77 | port-basalt-sizing | `a8cd64ec0` | MERGE | 12-08 | REPORT-port-basalt-sizing.md (added with -f past the shared info/exclude REPORT-*.md rule, the... |
| 78 | port-basalt-draft-costing | `ffd99eaf7` | MERGE-WITH-NITS | 12-08 | draft policy: basalt's calibrated acceptance bins and DraftRule's survival blend, behind two... |
| 79 | port-basalt-drafter-graphs | `1e4186246` | MERGE-WITH-NITS | 12-08 | REPORT-port-basalt-drafter-graphs: the task's report - basalt PR 1515 ("capture the drafter's... |
| 80 | port-maya-1045 | `e28549027` | MERGE | 12-08 | port-maya-1045 step 2: the docs, from PR #1045 (upstream 23500accb, ported). docs/SETTINGS.md's... |
| 81 | port-gu-nt512 | `fdef37424` | MERGE-WITH-NITS | 12-08 | port-gu-nt512 step 1: the Strata c0120dde4 port - 16-warp (NT = 512) variants of the expert gate/up... |
| 82 | port-hy4-lend | `14919f772` | MERGE-WITH-NITS | 12-08 | port-hy4-lend step 1: hy4_lend.hpp and its host test, from PR #1432 (upstream 55d67f2d1 +... |
| 83 | port-poly-basinkv | `aca74fd8c` | MERGE-WITH-NITS | 12-08 | port-poly-basinkv step 1: the BasinKV sparse KV offload subsystem itself, from PolyStrata (top-10... |
| 84 | port-glm-hc3-deadlock | `cd8cd5461` | MERGE-WITH-NITS | 12-08 | port-glm-hc3-deadlock step 1: the cooperative launch's HIP mapping (upstream 7dfbda196, PR #1545,... |
| 85 | port-maya-1166 | `f4f80f2d3` | MERGE-WITH-NITS | 12-08 | port-maya-1166 step 1: SuffixDrafter's restart()/same(), from PR #1166 (upstream 0870cccd4, ported;... |
| 86 | port-poly-hip-gdn-scan | `babceb61e` | MERGE-WITH-NITS | 12-08 | port-poly-hip-gdn-scan: the manager's card-window script scratch/port-poly-hip-gdn-scan/run.sh... |
| 87 | port-poly-stage-next | `f97f63c20` | MERGE-WITH-NITS | 12-08 | REPORT-port-poly-stage-next: PR 538 + 837329d59 (up-poly-1207 top-10 item 9, --stage-next... |
| 88 | port-poly-qwen4-fusion | `3859576e7` | MERGE-WITH-NITS | 12-08 | port-poly-qwen4-fusion: REPORT - item 1 (Qwen4 decode + DFlash2 fusion set, PolyStrata... |
| 89 | i4-bench-quiet | `0af1ca3d0` | MERGE-WITH-NITS | 12-08 | i4-bench-quiet 1: --bench's quiet check notes a small GPU holder instead of refusing it (issue #4:... |
| 90 | port-strata-mixed-pack-t4 | `290c025fb` | MERGE-WITH-NITS | 12-08 | port-strata-mixed-pack-t4: report - cited item does not apply as a port |
| 91 | port-strata-mtp-vram | `918f42b88` | MERGE-WITH-NITS | 12-08 | port-strata-mtp-vram step 1: the MTP start's VRAM reserve computed from the chunk, the context and... |
| 92 | port-poly-indexer-tiled | `c563d7589` | MERGE-WITH-NITS | 12-08 | port-poly-indexer-tiled: the manager's card-window script scratch/port-poly-indexer-tiled/run.sh... |
| 93 | port-maya-941-metal | `bb67b9249` | MERGE-WITH-NITS | 12-08 | port-maya-941-metal step 3: the docs, from PR #941 (upstream dcd947c02, ported) - docs/SETTINGS.md... |
| 94 | port-strata-dflash2-hip | `80e0dba21` | MERGE-WITH-NITS | 12-08 | REPORT-port-strata-dflash2-hip: the task's report - Strata PR #8605 (dflash2 q4_lite geometry on... |
| 95 | p40-port-audit | `4cbae8c3e` | MERGE-WITH-NITS | 12-08 | REPORT-p40-port-audit.md: the 1.3.6 port branches against Pascal sm_61 (the P40) - read-only audit... |
| 96 | i4-setup-find-models | `415f8b3d2` | MERGE-WITH-NITS | 12-08 | setup: find the models outside the default folder before offering a download (issue #4) |
| 97 | port-maya-960 | `25c812538` | MERGE-WITH-NITS | 12-08 | port-maya-960 step 2: the docs rows, from PR #960 (upstream c8c934cca + 34e45f68b, ported) -... |
| 98 | port-basalt-gate-expf | `024750af0` | MERGE-WITH-NITS | 12-08 | port-basalt-gate-expf, 1/2: the fused GR read's and the pending control-vector write's gate take... |
| 99 | win-check-gnu-ext | `8055342a6` | MERGE-WITH-NITS | 12-08 | win-check-gnu-ext: win_syntax_check.py: the GNU-extension -Werror flags and a __builtin_ scan for... |
| 100 | kvp-glm | `a83ff7c95` | MERGE-WITH-NITS | 12-08 | kvp-glm step 2b: the consumers' give-backs the relief walks - the expert RAM tier's on-demand piece... |
| 101 | kvp-ds4 | `f63dbc1f3` | MERGE-WITH-NITS | 12-08 | kv-priority ds4: a growing conversation's K/V takes from every evictable cache before the take... |
| 102 | port-poly-draft-head | `63b781a18` | MERGE | 12-08 | port-poly-draft-head 1: the 2-bit draft-head kernels (SAGUARO_MTP_HEAD2), ported from PolyStrata's... |
| 103 | port-card-batch | `166a1c6d3` | MERGE-WITH-NITS | 12-08 | port-card-batch fix M1: TestRealRepo degrades to a SKIP on any checkout without this repo's local... |
| 104 | kvp-ling | `d938045ce` | MERGE | 12-08 | kv-priority: Ling's elastic K/V grow takes from the parked conversations' caches before the expert... |
| 105 | arch14-d-cpu-dispatch | `869abe81d` | MERGE-WITH-NITS | 12-09 | arch14-d: runtime CPU dispatch design - docs/design/arch14/D-cpu-dispatch.md (per-ISA TUs + one... |
| 106 | arch14-d-platform | `76972bd08` | MERGE-WITH-NITS | 12-09 | arch14-d-platform: D-platform.md - the 1.4 phase 1 design for the one platform layer every engine... |
| 107 | kvp-ik2 | `f67657eb9` | MERGE | 12-09 | kvp-ik2: the parked conversations' RAM relief - Table::evict_for (Ken 12-07 RULE memory:... |
| 108 | finish-length-check | `cae0e6633` | MERGE-WITH-NITS | 12-09 | serve: record the engine's finish when the token checks never set one (a batch slot the engine... |
| 109 | ik2-hip-moe-combine | `4465bd798` | MERGE | 12-09 | ik2_kernels_test's moe_rows_combine check: the tolerance scales with the terms' magnitude, as the... |

## Skipped (with reasons)

Named skips from the passed/unpassed set:

- `q1-burst-b-attn` - **design docs only, the plan names it**: its MERGE review covers a design doc
  for burst attention; the implementation rides `q1-burst-b2` (merged, #70), whose review covers
  burst-a + burst-b-attn + burst-b1 + b2 together.
- `q1-b2-qwen4-batch-cap` - review verdict **FIX-FIRST** (one stale test red on HEAD), no FIX-REPORT:
  not passed. The fix is a one-line test update; a re-review is a small follow-up.
- `q1-d2-divergence` - review verdict **FIX-FIRST** on an **empty branch** (HEAD == merge base, no
  work commits): nothing to merge.
- `q1-int-135d` - **superseded**: its one unique commit (the stall-gate `build_prompt` int cast) is
  already in 1.3.5 as `5172c5b1f` (landed on q1-int-135e); the merge would be empty.
- `q1-audit-135` - **superseded / empty**: its `docs/SETTINGS.md` fix is byte-identical to the tree's
  (landed via `dcec8b97a` on q1-int-135e); the rest of its diff is REPORT/REVIEW files that never
  enter the tree.
- `q1-rc135-cardplan` - **empty merge**: its whole diff is FIX-REPORT/REPORT/REVIEW-RESULT (the
  drivers are untracked under `scratch/` by design); none of it may enter the tree, so the merge
  would carry nothing. Its card drivers stay where rc135-cardplan left them (that branch's report).
- `q1-x7-glm-batched-decode` - **subsumed / already shipped**: an ancestor of `q1-x7b-glm-rows-fix`
  (X7's own fix round); x7b is runtime-skipped below (#34, the X7/X7B batched-rows feature already
  shipped in 1.3.2), so x7's content is in the tree already.
- `q1-n3-gemma4` - **superseded by `q1-n3b-gemma4-refs`** (merged, #26): n3b keeps n3's roadmap
  byte-identical at `ref/ROADMAP-gemma4.md` ("kept in git for the diff"), revises the root copy
  against the seeded ref trees, and carries every file n3 adds (ref/gemma4/*, the ref REPORT copies).
- `q1-u92-merge` - **subsumed / deferred with u92b**: an ancestor of `q1-u92b-ik2-port`; u92b is
  runtime-skipped below (#28, needs a re-port onto HEAD's ConfRecord refactor), so u92-merge's content
  rides with that deferral on the branch ref.
- `q1-mp4-metal-parallel-p1p2` - **subsumed / deferred with mp5**: an ancestor of `q1-mp5-metal-yarn`,
  which is runtime-skipped below (#15, needs a re-port onto the rewritten Metal window and the new
  serve layout); mp4's content rides with that deferral.
- `q1-q36-p01-text` - **obsolete**: the Qwen3.6 text work; the tree removed the Qwen3.6 engine at 1.3.0
  (d9fb15b53), and the `q1-q36-p2-saves` / `q1-q36-p3-pause` / `q1-q36-p5-pictures` branches that would
  carry it are all runtime-skipped below (#30 / #27 / #22) for the same reason.

### Runtime skips (discovered while merging the 109 above, 29)

Of the list, **80 merged and these 29 did not.** Unlike the named skips above, these ARE among the 109
- admitted by the reconstruction (CARD-BATCHES.md being missing) and only revealing themselves at merge
time. Two groups; the full per-branch merge-attempt analysis was recorded during the merge and is
condensed here (REPORT-int-136.md and `scratch/skips-runtime.txt` carry the detail). The branch refs
carry all 29 for a scheduled re-port.

**Cannot merge without redesign / rework (10) - the plan's skip category:**

- `q1-s8-ds4-park-offthread` (#9) - wires its park-offthread design into ds4_main.cpp's OLD inline
  `struct Slot`; HEAD's bl11 refactor moved the slot table into ds4_slots.hpp (`SlotRec`/`SlotTable`,
  new states), 10 conflict hunks, and ds4_model.cu's 342 cleanly-merged lines expect the branch's slot
  API, so taking HEAD alone breaks the DS4 build. A re-port onto SlotRec/SlotTable, not resolution.
- `q1-mp5-metal-yarn` (#15) - 38 commits of Metal parallel decode against the 12-01 tree, which has
  since rewritten the same subsystems (window.cpp +1605 tree vs +622 branch, 34 hunks; generate.cpp
  +3846 vs +103); it also modifies serve/server.py, which the tree DELETED (3b064de7d made
  serve/qfn_engine.py the source) - a modify/delete conflict whose resolution is a re-port.
- `q1-q36-p5-pictures` (#22) - Qwen3.6 picture/vision support; the tree removed the q36 strata engine
  at 1.3.0 (d9fb15b53) and no longer offers Qwen3.6, so its engine changes target deleted files and
  its serve/setup changes re-introduce a dropped subsystem. A re-add, not a merge.
- `q1-x13-qfn-poly-gains` (#24) - the headline gain (staged-expert size-class split) is wired into
  q36_engine.cu, deleted at 1.3.0; the separable second gain (stream-stage) is welded to it across
  NOTICE/CMake/DIVERGENCE, so splitting is rework the MERGE-WITH-NITS review never approved (and the
  gain is unmeasured).
- `q1-q36-p3-pause` (#27) - the Qwen3.6 pause serve wire; the tree removed engines/qfn/src/qwen35/ at
  1.3.0, so its engine wire is orphaned and its test reads deleted files by path; its transferable
  serve value (the control-line rule) already landed via 4e9c01d33.
- `q1-u92b-ik2-port` (#28) - ports AMD RDNA into ik2 on the 12-02 base where ik2's conf-window is
  inline; HEAD refactored it into a `ConfRecord` class, so the ~35 hunks are deep semantic
  divergences - a re-port onto ConfRecord. Opt-in (default off), so deferring is low-risk; bl46/bl47
  are the newer authoritative ik2 AMD kernel work and do not depend on it.
- `q1-p4-priority-reads` (#29) - priority-aware prompt reads with three reviewer-flagged standing
  blockers (F2 the scheduling `decide()` has no shipped call site, F3 the OFF path is not
  byte-identical - an ungated model-id suffix rewrite, G the CHANGELOG misdescribes the code) and its
  serve call site is written against `_load_by_name`, which the tree's F11 refactor removed. Not
  suitable for an unattended merge; the blockers are owner decisions.
- `q1-q36-p2-saves` (#30) - stale, cut before the Qwen3.6 removal; its base predates d9fb15b53 and its
  core is +676 lines in the deleted q36_engine.cu - a delete/modify conflict where taking the branch
  would RE-ADD the removed driver. Stacked, so no independently-mergeable subset.
- `q1-i8-kld-qwen4-arm` (#37) - adds a KLD accuracy arm measuring the `saguaro-qfn-qwen4` build that
  HEAD removed (Qwen4 consolidated onto `saguaro-qfn`), so the arm would reject every HEAD config;
  pointing it at saguaro-qfn is a redesign of the tool.
- `q1-kvp-ds4` (#101) - the DS4 KV-relief port reads the `slot_bytes_` member HEAD deleted (ExpertStore
  restructured to per-class `cls_[]` sizes, variable-size chunks, `shrink(bytes)` returning a chunk
  count), so the merge cannot compile and the branch's accounting presumes a uniform chunk size HEAD no
  longer has. Correct integration is a re-port onto HEAD's store, verifiable only with a GPU build.

**Redundant / already shipped / empty merge (19) - reconstruction artifacts:** their content is
already in HEAD (shipped in 1.3.2/1.3.5 or landed via other merges), so the merge would be empty or
would revert HEAD. The list was reconstructed without CARD-BATCHES.md, so these already-shipped
branches entered the 1.3.6 list by reconstruction error. No action needed; the refs carry the wiring.

- `q1-x7b-glm-rows-fix` (#34) - the X7/X7B batched-rows feature (SAGUARO_GLM_ROWS_ELASTIC/_GROW)
  already shipped in 1.3.2 (CHANGELOG bullet + glm_multi.cu kv_ctl_ring); HEAD is newer in all 3
  differing files (it retries a failed copy the branch does not).
- `q1-f11-wrong-model-answers` (#36) - the F11 wrong-model fix already shipped in 1.3.2 (CHANGELOG +
  server.py `_model_gate`); HEAD is newer/refined in all 6 conflicting files; resolving to HEAD is
  empty and the branch side reverts HEAD.
- `q1-i6-vision-qwen4-pretokenizer` (#38) - the Qwen4 pre-tokenizer rewrite (qwen4 to the qwen35 pin)
  is already in HEAD (9abd4ab85 + df19d185e); the merge was empty.
- `q1-f10-parallel-restores` (#39) - F10 parallel-restores already shipped in 1.3.2 (CHANGELOG +
  session_dir.hpp/cpp, with refinements the branch lacks - a fetch_inflight_ queue addressing the
  branch's M1 finding); resolving 24 hunks to HEAD is empty.
- `q1-bl25-glm-sm61-audit` (#43) - empty merge; the real changes are already in HEAD.
- `q1-int134b-repeatable-env` (#55) - empty merge; the real changes are already in HEAD.
- `q1-up-strata-1207` (#64) - empty merge; report-only (upstream intake survey), already in HEAD.
- `q1-up-basalt-1207` (#65) - empty merge; report-only, already in HEAD.
- `q1-up-maya-1207` (#67) - empty merge; report-only, already in HEAD.
- `q1-up-poly-1207` (#69) - empty merge; report-only, already in HEAD.
- `q1-ple-disk-stalls` (#71) - the only commit not in HEAD is the re-review (REVIEW-RESULT.md, never
  merged); all 13 code commits are already ancestors; feature verified in HEAD (ple_auto.hpp,
  io_prio.hpp, the --ple-io auto default).
- `q1-port-basalt-glm-kv-int8` (#73) - empty merge; ALREADY-HAVE (basalt PR 1556's --kv int8 for GLM
  is in the tree).
- `q1-port-basalt-sizing` (#77) - empty merge; report-only, already in HEAD.
- `q1-port-basalt-drafter-graphs` (#79) - empty merge; report-only, already in HEAD.
- `q1-port-poly-stage-next` (#87) - empty merge; report-only, already in HEAD.
- `q1-port-poly-qwen4-fusion` (#88) - empty merge; report-only, already in HEAD.
- `q1-port-strata-mixed-pack-t4` (#90) - empty merge; report-only (the cited item does not apply as a port).
- `q1-port-strata-dflash2-hip` (#94) - empty merge; report-only, already in HEAD.
- `q1-p40-port-audit` (#95) - empty merge; read-only audit report, already in HEAD.

Unreviewed candidates (the plan's "review PASSED" filter fails them - no `REVIEW-RESULT.md` on the
branch or anywhere in its own history; their content stays on the branch refs): the 85 below. Notes
inside the list: the four `-rebase` branches supersede their originals (both halves unreviewed);
`q1-burst-b1` is also subsumed by `q1-burst-b2`. The arch14 implementation branches (build-flags,
deps, handshake, d-handshake, gpuless-ci, plan-draft) are unreviewed while their design siblings
merged - the 1.4 phase-1 design docs are in the tree via the arch14 design branches, the code is not.

## Appendix - unreviewed q1-* branches, not ancestors of 1.3.5 (85)

- `q1-a1-engine-parity` (c2545e56b, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-a1-parity-audit` (1ac1bd265, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-build-flags` (f68565c21, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-deps` (526bc4626, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-d-handshake` (1a7f0d852, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-gpuless-ci` (4c585c022, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-handshake` (43901f086, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-arch14-plan-draft` (b83f44112, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-b2-qwen4-batch-cap` (2ab1f11d1, 7 unique commits) - review verdict FIX-FIRST (one stale test red on HEAD, production code sound), no FIX-REPORT on the branch: not passed; the fix is a one-line test update, a re-review is a small follow-up.
- `q1-bl10-bg-writer-helper` (1a9d9b1bc, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-bl37-ik2-attn-window` (b19a57e0a, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-bs1p1-fix` (603b5f14d, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-burst-b1` (d2fc8cef8, 9 unique commits) - unreviewed (its REVIEW-RESULT was dropped in-branch); also subsumed: an ancestor of q1-burst-b2, which is merged.
- `q1-c5-changelog-1214` (2f4090938, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-card-burst-price` (d51a09b80, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-card-slot-alone` (0a00fc657, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-cfg-legacy-env-warn` (a748ad65f, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-d2-divergence` (9dc71b050, 1 unique commit) - review verdict FIX-FIRST: the branch is empty (HEAD == merge base, no work commits); nothing to merge.
- `q1-d5-fair-decode-docs` (c6099f49f, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-evict-skip-other` (d449362b4, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-f4-picture-identity` (ea4d49e6f, 9 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i3b-setup-all-gpus-rebase` (5c4e7e2ea, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i3-setup-all-gpus` (541447207, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i4-mmq-direct-verify` (8a959fa85, 13 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i4-sweep-fixes` (deb36f78b, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i7b-report-bench-log-rebase` (58bcaabaa, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-i7-report-bench-log` (1d06bb6f6, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-k3-qwen4-mmq-direct` (ddbed9634, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-k4-glm-hip-start` (8d5465e21, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-k5-qengine-survey` (68d33f147, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-kq-lib-rename` (6837d0d98, 6 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-kvp-hy4` (24303f393, 7 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-kvp-mm3` (1d8376c91, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-m1-ik2-metal` (50c634e52, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-m2-qwen4-monitor-facts` (cabd0b9eb, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-mac-smallm-matvec` (b44f9f00a, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-mp4-metal-parallel-p1p2` (d088540b0, 21 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-n1-model-names` (b31029120, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-nhs-other-engines` (afcf649b8, 9 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-notes-135-draft` (cf9796aff, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p124r-night-fixes-review` (35c06fff2, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p124y-heap-crash` (c82947501, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p125b-ik2-vram` (184e91b4b, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p125c-glm-mem` (c2fabd284, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p125p-relief-log` (6e1eaa597, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p125r-save-swap` (640100de0, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p126b-readme` (144bec5d1, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p1-restore-off-serve-thread` (b52cdecb6, 19 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p2-concurrency-above-8` (f29771de7, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-p4-crash-trace-page-all` (a96a3ffc3, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-basalt-memhold` (17c1e1251, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-basalt-robustness` (64f5977b1, 7 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-hip-int8-prefill` (e8ed6db3a, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-hip-kv-graphs` (6dd3c282a, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-ling-topk` (cb5e716c6, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-maya-630` (be9925c2a, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-ple-reader-lock` (4bc50970d, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-poly-batchmtp-prefix` (591e41cda, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-poly-defect-audit` (ff2e8b2b7, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-poly-hip-gdn-mma` (5c08342c7, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-poly-looped-sidecar` (fc0dcca19, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-qwen4-toolcall-serve` (abe591cbb, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-port-strata-c1-drafting` (0abd52eac, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-pr-eval-upstream` (36899c82c, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-q36-p01-text` (ba4ba0aad, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-q5b-split-pictures-rebase` (e6b1f6419, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-q5-split-pictures` (7f775ba56, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-r1-amd-ds4mm3` (9820d8222, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-r2-restore-review` (46bf5e96d, 3 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-r2-upstream-prs` (f350c8340, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-r3-pr952` (5946eab9f, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-r9-release-notes-126` (d3a2075fb, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-s2-ling-launches` (030348104, 7 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-setup14-ux-inventory` (82d0e25eb, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-shutdown-inflight` (a6c433517, 8 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-sup-selftest` (916b58ac5, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-sup-selftest2` (e3da2f8d7, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-t4-qwen4-fit-compiled` (502e96cbb, 2 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-u1b-supervised-update-rebase` (eedc5b395, 18 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-u1-supervised-update` (cde3213b3, 20 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-u2b-setup-parity-gaps` (2f33c8896, 4 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-u2-env-drop-old` (ef4ab5a7d, 1 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-u5-saguaro-data-lowercase` (0332c209b, 5 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-v1-vendor-ggml` (4f69741d5, 11 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.
- `q1-v2-one-ggml-pin` (7b60a31ed, 16 unique commits) - no REVIEW-RESULT.md on the branch or in its own history: unreviewed, not passed.

## Conflict forecast (merge-tree pre-test at the base tip)

`git merge-tree --write-tree` of each candidate against the base tip (before any merge): 64 clean,
45 with conflicts. The hard clusters, resolved per the plan's "keep BOTH sides' intent" rule at merge
time (this forecast shifts as merges land - it is a forecast, not a record):

- **q1-u92b-ik2-port**: 10 files incl. `src/ik2/ik2_main.cu` (+1273 lines on the 1.2.9-era base vs
  the tree's newer ik2) - the ik2 `.inc` files it adds are the ancestors of bl46/bl47's; int-135's
  precedent applies (bl46's `ik2_rdna_iq.inc` is authoritative, bl47 appends its rg include).
- **q1-mp5-metal-yarn** (and its subsumed predecessor mp4): the Metal parallel series touches
  `engines/qfn` broadly incl. `serve/qfn_engine.py` - in THIS tree `serve/qfn_engine.py` is its own
  source (the extractor and `engines/qfn/serve/` were removed by a9-deletions-2; int-133's report
  records it), so the generated-file rule is moot and the file merges as any other.
- **the q36 series** (p2/p3/p5) and **q1-x13-qfn-poly-gains**: stacked/overlapping edits to
  `engines/qfn/src/qwen35/q36_engine.cu` + CHANGELOG + DIVERGENCE - sequential resolution.
- **q1-f10-parallel-restores / q1-f11-wrong-model-answers**: `engines/qfn` session/generate + serve.
- **the port batch**: NOTICE.md / docs/SETTINGS.md add-adds (union), plus `q1-port-basalt-draft-costing`
  (generate.cpp, draft_policy), `q1-port-idx-fp16-rope-lazy` (layer.cpp), `q1-port-mmap-page-bound`
  (expert_source.hpp), `q1-port-strata-mtp-vram` + `q1-port-basalt-gate-expf` (SETTINGS/NOTICE) - the
  two merges port_batch.py had BLOCKED (glm-hc3-deadlock's hip_compat vs ds4-decode-graphs's,
  strata-mtp-vram's SETTINGS.md vs strata-c1-drafting's) are between branches here: strata-c1-drafting
  is UNREVIEWED (not merged), glm-hc3-deadlock vs ds4-decode-graphs resolve at merge time.
- CHANGELOG.md / NOTICE.md / docs/SETTINGS.md / docs/MODELS.md / docs/DIVERGENCE.md conflicts are the
  bulk of the rest: union under the new "### Saguaro 1.3.6 (unreleased)" section (created above 1.3.5's
  rc1 section before the merges start); each branch's lines that sat under 1.3.5's section move there.

Report/REVIEW/FIX-REPORT/PLAN files: never taken into the tree - `git rm` in the merge that carries
one (the house pattern: 6138a04be, cdbbb08c7, 93a436141, 2db60fd41); their content stays on the
branch refs and is cited from there.
