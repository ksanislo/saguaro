# REVIEW-RESULT.md - review of `git diff 52b91c6c884fdd78a826e1fc7e44e1294f7f45e5..HEAD` (bl48, Inkling 2 confidence drafting)

MERGE-WITH-NITS

Reviewed against PLAN-bl48-ik2-confidence-drafting.md and REPORT-bl48-ik2-confidence-drafting.md.
Run here (CPU-only, one at a time): `g++ -std=c++20 -O2 -Wall -Wextra` rebuild of
tests/ik2_conf_window_test.cpp from the committed source - clean, `ik2_conf_window_test: ok`,
rc 0; the CMake-built scratch/build-bl48-cuda/ik2_conf_window_test - ok, rc 0;
`make saguaro-ik2 ik2_kernels_test ik2_conf_window_test` in that build dir (sm_75,
MAYA_GGML_DIR=scratch/llamacpp, both inside the worktree) - recompiled ik2_main.cu.o and
ik2_kernels_test.cu.o, linked all three targets, no errors. No GPU, engine or HIP run (this host
has no ROCm); those are the manager's, listed at the end. Nothing outside the worktree read or
written; only this file written, and committed.

## Findings (by severity)

No correctness bug, no default-ON behaviour change, no lock/thread/stdout hazard, no secret and no
out-of-repo path found. The port is faithful to the upstream diffs the coder left in scratch/
(e2981325a's kernel side and rule, 4290624a4's REST, 41eba0443's TRUST and PFX_WIN, ccbdcbb73's
warm start and take-over) apart from the adaptations the report records. Nits:

1. NIT (low) - src/ik2/ik2_main.cu:8631-8636: `pays()` prices a window at `c[b]` while `choose()`
   (:8623) and `pick()` (:8769) price it at `wc(b)` (:8817). After `split` (POLICY=prob, post
   handover) `c[b]` is the window alone, so `pays(kBlockMax)` in the BACKOFF gap update (took_spec
   :8667, took_conf :8845-8860) underprices a window step by the drafter's `c_draft` and biases the
   gap toward probing more often. Decision-only and opt-in; upstream's `took_conf` carries no gap
   update at all (scratch/up_conf_section.cu:187-197), so the inconsistency is inside the port's
   own addition. Price `pays()` at `wc(b)`, or note the choice.

2. NIT (low) - src/ik2/ik2_conf_window.hpp:55-62: `learned()`'s `n >= kConfBins * low` lets a bin
   holding exactly a tenth of the judged drafts pass with under `learn` of them, while the comment
   (:52-54) and docs/SETTINGS.md:286 say "every bin that holds a tenth of the judged drafts or more
   has LEARN of them". Boundary edge only (an exact-tenth bin); the expression is identical to
   upstream's (scratch/up_conf_section.cu:36-43), so this is a faithful port and a doc-vs-edge
   nit, not a porting error.

3. NIT (low) - src/ik2/ik2_main.cu:9708-9745: the PFX_WIN block returns before the chunk path's
   expert-time instrumentation (the `t_exp +=` sites, e.g. :9993, :10350), so `t_exp` stays 0 for a
   PFX_WIN prompt and the prompt-stats line (:16595) under-reports expert time. Cosmetic, opt-in;
   the tokens are unaffected.

4. INFO - PFX_WIN's stale final-tap rows, disclosed as the report's open question 2, are real and
   accurately described: `fast_block_launches` returns at `out_mode == OutMode::kNone`
   (src/ik2/ik2_main.cu:7989) before the final-tap copy (:7997-7998), so for a 9..96-token prompt
   the moved final-tap-plane rows of every position before the last window hold prior content. The
   drafter's context for those positions then mixes a stale final hidden - draft acceptance on the
   first answer after such a prompt can degrade - while the target's answer cannot move (the verify
   is exact). Upstream's own shape (scratch/41eba0443.diff:82-84 identical); the manager's `pfx`
   arm is the measurement, and the report says so.

5. INFO - coverage boundary: tests/ik2_conf_window_test.cpp exercises the pure decision (the
   header's conf_bin/q/judged/learned/conf_choose, src/ik2/ik2_conf_window.hpp:24-80; the 42
   assertions the report counts, counted and passing). The SpecCtl wiring (conf_live
   src/ik2/ik2_main.cu:8820-8841, took_plain's gated rescale :8641-8646, took_conf :8845, the
   serve loop :16352-16391) and the kernel conf arm (src/ik2/ik2_kernels.cu:5913-5944,
   tests/ik2_kernels_test.cu:3346-3398) need a card or the engine and are left to the manager -
   the plan's own split ("a CPU test of the window decision ... in tests/"; the card batch after).

## The brief's checks, and how each came out

- Correctness. Kernel: `g_argmax_v` grows to 3*1024 with the LSE partials at rows 1024..2047 and
  2048..3071 (src/ik2/ik2_kernels.cu:5680-5684); every writer stays in its region - `argmax_rows`
  bounds `r * B + b < n_rows * B <= 1024` (src/ik2/ik2_kernels.cu:8596-8597), the gemv kernels'
  `B <= 512`, so no overlap and `g_argmax_i`'s 1024 rows are untouched. The per-thread online LSE
  (src/ik2/ik2_kernels.cu:5868-5876) gives every thread with a column `lsum >= 1`, so the merged
  `s >= 1` and `conf` lands in (0, 1] (the `fminf`/`s > 0` guards at :5943 are belt-and-braces);
  the sampled draft's noise is taken off with the same key (salt, `par[0] + pos_off`, token) the
  part kernel used (:5866-5867 vs :5937-5941); the tie rule (`argmax_better`) matches
  `argmax_final_kernel` (:5946-5954), so `argmax_conf_kernel`'s `idx` is the token taken.
  `want_conf` is a kernel argument - uniform across the block - so the `__syncthreads()` at
  :5917 cannot diverge, and `MAYA_SHARED(cm/cs, 128)` matches the 128-thread launch (:8634). The
  score expression is algebraically the base's (`lt + noise` vs the old inline product), so the
  drafts' tokens do not move with conf on. Drafter: the conf pointer is passed only in the `fold_q`
  branch (src/ik2/ik2_draft.cu:1051-1054), the copy-back and `gives_conf` carry the same
  `want_conf && fold_q && !shortlist` condition (:1061, :1108), `conf`/`conf_h` are sized `kBlock`
  against `proposals <= kBlock - 1` (:846-847), and `propose` reports -1 where none (:1103-1105);
  `destroy` frees `conf_h`. Host: `conf_on` is re-gated on `adapt && drafter && g_drem.dev < 0 &&
  gives_conf` (src/ik2/ik2_main.cu:15790), so a remote or shortlist or f16 drafter runs by_pos.
  Serve loop: the conf path drafts first, lets the rule choose, and hands both the drafts and the
  confs to `spec_step` (:16352-16391); `tp0` (:16412) is after the conf path, so the plain step's
  `lam_add(1.0, dt + c_td)` and `trust_add` charge the drafter step once, not twice; `K >= 1`
  always (`room >= 2`, `wmax` clamped 2..8); `c_cf`/`c_dr` are filled before any read. Upstream
  fidelity spot-checked against the scratch/ diffs line for line (the rule, the record, the take-
  over, REST's 0.97/0.03 balance and -0.15 guard, TRUST's 12/48/768 stretch logic, PFX_WIN's
  window-and-tap-move loop) - all match, with the report's documented adaptations (SAGUARO_* names,
  no `ids`/draft-vocab, no SPEC_LOG/`handed`, no 95a8c39e8 block reuse, `want_conf` gated on
  POLICY=prob, `took_conf` keeping this tree's backoff gap update, PFX_WIN under this tree's
  block-path gate).
- Behaviour with the feature OFF unchanged. With every new switch at its default: `want_conf`
  false (src/ik2/ik2_draft.cu:848-855 reads POLICY=prob only) - no LSE partials, no conf kernel,
  no copy; `conf_policy`/`conf_on` false - `conf_live` returns at once (src/ik2/ik2_main.cu:8821),
  the serve loop's conf block never runs; `split` false - `wc(b) == c[b]` (:8817), so `choose()`
  and `pick()` do the base arithmetic; `cf` null - `took_spec`'s record/lam block skipped (:8660);
  `took_plain`'s rescale gated `conf_on && !plain_meas && !warm` (:8641) - the by_pos default keeps
  its base arithmetic; REST/TRUST/PFX_WIN read 0. What runs additionally is host-side bookkeeping
  only (the `lam` rate's decayed sums at :16386/:16434, the `own_cf` -1 fills :16377-16378,
  `begin()`'s rest resets :8690-8691) - inert, as the report discloses: `lam()` is read only by
  `choose_conf`, which only the conf path calls; `trust_add` returns at `!trust_on`. No decision,
  token or kernel launch differs.
- Locks, threads, stdout. No new lock, mutex, atomic or thread anywhere in the diff; SpecCtl stays
  single-threaded (the serve loop) as before. No new engine stdout: the only added printfs are the
  CPU test's own (tests/ik2_conf_window_test.cpp:17/25/136); the serve loop's token prints and the
  window-check line are untouched, so no interleaving question arises.
- Generated file. `git diff` over serve/ and engines/ is empty - serve/qfn_engine.py and its
  generator are not touched, so the source-plus-generator rule is not engaged.
- Tests that really exercise the change. See finding 5: the CPU test covers the pure decision and
  passes (42 assertions, counted); the kernel test's conf arm compiles for sm_75 here and is the
  manager's to run; the build of all three named targets is current and links clean.
- No paths outside the repo, no secrets. No absolute path or credential in any changed code, test
  or doc; the only absolute paths in the diff are inside REPORT's manager-batch commands
  (/opt/rocm, /tmp/ik2-bench logs) - instructions for the card host, which the plan requires the
  report to carry. The build's GGML dir and the builds themselves are inside scratch/.
- The report's own audits verified. The hunk map holds: no hunk touches `fast_token`
  (src/ik2/ik2_main.cu:7193), `exact_rows` (:7391), `fast_block` (:8022), `block_rollback` (:8075),
  `spec_step`'s verification body (:9044 on) or the chunk path (:9745 on); `argmax_gemv_i8` has one
  engine caller (src/ik2/ik2_draft.cu:1053); `spec_step` verifies through `fast_block` directly
  (:9071/:9080), so PFX_WIN (which lives in `forward`) cannot reroute a verify window. The report's
  file:line anchors spot-checked (~20 of them, including the SETTINGS.md rows at docs/SETTINGS.md:
  285-288 and CMakeLists.txt:1390-1392) are accurate. The manager-batch commands reference real
  tooling: bench.py's --build/--gpus/--ctx/--depths/--gen/--label/--arg/--env/--out exist
  (tools/ik2/bench.py:104-114), and the prompt driver's Engine/env_for/chat_prompt/gen API matches
  tools/ik2/t4_check.py:52-109 and tools/strata_tokenizer.py:358/492. The 9 pre-existing warnings
  are not independently re-audited (that needs a clean rebuild); the incremental build here
  produced no error and the report names them.

## GPU / HIP tests left to the manager (none run here, per the run's rules)

1. `ik2_kernels_test` on a card - the new conf arm (greedy and sampled-draft probability against
   the host's doubles) needs a GPU; report item 1 carries the command.
2. The HIP build + `tools/hip_syntax_check.py` on a ROCm host - this host has no ROCm; report item
   2 carries the exact configure/build/check commands (and the AMD warm-start-off note).
3. The policy A/B decode batch (`bench.py` by_pos vs prob vs prob0, solo tok/s + acceptance), the
   three-prompt greedy-identical driver, and the REST/TRUST/PFX_WIN smoke - report items 3-5.
4. `SAGUARO_IK2_WINDOW_CHECK` comparison on any arm - the tree's own exact-window check, in the
   report's item 4.