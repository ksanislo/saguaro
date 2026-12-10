# REVIEW-RESULT-port-batch-window-slots

MERGE-WITH-NITS

## Scope

The brief's range `39e2655b4f..HEAD` is one commit, 71196241f8: `REPORT-port-batch-window-slots.md` (new, 60 lines) -
a NO-COUPLING audit on the plan's else branch ("fix if present with a CPU/unit test or a pure-rule test; else report
why ours is safe (file:line)"). No code, no tests, no build; `serve/qfn_engine.py` untouched (cited read-only,
REPORT:21), so the generated-file rule is not engaged. No locks, threads or stdout (markdown only). No paths outside
the repo in the diff, no secrets. One clean named-path commit - the report force-added past the shared info/exclude
that names REPORT-*.md (its line 28; this file's own pre-added entry at line 957, both read via git check-ignore,
git's own mechanism), the house way per 276ee822a4 / d6a57cf0d0 / abe591cbb - no attribution lines.

## What was checked, and holds

1. **Reason 1 (batch windows structurally never exceed 8 rows) verifies, claim by claim** - every file:line in the
   report re-read at HEAD:
   - `kVerifyMaxT = 8` (engines/qfn/include/strata/kernels/verify_kernels.hpp:21); init validates `max_t` in
     2..kVerifyMaxT and <= cpu::MAXT (engines/qfn/src/core/verify.cpp:837).
   - `batch_rows_error` rejects `S > max_t` (engines/qfn/include/strata/core/batch_rows.hpp:18) and every batch entry
     goes through it: `stage_batch` (verify.cpp:4337-4341) is called by `run_slot_rows` (:4525) and
     `batch_launch_rows` (:4746 - whose own outright `S > 8` gate is at :4739); the Metal branch re-checks `S > 8`
     (:4509). Every caller of `run_slot_rows` / `batch_launch_rows` / `batch_launch` (verify.cpp:4501, :4562, :4627;
     generate.cpp:17240, :18367-18369) reaches one of those two.
   - The fixed-8 arrays are as cited (verify.hpp:449, :456, :513, :666; DeferredWin :545-552; verify.cpp:4730), and
     so are the ones the builders write into: the window builder's rows/tok/pos/first/active/nrow arrays
     (generate.cpp:17133-17137, the break/continue gates at :17175, :17188 holding S at kVerifyMaxT), PGroup's
     tok/pos/dpend (generate.cpp:17619-17631), and batch_groups' Layout (engines/qfn/include/strata/program/
     batch_groups.hpp:101-109, `piped_mtp_layout` clamping max_rows and gs to 8 at :120-121 and the fill loops at
     :141, :147).
   - `slots_in_windows` holds every window at kVerifyMaxT and warns when slots are dropped (generate.cpp:6471-6504;
     the help text at :1239-1240); the piped path refuses a group wider than kVerifyMaxT (generate.cpp:17608-17615);
     the serve side mirrors the cap (PARALLEL_MAX = 8, serve/qfn_engine.py:3972, read-only).
   - Metal caps at kMetalMaxSlots = 3 (engines/qfn/include/strata/program/batch_gate.hpp:14, the rule at :15-21,
     pinned header-only by engines/qfn/tests/program/batch_gate_test.cpp); cpu::MAXT = 8
     (engines/qfn/src/kernels/cpu/kq_avx2.cpp:29); the rule itself is pinned by the CPU test the report cites
     (engines/qfn/tests/core/batch_rows_test.cpp:71, "more rows than the window holds").
2. **Reason 2 (no width-dependent arithmetic in the batch GDN/QSA paths) verifies**: the per-slot-group conv loop
   (verify.cpp:1682-1692) and the default per-slot recurrence from each slot's own state (:1743-1753) are
   width-independent; the commit graph's per-slot loop and its one-row gate (:4127-4128, :4130-4153) likewise. The
   one width-conditioned branch, `te - tb <= 8` (:1729), gates the opt-in SAGUARO_BATCH_GDN_GROUPS=1 fast path, and
   with G == 1 for a batch window (:1287; tb/te = [0, T) at :1306, :1409) and T <= 8 it can never flip on width -
   only the env var decides (the report's reasoning, re-derived). `gdn_step_norm_groups` validates n <= 8 and
   ntok <= kVerifyMaxT and launches the same `gdn_step_norm_multi_kernel` per group's own state[i]
   (engines/qfn/src/kernels/cuda/verify_kernels.cu:1201-1225); GdnGroups' arrays are 8
   (engines/qfn/include/strata/kernels/verify_kernels.hpp:46-52), so neither groups path can overflow. QSA: per-row
   fallback (:2079-2091), chunked-at-8 (:2046-2077, kQsaAttnMaxSlots = 8 at
   engines/qfn/include/strata/kernels/qsa_decode_attn.hpp:54), SAGUARO_BATCH_ATTN_ROWS capped at kAttnRowsMax = 8
   (:2025; qsa_decode_attn.hpp:36). The bitwise pins the report leans on exist and say what it claims:
   batch_rows_parity.cpp cases 1-3 (its header, engines/qfn/src/kernels/batch_rows_parity.cpp:5-8, lists the QSA
   rows pair and the GDN groups pair - window and 1-row commit - each memcmp'd).
3. **The basalt source verifies**: d63c9e5a3 read at scratch/basalt (a fresh clone, remote github.com/jesdga95/basalt,
   the commit an ancestor of the clone's HEAD, scratch/ gitignored at .gitignore:22) - the selection
   `n <= kVerifySegMaxT` became `(v_.batch_rec_ || n <= kVerifySegMaxT)` with the segment clipped
   `std::min(n, kVerifySegMaxT)`, one file, as the report describes; kVerifySegMaxT = 8
   (scratch/basalt/include/basalt/models/qwen4exp/kernels/verify_kernels.hpp:30). The survey classification quoted
   at REPORT:25 matches REPORT-up-basalt-1209.md's top-10 #4 (276ee822a4:125-131, "cannot fire at HEAD's kMaxT=8
   but burst-b1's T=16 would hit it").
4. **An independent sweep of the width-conditioned branches confirms the conclusion** (the report's coverage of the
   sweep is NIT-2): beyond verify.cpp:1729, the branches whose selection varies with window width are the MoE,
   sampling and MMVQ-projection sites - `n > 1` at verify.cpp:1309 (SAGUARO_LFUSE, default off), :2420-2421 (the
   SAGUARO_FUSE_HITS fold - HIP-only, on by default on gfx12, verify.cpp:427-442), :2441
   (native_moe_combine_multi, --native-moe-combine), `n >= 2 && n <= 4` / the IL kernel choice at :1578, :1597
   (SAGUARO_MMVQ_IL, on by default; SAGUARO_QIL Turing-default on non-HIP), and `T > 1` at :3691
   (SAGUARO_SPEC_PROB, default off) - and each is bit-neutral or batch-excluded: the MoE combine selections sit
   between paths the tree pins bitwise-equal (the pinned contract at engines/qfn/include/strata/kernels/native_moe.hpp:10-14
   with native_multi_parity.cpp's memcmp against a host replay; the hits fold's "the add moe_hit_add made in place,
   then the combine as before", native_moe.hpp:20, and combine_topk_vec4_hits' plain += then the same fmaf chain,
   engines/qfn/src/kernels/cuda/native_moe.cu:106-148; the lfuse GATED's "bitwise what shared_expert_multi's sigmoid
   + scale gave", native_moe.hpp:33, engines/qfn/src/kernels/cuda/shared_expert.cu:240); the MMVQ IL quantize writes
   "the same bytes" (verify.cpp:1568-1569) and its kernel selection is pinned for every column count 1..8 by
   mmvq_il_parity.cpp (t_max = 8, "147-verify: 5-8 columns", engines/qfn/src/kernels/mmvq_il_parity.cpp:108, :309;
   5..8 additionally gated per-arch by the measured table - sm_86/89 answer 0, native_mmvq.cu:3560 - plus
   SAGUARO_MMVQ_IL_WIDE); spec-prob's rows are independent by construction (engines/qfn/include/strata/core/
   spec_prob.hpp:23-29, three disjoint Philox counter spaces keyed by the row's own position); `self_commit` excludes
   batch windows outright (verify.cpp:1289); the rest are diagnostics (verify.cpp:2230, :2233, :2647, :2677, :3051,
   :3066) whose `<= 8` guards are constant-true under the cap. No site couples a slot's output bits to other
   slots' rows.
5. **Behaviour with the feature OFF is unchanged**: the diff adds one markdown file; no code path moves, byte-identical.
6. **Generated-file rule not engaged**: serve/qfn_engine.py untouched, no engines/qfn/serve/server.py change,
   tools/saguaro/extract_qfn_engine.py not owed a regeneration.
7. **Tests**: the plan names no test module (its "CPU/unit test or a pure-rule test" is conditional on a fix; there
   is none), so the coder ran none and this review ran none (the brief allows only plan-named modules) - everything
   above is static verification. The cited coverage exists and says what the report claims: batch_rows_test.cpp:71
   (CPU, header-only), batch_gate_test.cpp (CPU, header-only), batch_rows_parity.cpp cases 1-3 (GPU, synthetic).
   The report's GPU list (nothing owed; the optional batch_rows_parity) is consistent with a no-code branch.
8. **The plan's CHANGELOG / NOTICE requirements**: the report-only outcome matches the house's no-code-audit
   precedents - d6a57cf0d0 ("NO CODE CHANGED ... no NOTICE change, no tests owed", report-only commit) and
   abe591cbb (likewise) - neither touched CHANGELOG.md or NOTICE.md, and a user-facing CHANGELOG line for a no-op
   would be false (REPORT:3). NOTICE.md carries no basalt credit at this base and none is owed: no basalt code was
   re-implemented, and the commit body credits d63c9e5a3 (the plan's credit rule attaches to the port, which did not
   happen).
9. **Commit hygiene**: one named-path commit (71196241f8, the report alone), no Co-Authored-By / Claude-Session /
   Assisted-by lines, the long single-line message in the house's style; the force-add disclosed and precedented.
10. **No paths outside the repo, no secrets**: the diff's only file references in-worktree paths; the report's
    external mentions are disclosures (scratch/basalt inside the worktree and gitignored; /data/llm/ref named only to
    record it untouched - see INFO-1). No token, key or credential in the diff or the commit message.

## Findings

### NIT-1 - the report file lacks a trailing newline

REPORT-port-batch-window-slots.md ends without a newline (the last bytes are "t."; git reports "\ No newline at end of
file" on a fresh add). The house fixed the same shape in 30d4ac3c46 (qsa-tc-sm86 L-5) and the docs-win-rtx30 review
flagged it as its NIT-2. Cosmetic.

### NIT-2 - "the only width-conditioned branch" and "no batch path's arithmetic changes with the window width" read tree-wide and are over-broad

REPORT:32 calls `te - tb <= 8` (verify.cpp:1729) "the only width-conditioned choice" and REPORT:37 concludes "no
batch path's arithmetic changes with the window width"; reason 2's heading (REPORT:27) says the same ("no
width-dependent kernel choice"). Within the GDN recurrence and QSA attention - the plan's question and basalt's bug
class - all three hold, and the report's audit of those paths is complete and correct. Tree-wide, though, the MoE/FFN,
sampling and MMVQ-projection sections carry further width-conditioned selections (item 4 above: verify.cpp:1309,
:1578, :1597, :2420-2421, :2441, :3691). None of them couples slots - each is pinned bitwise-equal, row-independent
or diagnostics-only - so the report's conclusion is unaffected. But an audit whose deliverable is "why ours is safe"
should either scope the sweeping sentence to the paths it audited or name the remaining width-conditioned sites and
the pins that make them safe; a reader checking REPORT:37 literally would find the six sites above and have to redo
the bit-neutrality argument itself.

### INFO-1 - REPORT:7 misattributes what the 12-09 survey recorded about /data/llm/ref

REPORT:7 says "/data/llm/ref untouched - it carries no basalt, as that report recorded". The survey
(REPORT-up-basalt-1209.md:22-23, :55, in 276ee822a4) records the opposite about the contents: /data/llm/ref/basalt is
"the local clone", outside the worktree and off-limits under the run brief - never touched, with the fresh clone
replacing it as the source. (The survey's "does not exist ... in any ref" at :21-22 is about the plan's input files
in git refs, a different claim.) "Untouched" and "the fresh clone" match the precedent; "it carries no basalt" appears
nowhere in the survey and contradicts its record. The boundary claims that matter (nothing under /data/llm/ref read;
d63c9e5a3 read from scratch/basalt) are consistent and verified in-worktree. A disclosure wording error, not an
audit error.

### INFO-2 - two citation nits

- REPORT:35 lists "verify_kernels.cu:1097, :1111, :1148, :1163, :1183, :1230" as the `n_tok > kVerifyMaxT` checks;
  five are, but :1148 is `n_max > kVerifyMaxT` inside gdn_commit_layers' support predicate (a fallback gate returning
  false, not a loud in-kernel refusal) - the claim's substance (a wider group fails loudly or falls back, never mixes
  states) still holds.
- REPORT:22 cites batch_gate.hpp:4-17 for "--batch-mtp refused there" on Metal; the header's comment (:3-5) says it,
  but the rule inside the cited range (off_reason, :15-21) does not handle batch-mtp - the actual refusal is
  generate.cpp:6436-6444 (on_mac's why). True claim, slightly indirect citation.

## Verdict

MERGE-WITH-NITS. The branch is a report-only audit on the plan's else branch, and the audit holds: every
load-bearing file:line verifies at HEAD, reason 1 (no window wider than 8 rows can reach a kernel - the entry gates
are unconditional) and reason 2 (no width-dependent arithmetic in the batch GDN/QSA paths) survive an independent
sweep that found six further width-conditioned selections outside the audited sections - all pinned bitwise-equal,
row-independent or diagnostics-only - and the report-only, no-CHANGELOG, no-NOTICE outcome matches the house's
no-code-audit precedents. The findings are one trailing newline, an over-broad uniqueness claim in the report's
wording, a misattributed disclosure and two citation nits; nothing in the tree needs changing before merge. The
manager's GPU list is unchanged: none owed (no code changed); the optional pre-existing parity modules stand if live
confirmation is wanted (batch_rows_parity cases 1-3 per the report; native_multi_parity and mmvq_il_parity for the
MoE/MMVQ pins NIT-2 leans on).
