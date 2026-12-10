# REPORT-port-batch-window-slots — a batch window wider than 8 rows keeps slots independent (basalt d63c9e5a3; up-basalt-1209 #4)

Base: HEAD 39e2655b4f (1.3.6-dev) on the port-batch-window-slots worktree. Result: **no coupling in ours — no code change, no test run, report only** (the plan's "else report why ours is safe (file:line)" branch). Nothing shipped, so no CHANGELOG line under 1.3.6 and no NOTICE.md credit (no basalt code re-implemented; the idea was audited against our tree and found already safe).

## What basalt's d63c9e5a3 did

Read from a fresh clone of jesdga95/basalt at scratch/basalt (network read, gitignored scratch, the 12-09 REPORT-up-basalt-1209 precedent; /data/llm/ref untouched — it carries no basalt, as that report recorded). Commit d63c9e5a3acbe3220ddebb63a29717074eace43f, "qwen4exp: a batch window of more than 8 rows takes the fused GDN recurrence, so a slot's tokens do not depend on the other slots' drafts", one file: src/models/qwen4exp/decode/verify/record_gdn.cpp (MIT).

The bug class: in a batch verify window, the choice between the fused segmented GDN recurrence and the unfused chain was made on the WINDOW WIDTH (`n <= kVerifySegMaxT`, 8). The two paths round a row differently, so with a window wider than 8 rows the unfused chain ran, and a slot's output tokens depended on how many rows the OTHER slots put in the window — slot state leaked across conversations through the rounding difference. The fix: always take the fused recurrence in a batch window, clipping each segment's length to `kVerifySegMaxT` (`std::min(n, kVerifySegMaxT)`), so every segment runs from its own state at any window width.

## Why ours is safe (file:line)

Two independent reasons; either alone rules the bug class out.

### 1. Our batch windows structurally never exceed 8 rows

- `kVerifyMaxT = 8` — engines/qfn/include/strata/kernels/verify_kernels.hpp:21.
- The verifier's window capacity is validated `2..kVerifyMaxT` at init — engines/qfn/src/core/verify.cpp:837-838.
- The window's row layout is a pure rule, `batch_rows_error`, rejecting `S > max_t` — engines/qfn/include/strata/core/batch_rows.hpp:18-19 — and every batch entry goes through it: `stage_batch` — engines/qfn/src/core/verify.cpp:4337-4341 — and `batch_launch_rows` re-checks `S > 8` outright — engines/qfn/src/core/verify.cpp:4739. The rule is already pinned by a CPU pure-rule test: "more rows than the window holds" is refused — engines/qfn/tests/core/batch_rows_test.cpp:69-71.
- The per-window row arrays are fixed at 8 and cannot overflow: `brow_[8]` — engines/qfn/include/strata/core/verify.hpp:449; `last_rows_[8]`, `last_pos_b_[8]`, `last_tokens_[8]` — verify.hpp:456, :513, :666; `DeferredWin`'s `rows[8]`/`tok[8]`/`pos[8]` — verify.hpp:545-552; `batch_launch`'s local `int rows[8]` — verify.cpp:4730.
- `--batch` over 8 slots waves them through eight-row windows: the help text — engines/qfn/src/program/generate.cpp:1239-1240 — and `slots_in_windows`, which holds every window at `kVerifyMaxT` rows and warns when slots are dropped — generate.cpp:6468-6504. The serve side mirrors the cap (PARALLEL_MAX = 8, "a batch window holds at most 8 rows") — serve/qfn_engine.py:3972 (read only; serve/qfn_engine.py untouched).
- Metal (the Mac build): at most `kMetalMaxSlots = 3` slots, one row a slot a window, `--batch-mtp` refused there — engines/qfn/include/strata/program/batch_gate.hpp:4-17 (rule + its header-only CPU test engines/qfn/tests/program/batch_gate_test.cpp); `run_slot_rows` re-checks `S > 8` — engines/qfn/src/core/verify.cpp:4509.
- CPU: no batch window exists on the CPU path (the cpu kernels carry no batch-window code; `cpu::MAXT = 8` mirrors `kVerifyMaxT` — engines/qfn/src/kernels/cpu/kq_avx2.cpp:29), and init rejects `max_t > cpu::MAXT` — verify.cpp:837.

So the basalt precondition — a window WIDER than the 8-row segment cap — cannot arise at HEAD. This matches the 12-09 survey's classification of d63c9e5a3: "cannot fire at HEAD's kMaxT=8 but burst-b1's T=16 would hit it" (REPORT-up-basalt-1209, top-10 #4).

### 2. Even within 8 rows, every batch path runs each slot's rows from that slot's own state, with no width-dependent kernel choice

This is the deeper difference from basalt: there, the fused-vs-unfused SELECTION depended on window width, which is what coupled the slots. Here the default path is per-slot at any width, and the only width-conditioned branch is an opt-in fast path that is bitwise-equal anyway.

- GDN conv: a per-slot-group loop, each group reading its own slot's conv history — engines/qfn/src/core/verify.cpp:1682-1692 (`slot_ss(first)`, `sx.gdn_state ... conv`).
- GDN recurrence (the window): the default batch path is a per-slot-group loop, `gdn_step_norm_multi` from each slot's OWN state pointer (`stx = sx.gdn_state + ...`), identical code at every window width — verify.cpp:1743-1753. The only width-conditioned choice, `te - tb <= 8` at verify.cpp:1729, gates the `SAGUARO_BATCH_GDN_GROUPS=1` fused fast path (all slot groups in one launch); with `G == 1` for batch windows (verify.cpp:1287) and S ≤ 8, `te - tb <= 8` is always true, so the condition can never flip on width — only the env var decides. That fast path is itself per-group-from-own-state: `gdn_step_norm_groups` validates `groups.n <= 8` and every `ntok[i] <= kVerifyMaxT`, then launches the SAME `gdn_step_norm_multi_kernel` with each group's own `state[i]` — engines/qfn/src/kernels/cuda/verify_kernels.cu:1201-1225 — and its bitwise equality against the per-slot calls (window and 1-row commit) is pinned by case 3 of engines/qfn/src/kernels/batch_rows_parity.cpp (GPU, synthetic — see the manager list).
- GDN recurrence (the commit graph): same shape — per-slot-group `gdn_step_norm_multi` from each slot's state, engines/qfn/src/core/verify.cpp:4130-4153; the env-gated one-row commit groups path (verify.cpp:4121-4146) requires `S <= 8` and all-one-row groups (verify.cpp:4127-4128).
- QSA attention: the per-row fallback reads each row's own slot K/V — verify.cpp:2079-2091; the `g_qsa_slots` batched path chunks at `kQsaAttnMaxSlots = 8` and each row only reads its slot's keys/K/V and writes its own rows — verify.cpp:2046-2077 (kQsaAttnMaxSlots — engines/qfn/include/strata/kernels/qsa_decode_attn.hpp:54); the `SAGUARO_BATCH_ATTN_ROWS=1` one-launch path is capped at `kAttnRowsMax = 8` (verify.cpp:2025; qsa_decode_attn.hpp:36) and its bitwise parity is cases 1-2 of batch_rows_parity.cpp.
- The kernels themselves refuse more than 8 tokens per group (`n_tok > kVerifyMaxT` checks) — verify_kernels.cu:1097, :1111, :1148, :1163, :1183, :1230 — so a hypothetical wider group fails loudly instead of mixing states.

Because no batch path's arithmetic changes with the window width, a slot's tokens cannot depend on how many rows other slots put in the window — the coupling basalt fixed has no site here.

## What changed

Nothing. No files modified: no engine, no serve, no tests, no CHANGELOG (a user-facing line for a no-op would be false), no NOTICE.md (no code ported; basalt is MIT and credited in the commit body of this report's subject anyway). The only worktree addition is this report (force-added past the shared info/exclude that names REPORT-*.md, the house way; named-path commit, no attribution lines) and the gitignored scratch/basalt clone used to read d63c9e5a3.

## Tests run

None — the plan names no test module, and the run brief allows running only the modules the plan names. Relevant existing coverage, all pre-existing and untouched:

- engines/qfn/tests/core/batch_rows_test.cpp (CPU, header-only rule): pins the ≤ 8-row window rule this audit rests on (line 71). Not run here; the manager may.
- engines/qfn/tests/program/batch_gate_test.cpp (CPU, header-only rule): the Metal ≤ 3-slot gate.
- engines/qfn/src/kernels/batch_rows_parity.cpp (GPU, synthetic, no model): the fused-path bitwise parity.

## GPU tests left to the manager

None owed — this branch changes no code, so there is nothing new to card-test. If the manager wants live confirmation of the audit's load-bearing parity claim (optional, pre-existing):

- batch_rows_parity on any card: case 3, `gdn_step_norm_groups == gdn_step_norm_multi` bitwise (the SAGUARO_BATCH_GDN_GROUPS=1 fast path's equality to the per-slot path); cases 1-2 for the QSA rows paths.

## Open questions

1. If a future branch raises `kVerifyMaxT` above 8 (the shape basalt's unmerged burst-b1 T=16 design would take), this audit's reason 1 stops holding: the fixed-8 arrays (brow_[8] verify.hpp:449 and its siblings, verify.cpp:4730's local) and the `S > 8` gates (verify.cpp:4739, batch_rows.hpp:18) must widen in lockstep, and the `te - tb <= 8` / `S <= 8` env-path gates (verify.cpp:1729, :4127) should be reviewed. Reason 2 keeps holding at any width: the default per-slot recurrence (verify.cpp:1743-1753) is width-independent, so slots stay independent even then — the failure would be the array overflow, not slot mixing, and it would be loud.
2. The bitwise-equality claim for the opt-in `SAGUARO_BATCH_GDN_GROUPS=1` fast path rests on batch_rows_parity.cpp, a GPU test not run here (CPU-only brief). Default output is unaffected either way — the env var is off unless set.