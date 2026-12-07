# REVIEW-RESULT — mac-spec-syncs (ec20e9978..HEAD)

**Verdict: MERGE-WITH-NITS** — the diff is docs-only (+353, two commits: `8e01b8f06` docs/design/mac-spec-fuse.md,
`1d017af10` REPORT-mac-spec-syncs.md), so no behaviour can change, nothing outside the repo is read, and the
generated-file rule is engaged nowhere; but two findings below are substantive defects of the deliverable itself
(a misstated kernel spec and a broken profile-gate command) and must be fixed before the design is implemented or
the gate is run. Five more are nits.

## What was reviewed

`git diff ec20e9978..HEAD` against PLAN-mac-spec-syncs.md and REPORT-mac-spec-syncs.md, per REVIEW-BRIEF.md. The
coder delivered the plan's "profile first" half only: a sync census, a design for `SAGUARO_METAL_FUSE_ROUND`
(default OFF), the profile recipe and the Mac verification plan — no engine code, on the grounds that the Metal tree
does not build on this Linux host and the plan's gate/verification need the M2 Max. That reading of the situation is
correct (verified: engines/qfn/metal/CMakeLists.txt:18-20 `if(NOT APPLE) message(FATAL_ERROR ...)`; the MSL compiles
at run time, CMakeLists.txt:5; the plan profiles on an M2 Max and the implementer does no Mac runs).

## Checks from the brief, and their results

- **Correctness bugs** — none in shipped code (none exists). In the design text: N1 and N2 below.
- **Feature OFF unchanged (byte-identical paths)** — trivially satisfied: no code changed. `serve/qfn_engine.py`
  and everything under `serve/`, `engines/`, `tools/`, `src/` are untouched (`git diff --stat` shows the two docs
  only), so the generated-file rule (source + `tools/saguaro/extract_qfn_engine.py`) is engaged nowhere. The design
  itself commits to new-variant-only kernel work with a default-OFF switch (docs/design/mac-spec-fuse.md §4.3),
  consistent with that rule.
- **Locks, threads, stdout interleaving** — nothing changed; N/A. The design's §4.4 note on the adapt thread
  (launch before the fused commit, join after the single wait) matches today's pattern at generate.cpp:27852-27855
  and :27900, and the "host read of `tokout_` after the wait needs no extra sync" claim holds: buffers are
  `MTLResourceStorageModeShared` (engines/qfn/metal/src/mtl_rt.mm:180) and `run_graph` waits to completion
  (mtl_rt.mm:337-338).
- **Tests that really exercise the change** — the plan names no test modules (verified against the plan text), the
  coder ran none, and I ran none: there is no code to exercise, nothing Metal builds here, and the brief forbids GPU
  work. Correct on both sides. The design's §5 verification plan (build, greedy on/off identity, parity, tok/s A/B)
  is the right shape for the Mac session and is listed under "GPU tests left to the manager" below.
- **No paths outside the repo, no secrets** — the diff reads and writes nothing outside the worktree. The only
  out-of-tree path is prose in docs/design/mac-spec-fuse.md:256-258 / REPORT-mac-spec-syncs.md:74-79 naming the
  plan's own unreachable reference (`/data/llm/logs/opencode-dev/...`); documentation only, no code reads it, and
  the plan itself names that path. No secrets: the only hashes/URLs anywhere near the diff are the public metal-cpp
  pin already in the repo (saguaro.py:3507-3508, .github/workflows/macos.yml:147-157).
- **Commit hygiene** — both commits carry exactly one named file each, no Co-Authored-By/Claude-Session/Assisted-by
  lines, and the report's exclude claim checks out: the shared gitdir's info/exclude lists PLAN-mac-spec-syncs.md at
  :700 and REPORT-mac-spec-syncs.md at :701 (via `git check-ignore --no-index`), so the force-add was needed and is
  the house pattern (cf. `8b41122ea`, `9a29e74d1`, `005f6d00f`). The plan itself stays uncommitted, as the plan
  requires.

## Citation audit (the substance of a docs-only diff)

I re-read every checkable file:line citation in both documents against this tree. All are exact except N6. The
load-bearing ones, all confirmed: `run_graph` = `[cb commit]; [cb waitUntilCompleted];` (mtl_rt.mm:337-338); the two
buffers per round (window.cpp:1433/:1453 window, :2616 draft chain, via run_ds at :1459-1462); the lazy fold default
on and its deferral (window.cpp:1994, :1303-1305, invariant comment :361-369, commit's own-buffer fallback
:2008-2011, bookkeeping :2016-2028); the overwrite invariant (window.cpp:1990-1993); the chain loop and its
per-step fallback (window.cpp:2606-2625 with run_graph at :2616, :2627-2653 with run_graph at :2636); `mtp_encode`
(window.cpp:2331-2426: host dequant :2339-2342, `apply = false` attn hyper-connection :2402, `nb_` after the K/V
GEMVs :2404-2406, `QsaArgs` baking `cell0` :2412, `full = false` return before o_proj :2426, the `mqids_` fill
:2429-2431); the minj ping-pong (window.cpp:2402 writes minj_[0], :2448 minj_[1], :2531 back — matching the
design's §4.2 description); `kv_fit` (:3268-3282) and `mrope_sync` (:526-530); the profile hook in the `Window`
destructor (:1668-1686, format string matching the doc's quote); the accept/commit/advance lines
(generate.cpp:27834-27835, :27875, :27906-27907) and the CLI loop (:27708, window choice :27712-27787, first_window
:27739, hashes :27816-27826, follow :27827-27833, adapt thread :27850-27855, dump-logits :27856-27873, SPEC_TRACE
:27910-27914 opened at :27545-27552); the serve loop (generate.cpp:25777, :25807-25808, :25823, :25904-25905,
DECODE_TIMING :25944-25956 gated at :24780); the merged-prompt path (:23385/:23407); the Metal branches
(verify.cpp:3321-3327 run, :3902-3905 commit; mtp.cpp:1909-1922 draft); `run_graph_seg` (mtl_rt.mm:347-386); the
MSL kernels (mtp_chain.metal:23-41 mtp_pick, :65-86 mtp_embed reading `dout[j]`; gr.metal:25-52 gr_norm, `t = tg.y`
at :31-33, inject ignored when `apply = false` at :33); IQ3_XXS = 18 in `ok_types` (ref_quant.h:15,
window.cpp:2251-2253, chain on by default, parity probe with 1e-6 fallback :2260-2286); the macOS-only gate
(metal/CMakeLists.txt:18-20) and run-time MSL compilation (:5); the CI job (macos.yml:127-180, configure with
METAL_CPP_DIR at :160-163) and the saguaro.py pin (:3507-3508); the M2 Max baselines (docs/METAL.md:70-73,
docs/SPEEDS.md:14 — 62.0 tok/s UD-IQ3_XXS).

Precedent numbers re-checked against the commit messages: `1f4b6b361` (commit 0.87 → 0.05 ms/round, prompt1
109.25 → 110.21, story 83.99 → 85.14, M5 Max Q2_0 --spec 4 — exact; greedy-equal claim present), `026d7cd4a`
(Q2_0 101.4 → 109.5, IQ3_XXS 101.5 → 107.9 — exact, +6.3-8.0%; greedy-equal claim present), `e03c0fa43`
(12.01/17.23 ms ≈ the doc's 12.0/17.2 — but see N5), `85d991c14` (the quoted "NOT compiled here … every line of
this diff" and the `-fsyntax-only` recipe — exact). The buffer-count arithmetic checks out: lazy fold off → 3
buffers/round (window + commit + chain); chain off → 1 + max_steps (window + one per draft step).

The plan's own rules are honoured by the delivery: profile first with a stop rule (§3's < 1% gate), EXACT-only
(new variants, default-OFF switch, byte-identical default path), named-path commits, no attribution lines, no
REPORT/PLAN committed per the plan (the report's force-add follows the task brief and is disclosed in its commit
message), and no Mac runs by the implementer.

## Findings, by severity

**N1 (medium — fix before implementing the design): the `spec_accept` spec contradicts the host rule it cites.**
docs/design/mac-spec-fuse.md:121-122 defines `a` as "the **count** of `i` in `0..T-2` with `win_ids_[i+1] ==
tokout_[i]`, capped at `T-1`" — a total count — while citing the host rule at generate.cpp:27834-27835
(`while (a < T - 1 && window[a+1] == outv[a]) ++a;`), which is a **prefix** count stopping at the first mismatch.
The two differ whenever a mismatch is followed by a later match (e.g. window = [5,5,5,7,5], outv = [5,9,9,5,…]:
host `a` = 1, total count = 2). Implemented literally, the fused path would commit a different accept count than
the 2-buffer path — not EXACT, the one thing the plan forbids. The citation in the same bullet is correct, so the
fix is one clause ("the largest `a` with `win_ids_[i+1] == tokout_[i]` for all `i < a`"), but it must land before
any MSL is written; the design's own §4.2 EXACTness argument assumes the host rule.

**N2 (medium — fix before running the profile gate): the §3 recipe's `--bench <corpus>` is not an engine flag.**
docs/design/mac-spec-fuse.md:88 (and the verification step at :230) run
`./build-qfn-metal/saguaro-qfn <model> <config args> --spec 4 --mtp ... --bench <corpus>`. The engine's parser
errors on unknown flags (generate.cpp:3562-3568: "unknown argument", usage, exit 2), and no `--bench` arm exists in
generate.cpp — `--bench` belongs to saguaro.py (saguaro.py:109, the maya_bench harness; `./saguaro.sh --bench`
forwards to it, saguaro.sh:66). The manager's first command for the plan's gate would die at argument parsing.
Use the engine's real corpus input (e.g. `--tokens-file`, generate.cpp:1043/:3182) or drive it through
`saguaro.py --bench`.

**N3 (nit): the "-S searches are empty" parenthetical is not reproducible.** REPORT-mac-spec-syncs.md:76 and
docs/design/mac-spec-fuse.md:258 claim `git log --all -S` over `dankattn`/`04c6808` is empty. Today it is not:
`-S"dankattn"` matches `8b41122ea`, `005f6d00f` (and this task's own docs), and `-S"04c6808"` matches
`9a29e74d1`, `4d0042960`, `13240d261` — the burst-replay/burst-a task commits, all dated 2026-12-07, the same day
as this task's commits, so whether they existed when the coder ran the search cannot be established. The substantive
claim holds and I verified it independently: `--diff-filter=A` over `*REPORT-dankattn*`/`*burst_edit*` is empty
across `--all` (no such file was ever added), `git ls-tree -r HEAD` has no `burst_edit*`/`dankattn*` file, and the
plan's reference report is unreachable from this worktree — so "could not read REPORT-dankattn-metal.md; design
reconstructed from the plan's description plus in-tree precedents" stands.

**N4 (nit): `mtp_prefill`'s write range is stated backwards.** docs/design/mac-spec-fuse.md §4.2 (cross-round
bullet): "the prompt's `mtp_prefill` writes `0..cell0`". It writes cells `cell0 .. cell0+n-1`
(window.cpp:2550-2571; callers pass `cell0 = p0`/`q`, `n = T`: generate.cpp:23407, :26901). The point the sentence
makes — the initial cells are written by the prompt prefill, so no cell is read before written — holds; only the
range notation is wrong.

**N5 (nit): e03c0fa43's figures are token_chain wall times, not strictly "GPU times".** docs/design/mac-spec-fuse.md
§2 ("the window's GPU time is ≈ 12.0 ms (T=1) / 17.2 ms (T=3)") and REPORT-mac-spec-syncs.md:43 ("GPU times") —
the commit's body reads "12.83 ms a token (serial encoder), 12.01 ms with --graph … a 3-token window 18.42 / 17.23
ms. Bound: 7.27 ms": the 12.01/17.23 are end-to-end per-token/per-window times of the all-in-one-buffer test, with
the pure-GPU bound quoted separately at 7.27 ms. The conclusion drawn (the round's GPU work dwarfs the buffer
overhead) is unaffected — if anything the wall figures flatter the overhead's share.

**N6 (nit): one citation off by two lines.** docs/design/mac-spec-fuse.md §4.3 cites `window.cpp:2257` for
`lchain_ = kcompile({…, "mtp_chain.metal"})`; the call is at window.cpp:2255 (:2257 is the `posv_` init).

**N7 (nit): SAGUARO_DECODE_TIMING granularity is misdescribed.** docs/design/mac-spec-fuse.md:41-42 and
REPORT-mac-spec-syncs.md:47-48 say it "prints verify / commit/emit / draft ms per window". generate.cpp:25944-25956
prints one averaged summary line **per request** ("avg … ms/window", `dt_run/dt_commit/dt_draft` divided by
`dec_windows`). The split exists and is what the gate needs; the wording overstates the granularity.

Informational, not findings: (a) the worktree is a linked worktree sharing `/data/llm/maya/.git`; every exclude
fact above comes from `git check-ignore` output, not from reading that out-of-tree file; (b) REVIEW-RESULT.md
itself is named at line 42 of the shared exclude, and this review is committed force-added past it per the house
pattern (`005f6d00f`); (c) the design's §7 open questions (unmeasured M2 Max overhead, the `mtp_encode` tail past
window.cpp:2440, `nb_`'s exact meaning — note window.cpp:1304/:1309 also set it in `encode`) are honest and are the
right things to re-verify before implementation.

## Tests run, and GPU tests left to the manager

No repo test module exists for this change and the plan names none; nothing was run here — no build (no code
changed), no CPU test (none named; the Metal tree does not configure on Linux), and nothing GPU: no CUDA/HIP test
binaries, no engine, no nvidia-smi. Only git reads, source reads and arithmetic in this worktree.

GPU tests left to the manager (all Mac-only, from the design's §5, in order — run the gate first):

1. **Build**: `cmake -S engines/qfn/metal -B build-qfn-metal -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=...` +
   `cmake --build` (design §3; CI's `qfn-metal` job, macos.yml:127-180, compiles the same tree per push/PR).
2. **Profile gate (the plan's first step; no code needed)**: `SAGUARO_METAL_PROFILE=1 SAGUARO_SPEC_TRACE=<file>`
   on the M2 Max, Qwen4 UD-IQ3_XXS resident, `--spec 4 --mtp`, greedy — **after fixing N2's `--bench`**. Decision
   rule as designed: stop if the draft buffer's overhead + bubble is under ~1% of round time.
3. **EXACT — greedy on/off identity** (only if the gate passes and the fuse is implemented): `SAGUARO_METAL_FUSE_ROUND`
   0 vs 1 over the same corpus, token-for-token identical (the house greedy A/B; `1f4b6b361`, `026d7cd4a` shipped on
   this).
4. **Parity**: fused drafts + accept counts vs the 2-buffer path over a corpus exercising `a = 0..T-1`, plus the
   `mtp_embed_rows` vs host-dequant probe (the chain's load-time pattern, window.cpp:2260-2286).
5. **Payoff**: tok/s A/B, M2 Max, UD-IQ3_XXS resident, `--spec 4` — checked against the plan's 2-5% and the
   design's 1-3% estimate.

## Process notes

Read-only review: no code edited, nothing outside the worktree read, listed or written; no `cd`, no `git stash`, no
sub-agents; scratch/ not needed (all verification was reads). This file is the only thing written, committed alone
(force-added past the shared exclude that names it, the house way), no attribution lines.