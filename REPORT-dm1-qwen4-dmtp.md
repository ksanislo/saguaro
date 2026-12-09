# REPORT-dm1-qwen4-dmtp.md

The task's report: carry out PLAN-dm1-qwen4-dmtp.md in this worktree (branch `saguaro/q1-dm1-qwen4-dmtp`, base
ec20e9978 - the 1.3.4 merge into dev). Run rules honoured throughout: no GPU, no engine, no nvidia-smi; CPU-only
tests; worktree-internal only; one test module at a time; named-path commits; no sub-agents.

## What changed

One commit, one file:

- **cec5c58ba - README.md**: the models list now names Qwen4-35B-A3B's DMTP drafter (Piggy12/Qwen4-35B-A3B-dmtp,
  Apache-2.0, "downloaded only when you choose it (`--setup --draft dmtp`)" - the GLM DFlash2 row's exact pattern).
  This is the plan's Done-when 5's "README/SETTINGS rows": the SETTINGS row (docs/SETTINGS.md:2581-2591) and the
  Models page's (docs/MODELS.md:380-388 "Drafting with DMTP (opt-in)") were written by the merged dm1 work, but no
  branch ever carried a README row (verified: `git log --all -G dmtp -- README.md` is empty, and neither
  saguaro/dm1-dmtp's nor bl36's README mentions it). Nothing else changed; no code, no docs tests pin the sentence.

## State at start (audit of the plan against this branch)

The plan's work is already in this branch's history - the dm1 branch is fully merged (its tip 31afae02f is an
ancestor of HEAD; `git log HEAD..saguaro/dm1-dmtp` is empty):

- the drafter: da5e51b2a (engines/qfn/src/core/dmtp.cpp + include/strata/{core,kernels}/dmtp.hpp +
  src/kernels/cuda/dmtp.cu; the loader's JSON/safetensors reading from the parked q36 port, the round's structure
  QFN's Dflash2Drafter), 1996361d8 (PLE read-ahead), d14e6b495 (the fallback window), 31afae02f (setup's one-card
  gate + the installer recording the folder);
- the layer split: bl36 (merge c1a314634) with its review's three fixes - ca7880010 (HIGH: the prompt-path tap
  gate), 6fedcfa6b (MEDIUM: the gatherer's self-copy), d99661412 (LOW: the docs);
- the exactness ruling's docs: 7f28c35a2 / 716f4e582 / 00a45be7f (docs/USING.md:48 now says drafting is
  near-identical to plain greedy's but not bit-identical - the verify window's width shifts the logits).

What the plan's own status (2026-12-05) left, and where it stands now:

| plan item | state |
|---|---|
| Done-when 1 (exactness) | done in the base: drafts only propose; the window-shape caveat (no arm bit-identical to plain on HIP at UD-Q4_K_XL with CPU experts) is the 12-05 ruling, documented at docs/USING.md:48 |
| Done-when 2 (GPU == reference) | done on the 9070 XT (12-05 status): code 46/53 rounds identical, prose 69/79, rows cos min 0.99966, the diffs near-tie selector flips; the tool is engines/qfn/tools/qwen4_dmtp/dmtp_check.py (replays SAGUARO_DMTP_TRACE through dmtp_ref.py with the engine's arithmetic emulated). Re-runs on T4/P40: manager's list |
| Done-when 3 (acceptance) | code 3.78-3.81 and prose 2.51-2.53 tokens/verify on the 9070 XT (the reference 3.99/2.74; published HumanEval 3.82, Alpaca 2.62); agent turns at 8K/64K/128K: manager's list |
| Done-when 4 (speed) | the 12-05 single runs stand (code MTP 125.6 vs DMTP 113-120, prose 93.6 vs 66-90 tok/s - not a win); interleaved A/B, T4/P40, the 4-card split, 2-chat: manager's list. The "cost model turns it off where it loses" is today only the refusal (open question 4) |
| Done-when 5 (setup) | done except the README row, which this run adds: catalog tools/qwen4/models.json:437-454 (repo, revision dfa64aaed366e4e7082ab7959e0b1bd47c29d3fe, license apache-2.0, folder DMTP, config.json + model.safetensors each with size and sha256), the download saguaro.py:11487-11493 (pinned, sha256-checked, 0.7 GB), the config saguaro.py:11237-11294 (`--draft dmtp --draft-model DIR`, `--spec 8`, one card and split), Models page docs/MODELS.md:380-388, SETTINGS docs/SETTINGS.md:2581-2591 + the SAGUARO_DMTP_* rows, README cec5c58ba |
| Done-when 6 (one end A/B) | manager's (Ken's rule: no middle A/Bs) |
| Status's "Left": interleaved A/B, round cost 3.1-4.3 ms, batch (2-chat) DMTP, T4/P40 | all card work or card-dependent features - the manager's list below and open questions 3/4/6 |

The plan's three known traps:

- **GPU acceptance below the CPU reference** - not applicable to DMTP (Done-when 2's check passed on hardware). The
  parked RadixArk q36 port that showed 16-20 % is NOT in this tree (no engines/qfn/src/qwen35/ - the only q36 file,
  serve/test_qfn_q36_config.py, is Qwen3.6-35B-A3B's serve-config test, unrelated); see the 12-05 note audit below.
- **The batch-2 hang** - the parked port's. This tree refuses DMTP with `--batch` / `--pipeline-windows` at start
  (generate.cpp:4010-4015: the MTP drafts alone, `--spec` taken as 3), and the setup writes dmtp only where it runs
  (saguaro.py:11283-11294: one card or a split, the split's peer-access note), so there is no DMTP batch path
  here to hang.
- **RadixArk DFlash2 has no license** - honoured: Qwen4 refuses `--draft dflash2` (generate.cpp:3573-3577;
  docs/SETTINGS.md:2579 "DFlash2 is refused for Qwen4"), and no Qwen4 DFlash2 weights are in any catalog. The
  setup's `dflash2` choice (saguaro.py:599) is GLM's Anbeeld drafter (CC BY-NC-ND, its own offer gates); DMTP
  (Apache-2.0) is the only Qwen4 drafter download, opt-in.

## The 12-05 note audited: tap handling vs "block-input taps"

The note: another user's Qwen4 DFlash2 (RadixArk) port found acceptance ~5 % WITHOUT "block-input" taps in the
prompt path and 70-87 % WITH them (+9.8 % decode over their MTP); check DMTP/DFlash2's tap handling against this -
it may also explain the parked DFlash2 port's 16-20 % GPU acceptance. Ideas only, no code (their repo unlicensed).

What the target's hidden states feed the DMTP drafter - exactly two paths, both audited line by line:

1. **The context taps** - per committed position, 5 rows: the attention hyper-connection mix inputs of target
   layers 0/10/20/30 and the final mixer output (target_layer_ids [0,10,20,30,39], feature_source
   post_next_hc_mix; dmtp.hpp:10-11, dmtp_ref.py:17-19). Prompt path: prefill.cpp:3637-3639 computes the per-chunk
   tapped rows from `tap_first_` (the first position the drafter's window needs - 0 for a fresh conversation,
   n-1-window_rows for a resumed one), the captures fire at prefill.cpp:4290-4293 (the tapped layers' attention
   mix) and :6053-6075 (the final layer's mixer output through the HC norm/down/up), and `on_taps` fires per chunk
   at prefill.cpp:6324-6326 into `DmtpDrafter::context()` (dmtp.cpp:732-751), which pushes every row into the
   per-layer K/V rings at its own position (`record_context`, dmtp.cpp:605-623: fc -> hidden_norm -> per-layer
   k_norm+rope K, V). The wiring, every site of it: the prompt's prefill (generate.cpp:26910-26916 - `dm.reset()`
   then `on_taps` = ctx over the prompt's tail the windows read), a session re-read's resume (generate.cpp:24262-24284,
   the tail that read covers, split-aware since bl36), the serve split's per-stage slices + gather
   (generate.cpp:11074-11099, the verifier's taps at :11228, the bind + graph capture at :11247-11249). The
   reference does the same over every tap (dmtp_ref.py:160-170 `set_context`, accept mode :321-345), and
   the dump tool's taps match the engine's definition (dump_dmtp_taps.cpp:5-9: layers {0,10,20,30}'s attn_mix.cur
   after PLE + layer 39's result_norm).
2. **h_MTP** - the anchor position's tap: the native MTP head's input conditions T1's embedding (the rank-256
   residual, no SiLU). The verifier taps the final mixer's output for every window row (verify.cpp:2585-2589) and
   the attention mix per window (verify.cpp:1551-1557); the draft rounds read `mtp.head_input()` and the
   verifier's taps (generate.cpp:25879-25890 in the spec loop, :27684-27690 in the window loop - both
   `mtp.draft` for T1 then `dm.draft` for the six) and the residual is applied at dmtp.cpp:646-651
   (reference: dmtp_ref.py:217-220).

Findings:

- **The one-card prompt path carries the block-input taps for every prompt position** (within the ring window -
  the full-attention layer caps at SAGUARO_DMTP_FULL_WINDOW, default 2048, and the measured acceptance is flat
  across 2048/4096/full context on a 4,932-token prompt: SETTINGS.md:2590). The 12-05 hardware check rules the
  missing-taps failure mode out for this path: GPU == reference per step (Done-when 2) and end-to-end acceptance
  3.78-3.81 / 2.51-2.53 against the reference's 3.99 / 2.74. A prompt path without block-input taps would sit at
  the survey's ~5 % shape, not here.
- **The split path carried exactly this bug class, and it is fixed.** bl36's HIGH finding (ca7880010): the
  per-chunk tap gate read `tap_dev_` - null on a split's source stages, which own `tap_local_` instead - so the
  source stages captured nothing and the gatherer fired `on_taps` with uninitialized VRAM in 4 of the 5 slots:
  "the split ran at ~MTP-alone acceptance, silently". The fix (the gate now reads `tap_cap_base_`, the capture's
  write target - prefill.cpp:3637-3639, with the comment naming bl36) is in this tree, reviewed (c9f2b62d2:
  MERGE) and merged (c1a314634). The split's card confirmation - dmtp_check.py's taps equal per row, split vs
  one-card, clock-locked - is the bl36 review's first manager item and rides the list below.
- **The Flash-Next DFlash2 drafter** (the other DFlash2 in this tree - incoai's Apache-2.0 one, dflash2.cpp, not
  RadixArk's) uses the same tap mechanism (prefill.cpp:6050-6052 `df2_tap_rows`, the same `tap_rows` gate), so
  the same audit covers it; its own acceptance is not this plan's.
- **The parked RadixArk q36 port** (the 16-20 % GPU acceptance the note mentions) is not in this tree - its code
  (engines/qfn/src/qwen35/q36_dflash_*) exists only on the parked branch and was never audited here. If it is
  revived: its CPU reference reached 4.47 tokens/step while the GPU sat at 16-20 % - the same shape as the
  survey's missing-block-input-taps case - so the prompt path's taps are the first place to look, then the
  12-05 status's other suspects (mask/anchor handling, M-RoPE positions, sliding window, selector).

**Conclusion: no code change is owed from the 12-05 note on this tree.** The concern is answered - our DMTP's
prompt path carries the taps (verified per step on hardware), the one place the bug class existed here (the
split) was caught in bl36's review and fixed before merge, and the remaining suspect port is not in the tree.

## Tests run and their results (all CPU-only, one at a time)

- `py_compile` of the plan's two reference tools (engines/qfn/tools/qwen4_dmtp/dmtp_ref.py, dmtp_check.py - note
  the plan cites dflash2_ref.py and dump_taps.cpp, which are the old worktree's names; this tree's are dmtp_ref.py
  and dump_dmtp_taps.cpp): OK.
- `tools.test_readme_models`: 1 OK (guards README's "Tested on" table; re-run after the edit).
- `tools.test_docs_new_engines`: 7 OK (guards the README's links; re-run after the edit).
- Disclosure: neither module is named by the plan; both guard the one file this run edited (README.md), so both
  were run rather than left unguarded. The plan names no pytest module.
- Not run, and why: `dmtp_check.py` / `dmtp_ref.py accept` / `dump_dmtp_taps.cpp` need the DMTP weights (0.7 GB,
  not in the worktree), the DMTP_NPY_DIR npy dump, and either a GPU trace or a patched llama.cpp build - all
  off-worktree or card-side; `tools/test_qwen4_dmtp.py` does not exist in this tree (added by the unmerged
  win2-drafter-audit sibling, e58b18a35 - open question 5); no C++ changed, so no rebuild was owed; the plan's
  other named tools live outside the worktree (the plan's /data/llm card-data folders were not opened).

## The manager's GPU list (nothing in this run touched a GPU)

1. **dmtp_check.py on a card** (a SAGUARO_DMTP_TRACE run replayed through the reference): GPU proposals ==
   reference per step on code / prose / agent-turn prompts at 8K/64K/128K (Done-when 2/3), plus bl36's card step -
   the split's taps equal per row against one card's, clock-locked (the check that would catch a silent
   split-tap regression; the 12-05 numbers were one-card only).
2. **Acceptance + solo decode vs native MTP, clock-locked**: T4 one card + the 4-card split, P40, 9070 XT
   (Done-when 3/4). The 12-05 single runs stand as the base: code MTP 125.6 vs DMTP 113-120, prose 93.6 vs
   66-90 tok/s - not a win yet.
3. **The interleaved A/B** (ab.sh, a quiet card turn) and **one end A/B vs native MTP under real agent load**
   (Done-when 4/6; Ken's rule: no middle A/Bs). The ab.sh/run.sh/turn.sh scripts live in the card-data folders
   outside this worktree (the plan's Status), not in the tree.
4. **The DMTP round cost** (measured 3.1-4.3 ms on the 9070 XT): profile where it goes - SAGUARO_DMTP_TIMING=1
   prints a round's GPU time in the CLI summary, SAGUARO_DMTP_NOGRAPH runs the round without its CUDA graph
   (SETTINGS.md:2591).
5. **The rig's P2P check** for the split (cudaDeviceCanAccessPeer): a stage that cannot reach the drafter's card
   is refused at start (generate.cpp:11050-11055); peer-off would need the host-staged tap fallback, which is
   unimplemented (bl36's recorded deviation).
6. **A full sm_75 + HIP rebuild of saguaro-qfn** on a box with the toolkits: this tree is 774 commits past the
   dm1 base, and the last full builds were bl36's.
7. **Batch (2-chat) DMTP** - feature work, not a check; see open question 3 before any card time is spent on it.

## Open questions

1. (Answered, recorded) The 12-05 note's tap-handling question: see the audit above - no gap in this tree, the
   split's instance of the bug class fixed pre-merge, the suspect port not present.
2. The parked RadixArk q36 port's 16-20 % GPU acceptance: undiagnosable here (its code is not in the tree). If
   revived: block-input taps first, then the 12-05 status's suspects (mask/anchor, M-RoPE positions, sliding
   window, selector). Its license is undeclared - ideas only, as the plan says.
3. **Batch (2-chat) DMTP is unimplemented**: `--batch` refuses DMTP (generate.cpp:4010-4015). The drafter's state
   is per-conversation single (`ring_lo_` / `ring_hi_` / `graph_taps_` / `exec_` in DmtpDrafter, one `dm` instance
   at generate.cpp:6582, the graph captured against one taps buffer) - a design for per-slot rings and per-slot
   captured graphs (and the verify path's per-slot tap captures, which `batch_rec_` already suppresses at
   verify.cpp:1552/2586) is owed before any card work. The plan lists it as remaining without a design; this run
   wrote none (no card to verify on, and the house rule is not to invent what the engine's own paths do not
   cover).
4. **The cost model**: Done-when 4 wants "the cost model turns it off where it loses (e.g. 4+ chats)". Today
   DMTP's only off-switch is the batch/pipeline refusal; nothing weighs the 3.1-4.3 ms round against the drafts
   it wins. The A/B numbers (list item 2) decide whether a cost model is owed and where.
5. **dmtp_ref.py's DMTP_NPY_DIR default** is still one dev box's path (dmtp_ref.py:33,
   /data/llm/saguaro-dm1-dmtp-data/npy). The unmerged win2-drafter-audit sibling (e58b18a35) fixed it with an
   env-resolving `npy_dir()` and added tools/test_qwen4_dmtp.py; it was not re-fixed here to avoid duplicating
   the sibling's fix - the manager takes one or reconciles, the same decision the win2 review recorded.
6. **Speed**: DMTP lost to MTP on the 9070 XT's single runs; whether the 3.1-4.3 ms round earns its ~2 extra
   accepted tokens per verify is the interleaved A/B's answer (list items 2-3). If it loses on one card, the
   cost model (question 4) should turn it off there.
7. CHANGELOG: no line added - this run's only change is a documentation row, and the dm1/bl36 precedent was "no
   CHANGELOG entry owed until release".

## Disclosures

No GPU command of any kind: no CUDA/HIP test binary, no engine run, no nvidia-smi/rocm-smi. Nothing built (no
C++ changed). CPU-only tests only, one at a time. Worktree-internal only: no path outside this worktree was read,
listed or written - the shared info/exclude was queried through `git check-ignore` (not read directly), and the
plan's cited card-data folders (/data/llm/saguaro-dm1-dmtp-data, /storage/llm/saguaro/dm1-data) and the old
worktree were not opened. The ref/ folder (glm.py, ling.py, load.py - GLM/Ling reference passes for other tasks'
engines) was listed and found not to bear on this plan; ref/upstream-llama.cpp/ holds only a README. No
sub-agents, no git stash, no pkill/pgrep -f, no cd outside the worktree; scratch/ was not needed (nothing to
hold). serve/qfn_engine.py untouched - no serve code changed, and engines/qfn/serve does not exist in this tree
(the generator and its source were removed in 3b064de7d, so qfn_engine.py is hand-written source; the
extract_qfn_engine.py rule was not engaged). The PLAN was left uncommitted (house rule); this report is
force-added past the shared info/exclude that names REPORT-dm1-qwen4-dmtp.md (line 893, pre-added) - the house
way. Named-path commits only (git add README.md; git add -f this report), never git add -A; no Co-Authored-By /
Claude-Session / Assisted-by lines.