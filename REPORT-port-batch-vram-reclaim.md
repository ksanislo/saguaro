# REPORT-port-batch-vram-reclaim — --batch VRAM reclaim + crash fixes (Strata PR 8765; up-strata-1209 top #2)

Ken 12-10: port the plan's item (PLAN-port-batch-vram-reclaim.md). REPORT ONLY beyond the port itself — no GPU, no
engine, no nvidia-smi (the cards serve other work; every GPU check is listed for the manager at the end). Plan:
PLAN-port-batch-vram-reclaim.md. Base: 39e2655b4f (saguaro/dev, 1.3.6-dev). Four commits, one per step.

## 0. Scope, inputs, method

- **Source**: Strata PR 8765 (nentor `main1208/server-fixes`), read with `gh pr diff 8765 -R Niko1221/Strata`
  (kept at `scratch/pr8765.diff`, 549 lines — scratch/, not committed) + REPORT-up-strata-1209.md's top #2
  (`git show saguaro/q1-up-strata-1209:REPORT-up-strata-1209.md`). Strata is MIT (LICENSE; already credited in
  our NOTICE.md); the plan's "credit the source in NOTICE.md + commit body" is done in both (step 4's commit and
  the NOTICE paragraph name PR 8765, the URL and the license).
- **The plan's ask**: "Map each crash fix onto engines/qfn's --batch slots (same shapes?); port the crash fixes
  as fixes (no switch) and the VRAM reclaim behind a switch." The report's own gap statement for top #2: "the
  'batching off → the expert cache reclaims the slot's VRAM' reclaim and the two range guards are the gap."
- **Exactness** (the plan's ask): the two range guards change no output bit — each fires only where the unguarded
  shape ends the start or the server, and today nothing that reaches them asks wider (§2). The VRAM reclaim changes
  no output bit either — it moves VRAM between the stranded carves and the expert cache, and residency changes
  which experts are resident, not what is computed; our own CHANGELOG carries the same claim for the cache's size
  ("the cache's size changes no output bit, so no answer moves", 1.3.6's reserve fix). The manager's A/B can
  confirm greedy identity across the switch (§6).
- **Method**: read the PR's diff hunk by hunk, found each hunk's counterpart in engines/qfn (the error strings,
  the load sites, the slot loop), ported what maps and recorded what does not and why (§2). CPU tests + compile
  checks only; nothing outside the worktree read, listed or written; temp files and the PR diff under scratch/.

## 1. What PR 8765 carries (the diff's seven pieces)

1. `slot_drafter_rows(spec, wide_read, narrow)` (batch_groups.hpp) + its use in `pm_drafter_rows` (generate.cpp):
   the rows a slot's MTP drafter is loaded for, never above the narrow window — fixes "batch MTP slot 0: mtp: max_t
   out of range", a FAILED START. Test in batch_groups_test.cpp.
2. `SoloWindows` / `fit_solo_windows` (batch_groups.hpp) + the serve-start clamp after the verifier's init
   (generate.cpp): a request's own windows (--spec, --lookup-max-t, the MTP's width) cut to the verifier's rows —
   fixes "verify: window size out of range", which ended the SERVER on its first wide window. Test likewise.
3. The VRAM reclaim (generate.cpp): `slot_buf` tracks each slot session's cudaMalloc (the session does not own
   it); the sessions not kept are freed under their device, and the rope table rebuilt on the solo session when a
   freed session owned it (STRATA_ROPE_TABLE=1). The PR's measured win: a 12 GB card at 256K got the 3 GiB back —
   2251 experts in VRAM instead of 502, 65 → 122 tok/s.
4. `drop_window` (verify.hpp/cpp) + the serve's STOP path (generate.cpp) + `hist_snap_`'s extra row: a window
   dropped after a STOP undoes its QSA indexer tails and PLE history advance — the stopped-reply-resume fix
   (42/50 → 0/50 in their gate).
5. `batch_slots_fit` (split_walk.hpp) + the start-up tip block (generate.cpp): "BATCH SLOTS THAT LEAVE TOO LITTLE:
   SAY WHAT LEAVES ENOUGH" — a recommend-never-force line naming --kv-resident / --batch n-1 / --max-context.
6. `check_stopped_window.py` + its unit test + the `prompt_ids` text parameter: the GPU gate for piece 4.
7. docs/BATCHING.md's paragraph for piece 5.

## 2. The mapping onto engines/qfn (the plan's "same shapes?")

| PR piece | our tree | call |
|---|---|---|
| 1. slot drafter rows | SAME SHAPE. The load site is generate.cpp's `--batch-mtp` slot loop (now :6875, was :6831) passing `o.spec` to `MtpDrafter::load`, whose guard is our exact error string ("mtp: max_t out of range", mtp.cpp:321) reached through our exact "batch MTP slot %d" line. The PR's `wide_read` arm (STRATA_SLOT_READ_WIDE: the drafter catches up a whole narrow window) has NO shape here — our slot drafters chain to what `set_max_drafts` allows (serial 1, piped `pm_drafts`, solo-in-place `solo_s_mtp - 1`), never past the window's rows. | PORTED as a fix, no switch: `slot_drafter_rows(spec, narrow) = min(spec, narrow)` (batch_groups.hpp), used at the load. |
| 2. window clamp at serve start | SAME SHAPE, same position: after the serve verifier's init, before `mtp.set_window_R` (now :11670-11683). Our error strings are exact ("verify: window size out of range" at verify.cpp:3331 `run`, :5303 `prestage`, :5316 `pl_launch`). Our window fields are --spec and --mtp-max-t; the PR's --lookup-max-t has NO shape here (no such flag; --lookup-chain is clamped 0..7 at parse, generate.cpp:3512, and raises --spec to at most kVerifyMaxT, :4093). | PORTED as a fix, no switch: `fit_solo_windows` (batch_groups.hpp) + the clamp and its one line. |
| 3. VRAM reclaim | SAME GOAL, DIFFERENT MECHANISM. The PR frees the sessions allocated past the kept count; OUR tree strands carves at four DROP SITES instead: the SessionState does not own its carve (`session_init` carves a caller's `base`, session.cpp:88-171; the struct has no destructor), and every `bslot_ss` resize/clear destroys sessions and not their cudaMalloc — an elastic slot with no budget left (:6647), the stages that carved more than the count that fits everywhere (:6674), a --batch that never got two slots (the `bslot_ss.clear()`, :6678), and the slots a batch window holds fewer of (:6687; reachable when a layer split's stages carve an odd fit). The PR's rope-table rebuild has NO shape here: a slot session borrows the stage session's RoPE table (`share_rope`, layer.cpp:3355; `owns_rope` is set only when `share_rope == nullptr`, :3467), so nothing dangles. The PR's free-under-`OnDevice` maps 1:1. | PORTED behind `SAGUARO_BATCH_SLOT_RECLAIM` (default OFF until the manager card A/B, per the plan): `slot_buf`/`slot_buf_bytes`/`slot_drop` at the four sites, one line when the switch is on and sessions went. Off = today's bytes byte for byte (the lambda returns at once; no new line, no new query). |
| 4. drop_window / stopped-reply-resume | NO SHAPE. Our serve never drops a window that ran: every batch window commits (`commit_slots` / `commit_slot_prefixes`, generate.cpp ~:17370), `keep` accounts for `sl.stop` AT THE DECISION (~:17361), a BSTOP ends a slot "at its next window" (`adm_bstop`, ~:19494) and a read a BSTOP reached keeps what it read (G10, ~:19492). There is no window whose state advanced and was then discarded, so there is nothing to undo. | NOT PORTED (recorded; the PR's own gate for it, piece 6, is a GPU tool for a path we do not have). |
| 5. batch_fit_tip start-up hint | Partial shape. The hint needs subsystems our tree does not carry: `split_walk.hpp`'s `draft_layer_need_bytes` / `dflash2_need_bytes` / `batch_slots_fit`, `host_available_memory`, the WSL check, the --kv-resident window walk. The report's gap list for top #2 does not name it (the reclaim + the two range guards). | NOT PORTED (a follow-up candidate if the manager wants the "say what leaves enough" line; our tree's nearest equivalents are the --batch warning lines at :6501/:6613/:6676/:6684 and the 1.3.6 reserve shrink). |
| 6. check_stopped_window.py + test | NO SHAPE — it gates piece 4's drop path, which we do not have; it is also a GPU tool (the manager's domain by the run rules). | NOT PORTED. |
| 7. docs/BATCHING.md paragraph | Documents piece 5. | NOT PORTED (rides with 5). |

**Reachability of the two guards, stated honestly**: today nothing that reaches them asks wider. `--spec` past
kVerifyMaxT is refused earlier — at the solo drafter's load (`mtp.load(..., mtp_t = o.spec)`, generate.cpp:6798 →
"mtp: max_t out of range" → exit 1; --batch-mtp requires --mtp, :6444) or at the verifier's init ("verify: the
window must hold 2..8 tokens", verify.cpp:838). The guards therefore change nothing in any current shape; they
stand exactly where the PR puts them (the load site; after the verifier's init) so a later change that adds a
window source or relaxes a gate gets the PR's behaviour — a cut window and a named line, or a capped drafter —
instead of a failed start or a server killed on its first wide window. That is why they are fixes with no switch
(the plan's "unless it is a pure crash fix"): they cannot move an answer, because the shapes they would move are
shapes that do not start or do not serve today.

## 3. What changed (files, per commit)

- **step 1** `a7c2d121d7` — `engines/qfn/include/strata/program/batch_groups.hpp`: `slot_drafter_rows` +
  `SoloWindows`/`fit_solo_windows` (+ `<algorithm>`), the PR's arithmetic in our shape, the PR's comments'
  equivalents naming what has no shape here; `engines/qfn/src/program/batch_groups_test.cpp`: the PR's checks
  adapted (the wide arm and the lookup field dropped; a 0 and a negative spec added).
- **step 2** `40922fbe65` — `engines/qfn/src/program/generate.cpp`: the slot drafter's load capped
  (:6871-6876); the serve-start clamp after `ver.init` (:11670-11683, one line naming what was asked and what
  runs, then `--spec`/`--mtp-max-t` cut).
- **step 3** `057f4b2b9c` — `engines/qfn/src/program/generate.cpp`: `SAGUARO_BATCH_SLOT_RECLAIM` (read once,
  :6552-6555), `slot_buf`/`slot_buf_bytes`/`slot_drop` (:6544-6573), the carve tracked at the allocation
  (:6587, :6621), the four drop sites (:6647, :6674, :6678, :6687), the one line when sessions went (:6700-6703);
  `tools/test_repeatable_switches.py`: the switch in REVIEW — "inert: --repeatable pins batch 0, so no batch slot
  sessions exist whose VRAM could be reclaimed".
- **step 4** `8e8e81bc35` — `CHANGELOG.md`: one bullet under 1.3.6 (unreleased); `NOTICE.md`: the credit paragraph
  (PR 8765, MIT, Copyright (c) 2026 Strata contributors, the URL; what is upstream's and what is this tree's);
  `docs/SETTINGS.md`: the switch's row in the batch table (default off, Strata's figures, "The same tokens");
  `tools/test_settings_doc.py`: its ENGINE_CHECKED entry (where every user-facing QFN switch is checked both ways).

`serve/qfn_engine.py` untouched (the generated-file rule). No CUDA/HIP source touched — the change is host-only
C++ (the reclaim's `cudaFree`/`munmap` arms are the allocation loop's own `#if` idiom).

## 4. Tests run and their results (all CPU, this host; one at a time)

- **batch_groups_test** (the module the PR's own tests ride in): `g++ -std=c++20` and `-std=c++17`, `-Wall
  -Wextra -Werror`, `-I engines/qfn/include`: ALL PASSED (the two new checks — "slot drafter rows: never above the
  window", "a request's own windows: cut to the verifier's rows, else unchanged" — plus every pre-existing check;
  the diff is purely additive, verified with `git diff | grep "^-"`). NOT run under ctest: the qfn configure
  FetchContent's llama.cpp from the network (`third_party/ggml` holds only patches), and the CMake target is the
  header-only single TU the g++ build compiles (one source, the include dir, no libraries) — the manager's ctest
  run covers it (§6).
- **tools.test_repeatable_switches**: 5/5 OK (the new REVIEW entry classified; no stale names; no overlap).
- **tools.test_settings_doc**: 5/5 OK (the SETTINGS.md row + ENGINE_CHECKED entry both directions).
- **generate.cpp host syntax**: `g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION='"0.1.49.2"' -I engines/qfn/include
  -I /usr/local/cuda/include`: rc 0 (the CUDA 13.1 toolkit's include dir; the only define the TU needs beyond the
  include path — found by the first run's four STRATA_VERSION errors, then clean).
- **tools/check_hip_compat.py**: rc 0. **tools/check_pre75.py**: 181 sources, rc 0.
- **sm_61 / CUDA 12.0-safe APIs**: the change carries no CUDA API (host-only C++; the reclaim's `cudaFree` call is
  the allocation loop's own, unchanged) — the plan's "CUDA 12.0-safe APIs" rule is satisfied trivially. sm_61 is a
  source scan here, not a build: CUDA 13.1 dropped compute_61 (Pascal needs CUDA 12.x; the house's own disclosure
  since int-136-buildfix). The real sm_61 build is the manager's (§6).
- **HIP syntax**: the helpers are pure C++ (no CUDA names, no inline PTX — check_hip_compat covers the tree); the
  reclaim's HIP arm is the same `cudaFree` the allocation loop already compiles under SAGUARO_USE_HIP. The real
  gfx1201 hipcc build is the manager's (no ROCm here).
- **Metal**: the reclaim's `munmap` arm compiles under SAGUARO_GPU_METAL by the allocation loop's own `#if`
  idiom (`<sys/mman.h>` is already included at the TU's top); no Metal SDK here — the real Mac build is the
  manager's. (The Mac's --batch runs at most 3 slots, batch_gate.hpp; the drop sites are shared code.)

## 5. Exactness, stated for the plan

- The two range guards (no switch): NO output bit changes — §2's reachability argument (they fire only in shapes
  that do not start or do not serve today).
- `SAGUARO_BATCH_SLOT_RECLAIM` (default OFF): OFF changes nothing (today's bytes byte for byte — the drop lambda
  returns at once, no new line, no new device query). ON moves stranded carves to the expert cache: residency
  changes which experts are resident, not what is computed — the same claim our CHANGELOG carries for the cache's
  size (1.3.6's reserve fix: "the cache's size changes no output bit, so no answer moves"). The PR's own framing
  is the same (VRAM accounting, no new arithmetic; up-strata-1209 §2 #2: "Exact"). The manager's A/B confirms
  greedy identity across the switch (§6) — the house's gate for any switch whose default may flip.

## 6. The manager's card batch (listed, not run — the no-GPU rule)

1. **The builds**: T4 sm_75 and P40 sm_61 (CUDA 12.x — the only toolkit with compute_61), gfx1201 HIP (the real
   hipcc build), Mac Metal. The change is host-only C++; these prove the tree builds, not the port.
2. **ctest**: `batch_groups_test` (and the suite around it) under the real configure.
3. **The reclaim A/B** on a small card, the PR's shape: `--serve --batch N --max-context 262144` where not all N
   slot sessions fit (a 12 GB card at 256K is the PR's measurement host; on our cards, force a drop with a large
   `--max-context` or a layer split whose stages carve different counts). Arms: unset vs
   `SAGUARO_BATCH_SLOT_RECLAIM=1`. Read: the expert cache's line (the expert count — Strata's 502 → 2251 is the
   template), free VRAM, the `SAGUARO_BATCH_SLOT_RECLAIM:` line, and tok/s (Strata: 65 → 122).
4. **The exactness gate**: greedy output identity across the switch (the same prompt set, unset vs =1, bitwise —
   tools/qfn/kl.py is not needed if the bits hash equal; the house's golden gate applies).
5. **The drop paths themselves** (each with the switch on): (a) a --batch that never gets two slots (fit < 2 →
   the `bslot_ss.clear()`), (b) a layer split whose stages carve different counts (the same-count resize),
   (c) an elastic slot with no budget left (SAGUARO_ELASTIC_SLOTS=1/2, the budget-short resize), (d) the odd-fit
   window resize (§2's site-4 shape). Each should print the reclaim line and start clean.
6. **The guards' lines**: `--batch-mtp --spec 16` (expect: today's clean refusal at the solo drafter's load — the
   slot cap makes the slot site self-defending, the refusal stands) and a hypothetical wide-window shape for the
   clamp's line (no current shape reaches it; §2).
7. **The repeatable gate**: `--repeatable` with the switch on (the REVIEW entry claims inert: batch pinned 0).

## 7. Open questions

1. **The elastic budget's over-reservation for dropped slots** (pre-existing, opt-in): the elastic drop site
   (:6647) resizes after `qsa_slot_budget_add` sized the budget for ALL allocated slots (:6640) — a dropped
   elastic slot's share of the budget stays reserved, and the expert cache is sized around it. There is no budget
   shrink API (`qsa_slot_budget_give` returns CHUNKS, layer.hpp:553). Orthogonal to the carve reclaim (which the
   default, non-elastic path covers whole); left for a follow-up if the manager A/Bs with SAGUARO_ELASTIC_SLOTS.
2. **The elastic VMM mappings of dropped sessions** (pre-existing): a dropped elastic session's VMM ranges are not
   returned by this port — the SessionState has no destructor, and only the base carve is freed. Same family as 1.
3. **The keep/commit interleaving** (pre-existing, narrow; NOT analyzed here): a BSTOP landing between the keep
   decision (`!sl.stop` read, ~:17361) and the commit (`commit_slots`, ~:17370) could commit one row more than
   the slot emits (the emission loop ends at "cancel" after the first). `BSlot.stop` is a plain bool
   (generate.cpp:15390) that `adm_bstop` writes, and `adm_bstop` can run on the admission worker thread (e.g.
   :25336's BSTOP handling). The PR's drop_window does not address this shape (Strata drops the window; we commit
   and trim). Whether a cancelled slot's session state is reused without a reset on the next admission decides
   whether it matters — not verified here; listed for the manager.
4. **batch_fit_tip** (the PR's start-up hint, piece 5): not ported (§2) — it needs the split_walk arithmetic and
   the host-memory/WSL checks our tree does not carry. A follow-up candidate if the manager wants the line.
5. **The CHANGELOG's duplicate "### Saguaro 1.3.6 (unreleased)" header** (from the 1.3.6-dev merge, 39e2655b4f;
   the pcie port disclosed the same): the bullet rides under the first (non-empty) one; the merges own the
   section's consolidation.
6. **The ggml pin**: not engaged — no cmake build was run here (§4); the manager's configure FetchContent's
   llama.cpp at the pin (3cf03257) or takes SAGUARO_GGML_DIR.

## 8. House notes

- Four named-path commits (steps 1-4), no `git add -A`, no attribution lines (no Co-Authored-By / Claude-Session /
  Assisted-by), the source credited in NOTICE.md and the commit bodies (Strata PR 8765, Niko1221/Strata, MIT).
- This REPORT is force-added past the shared `.git/info/exclude` that names REPORT-*.md (a setup artifact outside
  the worktree; git add refuses it as ignored) — the house way; named-path commit of this file only; the entry
  left as it is. The PLAN is left uncommitted per the plan's rule. scratch/ holds the PR diff and the test
  binaries (gitignored).
- No GPU, no engine, no nvidia-smi; nothing outside the worktree read, listed or written (the gh CLI's network
  read of the public PR is the plan's own instruction); no sub-agents; one request at a time; `serve/qfn_engine.py`
  untouched (and `engines/qfn/serve/server.py` + `tools/saguaro/extract_qfn_engine.py` were not needed — no
  generated-file change).