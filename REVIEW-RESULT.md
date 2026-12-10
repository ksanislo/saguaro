# REVIEW-RESULT — port-batch-vram-reclaim (Strata PR 8765: --batch VRAM reclaim + crash fixes)

MERGE-WITH-NITS.

Reviewed `git diff 39e2655b4f..HEAD` (5 commits: a7c2d121d7 step 1, 40922fbe65 step 2, 057f4b2b9c step 3,
8e8e81bc35 step 4, 8912868aca the REPORT; 9 files, +290/-2) against PLAN-port-batch-vram-reclaim.md and
REPORT-port-batch-vram-reclaim.md. No correctness bug found; the switch-OFF path is byte-identical; the two
unconditional guards are unreachable in every current shape (re-derived independently below); the reclaim covers
all four drop sites with correct device, ordering and bookkeeping. Findings are low/informational only — none
owes a code change. Verdict rationale and the full check list follow; the manager's GPU batch (REPORT §6) stands
as written and my review adds nothing to it.

## Findings by severity

### Low

- **LOW-1 — the reclaim line can in principle over-count (generate.cpp:6563-6569).** `slot_drop` increments
  `reclaim_bytes`/`reclaim_n` before the `cudaFree` result is known and drops the pointer either way, so a failed
  free would print VRAM "free for the expert cache" that is still stranded. Practically unreachable: the free runs
  under the allocating stage's device (generate.cpp:6562) on a live pointer, and the house idiom already ignores
  cudaFree's result at the allocation loop's own failure path (generate.cpp:6609, `(void) cudaFree(buf)`). No
  action owed; noted so the manager reads the `SAGUARO_BATCH_SLOT_RECLAIM:` line as "dropped", not "proven freed".

- **LOW-2 — the serve clamp's gate checks --spec only (generate.cpp:11678).** `if (ver.max_t() < o.spec)` does not
  fire when `o.mtp_max_t > ver.max_t() ≤ o.spec`, leaving `o.mtp_max_t` above the verifier's rows. Harmless today:
  every use of `o.mtp_max_t` takes a min with `o.spec` (generate.cpp:6713 `solo_s_mtp`, :15204 `S_mtp`, :29196),
  and whenever the gate does not fire it has just established `o.spec ≤ ver.max_t()`; the gate is also the
  upstream PR's own (scratch/pr8765.diff:310), so the port is faithful. Worth knowing if a later change ever feeds
  `--mtp-max-t` to a window directly.

### Informational

- **INFO-1 — the clamp's line assumes a batch shape (generate.cpp:11679-11680).** "the batch slots' drafts keep the
  windows at …" would read oddly if the clamp ever fired on a non-batch serve. Unreachable today (verification 3
  below) and the wording is the PR's; no action.

- **INFO-2 — with SAGUARO_ELASTIC_SLOTS + the reclaim ON, the fit count itself can move.** The site-1 drop
  (generate.cpp:6647) happens inside the per-stage allocation loop, so the freed carve is visible to later stages'
  `cudaMalloc` and a later stage may carve more slots than it would with the switch off — a different `o.batch`
  shape, not just a different residency. The default (non-elastic) path is unaffected: its drops (generate.cpp:6674,
  :6678, :6687) all run after every stage has allocated. Disclosed by the report's open questions 1-2 (the elastic
  budget's over-reservation and the dropped sessions' VMM mappings, both pre-existing) and covered by the manager's
  A/B and the greedy-identity gate across the switch (REPORT §6 items 3-5).

- **INFO-3 — the REPORT's force-add past the shared exclude.** REPORT §8 says the REPORT was force-added past a
  shared `.git/info/exclude` that names REPORT-*.md ("the house way"). That exclude file sits outside the worktree,
  so I could not verify the claim from here; the commit itself is clean (one named file) and matches the pattern of
  the earlier REVIEW-RESULT commits in this repo's history (e.g. 50002c54a9, e70de2d607), which record the same
  practice.

## Verification (the brief's checklist, with what I ran and read)

1. **Diff scope and hygiene.** Five named-path commits, one per step plus the REPORT; no `git add -A` residue (each
   commit touches only its step's files); no Co-Authored-By / Claude-Session / Assisted-by trailers in any message;
   working tree clean; scratch/ and tools/__pycache__ gitignored (.gitignore:17, :22).

2. **Generated-file rule.** `git diff 39e2655b4f..HEAD -- serve/qfn_engine.py engines/qfn/serve/server.py` is
   empty — the generated file is untouched, and no server-side change was needed (the port is engine C++ + docs +
   tests only).

3. **Feature OFF must be byte-identical.** `SAGUARO_BATCH_SLOT_RECLAIM` is read once (generate.cpp:6552-6555,
   non-empty and not leading-'0'); `slot_drop` returns at once (:6561); `reclaim_n` stays 0, so the new line
   (:6700-6703) never prints; `slot_buf`/`slot_buf_bytes` are host-side bookkeeping with no device call and no
   output. The two guards ship without a switch (the plan's "unless it is a pure crash fix") — and both are
   unreachable in every shape that runs today, which I re-derived rather than took on report:
   - **Guard 1, the slot drafter's rows (generate.cpp:6874-6876).** `slot_drafter_rows(o.spec, kVerifyMaxT)` differs
     from the old bare `o.spec` only when `o.spec > 8`. `batch_mtp` requires `--mtp` non-empty, `--spec >= 2` and
     `--batch >= 2` (the gate's `why` list, generate.cpp:6444-6447), and `--pipeline-windows` is forced to 0 with
     `--batch` (generate.cpp:5280-5286), so the solo drafter's load runs first with `mtp_t = o.spec`
     (generate.cpp:6798-6799) and refuses `o.spec > 8` at "mtp: max_t out of range" (mtp.cpp:321) → exit 1 before
     the slot loop ever runs. On Metal the slot loop never runs at all (the gate's `on_mac` arm, generate.cpp:6440).
   - **Guard 2, the serve-start clamp (generate.cpp:11678-11684).** After `ver.init` succeeds, `max_t_` is
     `batch_mtp ? kVerifyMaxT : max(o.spec, min(o.batch, kVerifyMaxT))` (verify.cpp:830, called at
     generate.cpp:11665-11666), which is `>= o.spec` in every branch, and init refuses `max_t > kVerifyMaxT`
     (verify.cpp:838-840) — so `ver.max_t() < o.spec` is false in every reachable shape, including Metal's
     early-return path (where `batch_mtp` is always off, above). The clamp's cut itself is faithful to the PR
     (same gate, same `fit_solo_windows`, pr8765.diff:308-313; the PR's `--lookup-max-t` field has no shape here —
     no such flag, `--lookup-chain` clamped 0..7 at parse, generate.cpp:3512, and `--spec` raised to at most 8 at
     :4093).
   So both the plan's switch rule and the brief's OFF-unchanged rule hold; the report's reachability statement
   (REPORT §2) is accurate.

4. **Reclaim correctness (switch ON).** All four `bslot_ss` drop sites are covered — a whole-tree grep of
   `bslot_ss` finds no other resize/clear: the elastic budget-short drop (generate.cpp:6646-6647), the
   same-count resize (:6673-6674), the `fit < 2` clear (:6678-6679), the window-count resize (:6686-6687).
   `slot_buf` mirrors `bslot_ss` exactly (lockstep push at :6620-6621; on an allocation failure both skip and the
   buf is freed in place, :6603-6618), so the `> fit` / `> n` guards cannot miss or double-free. Sessions are
   destroyed before their carves are freed at sites 1/2/4; at site 3 the carves go first (:6678 before the
   `bslot_ss.clear()` at :6679) — harmless because SessionState has no user destructor (session.hpp:32; nothing in
   engines/qfn declares `~SessionState`), so nothing dereferences the carve between the two. `cudaFree` runs under
   the allocating stage's device via `OnDevice` (generate.cpp:6562), whose nesting is safe (on_device.hpp:12-17
   saves/restores the previous device and does nothing when it is already current — site 1 nests inside the stage's
   own `OnDevice`). The Metal arm's `munmap` length matches the `mmap` (generate.cpp:6596 vs :6567; `<sys/mman.h>`
   included at :3). Dropped sessions are never referenced afterwards: the slot-drafter loop runs `b < o.batch`, and
   `o.batch` is the post-drop `fit` (:6680, :6690), with the drafters carved from the kept sessions
   (:6874-6886). The expert cache opens after the block (generate.cpp:8197), so the freed VRAM is what its line
   claims. The "no rope-table rebuild needed" claim checks out: a slot session requires `share_rope`
   (session.cpp:110-113), borrows the stage's cos/sin (layer.cpp:3354-3356), and `owns_rope` is set only when
   `share_rope == nullptr` (layer.cpp:3459-3467). The PR's `wide_read` arm has no shape here (no STRATA_SLOT_READ_WIDE
   anywhere in engines/qfn; the slot drafters chain to `set_max_drafts`, generate.cpp:6883, and `pm_drafts` is
   clamped to `o.spec - 1`, :6717-6721) — the helper's comment says so (batch_groups.hpp:86-88).

5. **Locks, threads, stdout interleaving.** No new locks and no new threads; the reclaim runs single-threaded in
   `main` at start. Every new print is one `fprintf(stderr, …)` (the reclaim line, generate.cpp:6700-6703), before
   any worker starts — no stdout line-interleaving surface added.

6. **Tests — re-run by me, CPU-only, one at a time (the modules the report names; the plan names no more):**
   - `batch_groups_test` built fresh with `g++ -std=c++20` and `-std=c++17`, `-Wall -Wextra -Werror`,
     `-I engines/qfn/include`: **all passed**, including the two new checks ("slot drafter rows: never above the
     window", "a request's own windows: cut to the verifier's rows, else unchanged") — the helpers' arithmetic is
     exercised, and the diff to the test is purely additive.
   - `tools/test_repeatable_switches.py`: **5/5 OK**. The new REVIEW entry is accurate — `--repeatable` refuses
     `--batch > 0` outright (repeatable.hpp:71-72) and pins batch 0 (:86), so no batch slot session can exist.
   - `tools/test_settings_doc.py`: **5/5 OK** (the SETTINGS.md row in the batch table, docs/SETTINGS.md:2306, and
     the ENGINE_CHECKED entry both directions).
   - `generate.cpp` host syntax: `g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION='"0.1.49.2"' -I engines/qfn/include
     -I /usr/local/cuda/include`: **rc 0**.
   - `tools/check_hip_compat.py`: **rc 0**; `tools/check_pre75.py`: **181 sources, rc 0**.
   - Coverage note: the CPU tests exercise the guards' arithmetic and the docs/tests around the switch; the wiring
     into generate.cpp is syntax-checked only, and the card behaviour (the reclaim's win, the four drop paths, the
     guards' lines) is the manager's batch (REPORT §6) — correct scoping, since the guards are unreachable without
     a GPU shape and the reclaim is a VRAM-accounting change.

7. **Plan compliance.** Source credited in NOTICE.md (MIT License, Copyright (c) 2026 Strata contributors, the PR
   8765 URL, and what is upstream's vs this tree's — NOTICE.md:17-23) and in every commit's body; MIT/Apache only;
   the reclaim behind `SAGUARO_BATCH_SLOT_RECLAIM`, default off until the manager card A/B; the crash fixes
   unconditional per the plan's carve-out; exactness stated (REPORT §5 and the CHANGELOG bullet — the guards move no
   output bit because no reachable shape fires them, and the reclaim moves VRAM between the stranded carves and the
   expert cache, residency not arithmetic); CHANGELOG one line under 1.3.6 (CHANGELOG.md:25 — under the first of the
   two pre-existing "### Saguaro 1.3.6 (unreleased)" headers, which base 39e2655b4f already carried at :22 and :26,
   disclosed as REPORT open question 5); each PR piece mapped onto engines/qfn with a same-shape answer (REPORT §2,
   including the honest NOT-PORTED records for pieces 4-7 and their reasons); the GPU checks listed for the manager
   (REPORT §6) and complete against the change.

8. **Report line references spot-checked (all accurate):** mtp.cpp:321 (the load guard), verify.cpp:838/3331/5303/
   5316 (the window checks), layer.cpp:3355/3467 (share_rope / owns_rope), session.cpp:88-171 (session_init carves
   the caller's base), layer.hpp:553 (`qsa_slot_budget_give`), generate.cpp:15390 (`BSlot`'s plain-bool `stop`),
   :3512 (the --lookup-chain clamp), batch_gate.hpp:12 (`kMetalMaxSlots = 3`).

9. **No secrets, no outside paths.** The diff adds only in-repo paths, public URLs and error strings; nothing reads
   or writes outside the worktree (the `gh` read of the public PR diff is the plan's own instruction and its copy
   sits in gitignored scratch/).

## Left to the manager

Nothing beyond REPORT §6's list — it stands as written (the sm_75/sm_61-CUDA-12.x/gfx1201/Metal builds, ctest's
`batch_groups_test`, the reclaim A/B at the PR's shape, the greedy-identity gate across the switch, the four drop
paths each with the switch on, the guards' lines, the `--repeatable` gate). This review ran no GPU anything and adds
no GPU work; LOW-1's line-reading note above is the only thing to carry into the A/B readout.

REVIEW-RESULT.md is the only file written and committed; named-path commit of this file only, force-added past the
shared exclude that names it, the house way for the task's review.