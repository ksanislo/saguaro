# Review of `df410dc9e..HEAD` (Q11 round 2 — `SAGUARO_CKPT_SPREAD` after the five fix commits)

**MERGE-WITH-NITS** — round 1's High (the two automatic session-dir writers) and Medium (the settle's
un-ordered chain) are genuinely fixed and CPU-pinned, the OFF switch is byte-identical, the generated
file owes nothing, and all eight named CPU modules re-run green here (4841/25/PASS/238/124/73/97/86).
What is left is one shape the finding-2 fix missed — the main chain's own `spread_keep` call never
orders or validates its input, and un-ordered chains reach it — plus the same class of silent
downgrade at the two automatic writers; both re-open, in narrow shapes, the coverage Q11 exists to
give, never worse than the pre-Q11 rule. None blocks a merge; all are worth a follow-up commit.

Scope: `git diff df410dc9e9ae910821a74420ab192da21c1d000f..HEAD` (23 files, +1265/−81, HEAD `b73606503`,
working tree clean) against `PLAN-q11-qfn-ckpt-spread.md`, `REPORT-q11-qfn-ckpt-spread.md` and
`FIX-REPORT.md`. Round-1 findings re-verified fixed: the `disk_checks_of` helper
(`engines/qfn/src/program/generate.cpp:11234-11282`, used at `:11288` and `:11372`); the settle's
`std::stable_sort` (`generate.cpp:17700-17703`) with the precondition pinned in
`engines/qfn/src/core/conversation_cache_test.cpp:827-841`; the allocation-free preflight
(`engines/qfn/src/core/conversation_file.cpp:1297-1309`).

## Medium

1. **The main chain's spread walk is the one `spread_keep` caller that neither orders nor checks its
   chain — and un-ordered chains reach it.** `generate.cpp:12110-12134` feeds `lens` built from
   `checks` in list order straight into `spread_keep`. Every other caller handles the ordering the
   rule's own doc demands (`engines/qfn/include/strata/core/conversation_cache.hpp:82-84`): the slot
   settle sorts (`generate.cpp:17700-17703`), the hand-off sorts twice (`:25197`, `:25223`), the file
   pick checks and downgrades (`conversation_file.cpp:1227-1231`). But a batch slot's chain is NOT
   length-ordered by design — the read appends grid points and then the message / turn checkpoints
   unconditionally (`generate.cpp:18550-18552`, `:19357-19359`), and `keep_stopped_read` pushes its
   msg/turn behind the settled points (`:17743-17744`); a grid target between the last turn boundary
   (`batch_read.hpp:117-129` admits this is `admit_turn_cut`, not the prompt end) and `n` inverts the
   tail — the exact shape `conversation_cache_test.cpp:827-841` pins as dropping every point below the
   newest two. That raw order reaches the main chain at `generate.cpp:21706` (the resumed-partial copy
   `for (const ConvCheckpoint& c : bs[slot_source].checks) checks.push_back(c)`), and un-ordered chains
   ride back in through parked images (`checks = std::move(incoming->checkpoints)`, `:21857`;
   `:20902`) — nothing ever sorts the main chain (no `sort`/`stable_sort` over `checks` exists). The
   walk then anchors its first target at `floor(lens[n-1]/spacing)*spacing` and lands its cursor on
   list-position, not depth: the test's own fixture `{32768…212992, 150000}` keeps a gap > the spacing,
   and `{48K, 52K, 66K}` keeps only `{52K, 66K}` — a divergence below 52K re-reads from 0, the incident
   behaviour, in a corner the round-1 fix-2 write-up says it closed. Sort `checks` by `ids.size()`
   (stable, moving whole items) in the ON branch at `:12110`, or feed `lens` through an order map as
   `:25193-25203` does. OFF mode untouched.

2. **The two automatic writers can silently fall back to a one-checkpoint file on exactly the
   slot shapes they were fixed for.** `disk_checks_of` picks through `session_save_checkpoints` →
   `session_checkpoint_indexes`, and an un-ascending chain silently returns the deepest-only choice
   (`conversation_file.cpp:1227-1231, 1249-1251`; `session_save_selected` likewise,
   `engines/qfn/include/strata/core/conversation_file.hpp:217-226`) with **no log line** — unlike the
   RAM refusal, which logs one (`generate.cpp:11276-11277`). Since finding 2's shape says a slot's
   chain is un-ordered whenever a saved grid point sits above `msg_at`/`turn_at` (last user message or
   tool result crossing a 16K/32K boundary — the agent workload of the incident log), the per-turn
   save / spill of such a conversation writes the old single checkpoint, and the restart restores the
   one checkpoint Q11 removes. `REPORT-q11-qfn-ckpt-spread.md` card-test 4b ("grow a long conversation
   in one slot … the restored chain must hold the spread points") will therefore flake depending on
   where the last message boundary fell. Sort in `disk_checks_of` before the pick (it already copies),
   or log the un-sorted fallback with the same one-line shape as the RAM fallback so the card run can
   tell the two refusals apart.

## Low / nits

3. **`spread_max_checkpoints` can be smaller than what the writer writes when many checkpoints are
   pinned.** `conversation_cache.hpp:90-112` keeps EVERY pinned item and `session_save_reclaim`
   preserves all pins (`include/strata/core/session_save_reclaim.hpp:51-56`), but the bound reserves
   only `+2+2+8` beyond the targets (`conversation_cache.hpp:118-121`) and it is the session read
   limit (`session_max_ckpt_count`, `generate.cpp:328-334`) — a pin-heavy chain would write a file the
   reader then refuses. Pins are few by the caller's convention (conv_cache policy header,
   `include/strata/program/conv_cache.hpp:63-66`), so this is theoretical; worth one sentence where the
   bound is documented, or count the actual pins into the pick.

4. **The batch note lacks the two guards its own resume site uses.** `generate.cpp:18011-18014` fires
   on `sl.cached && !sl.tainted && !sl.img && sl.cvec == cvec_cached` but omits `!fresh` and
   `pre(sl.ids)` that the reuse rule right above applies (`:17956-17957`); after a `slot_admit_fit`
   restart (`fresh`, `:17949`) or when the slot's conversation is not a prompt prefix, the line names
   a conversation the read was not matched against — noise in the family of open question 1, and the
   main path already logs LCP≈0 lines per
   `REPORT-q11-qfn-ckpt-spread.md` §3. Diagnostic output only.

5. **`session_save_peak_bytes(const std::vector<const ConversationCheckpoint*>&)` is production-dead
   since fix 3** — `session_save_checkpoints` sums through `session_save_peak_bytes_total` instead
   (`conversation_file.cpp:1293-1309`); only `conversation_file_test.cpp` uses the overload now. Fine
   to keep (public header, tested), or mark it test-facing.

6. **`peek_of`'s stale tail comment.** `src/core/session_dir.cpp:42` still says `// the file's one`
   above `session_deepest_checkpoint(image.checkpoints)`; the function header comment right above it
   was corrected in fix 1, this one was not. The behaviour is right (the index entry must name the
   deepest of what the file carries, and `FIX-REPORT.md` §1 re-checked that it is always inside the
   carried set).

7. `generate.cpp` cannot even be `-fsyntax-only`'d in this worktree (no CUDA/HIP toolkit;
   `include/strata/platform/hip_compat/cuda_runtime.h` maps onto `hip/hip_runtime.h`, which is not in
   the tree) — `FIX-REPORT.md:134-141` states this honestly, but it contradicts the round-1 review's
   "passes `-fsyntax-only`" line, which this environment cannot reproduce. What can be checked was:
   `scratch/check_disk_checks_api.cpp` (the signature pin for every call `disk_checks_of` adds)
   compiles clean against the headers, and the `disk_checks_of` body is line-for-line the working
   `SAVE` block's shape (`generate.cpp:20646-20672`). The manager's build owns the real compile.

## Verified good (with what backs it)

- **Round-1 finding 1's fix is real and OFF-safe**: `disk_checks_of` OFF or empty-chain takes
  `session_deepest_checkpoint` alone with no preflight and no line (`generate.cpp:11240`), byte-equal
  to the old writes at `:11288`/`:11372`; on refusal it logs ONE line and still writes the deepest
  (`:11274-11280`); the RAM preflight is the SAVE command's own (`conversation_memory_admit` against
  `--conversation-cache-min-free-mib`, `:11264-11273`). The layer-split-post park spill still writes
  no checkpoints (empty chain ⇒ `one()`), as before and as the report now states.
- **OFF-mode byte identity everywhere else**: the `checkpoint_at` spread branch is an `if (...) {}
  else` whose `else` is the untouched cap+victim loop (`generate.cpp:12110-12136`); `--prompt-cache 0`
  still saves nothing (`:11975`); settle/grid/hand-off reduce to `slot_grid_buckets >= 2` + the old
  keepers (`:17706-17708`, `:18044-18052`, `:25204-25206`); `session_max_ckpt_count` off is the old
  `max(prompt_cache, 1)` (`:328-334`) at all five read-limit sites; `session_checkpoints_to_save`,
  `deepest_pick` and `picks_of` off reduce to `session_deepest_checkpoint`, whose pinned-wins / earliest-
  tie rule is exactly the old inline choice (`conversation_file.cpp:1262-1272` vs the pre-change
  `deepest_pick`); `session_save_reclaim` with `spacing 0` equals the old single-`keep` loop,
  `session_save_selected` checking the deepest before any tail logic (`conversation_file.hpp:217-226`).
- **The reclaim stays exact while erasing**: re-asking `session_save_selected` on the shrinking chain
  cannot mis-answer — the original newest-two are always kept and always above any still-unvisited
  index, so `i + 2 >= n` never re-tails a lower item, and a passed-over item is above every remaining
  target in both walks; `need` is summed once from the selected bytes, which erasures never change
  (`session_save_reclaim.hpp:127-161`). `deny_alloc = true` in the suite still guards allocation
  freedom (`session_save_reclaim_test.cpp:59,126-130`).
- **The `spread_keep`/`session_save_selected` pair agree** on tail, pins, targets, break-at-j==0 and
  the un-sorted fallback, so the reclaim preserves exactly the file's set (`conversation_cache.hpp:90-
  112` vs `conversation_file.hpp:217-241`); picks-of idempotence (re-picking the carried set at append
  time keeps it — `session_log.cpp:134-157`) was walked for the 229K fixture and holds.
- **Root/pins**: the solo chain passes `root_index` (pins item 0 when there is no system root,
  `conv_cache.hpp:104-109`), matching the off-mode victims (#2228/#3090); the file pick and slot keeper
  take the no-extra-pin default, matching the old file choice.
- **Locks/threads/stdout**: no new locks anywhere in the diff (`conversation_memory.cpp` has none;
  `sample_host_memory` is a probe); `checkpoint_spread_tokens` is a magic static
  (`conversation_cache.hpp:74-80`); both note sites are single unbuffered `fprintf(stderr, …)` calls
  (`include/strata/program/conv_cache.hpp:259-278`) printed from the requesting/admitting thread, one
  line per condition; the temporary `("batch slot " + …)` lives to the end of the full-expression
  (`generate.cpp:18013-18014`); `sl.ids` is untouched between the resume decision (`:17957`) and the
  note (`:18013`) — its next write is the read-completion at `:18548`; the `src_copy` case that raises
  the resume is skipped by the note's own gate. No stdout (`INFO`/`BRE`) line changed shape.
- **Generated file**: `serve/qfn_engine.py`, `engines/qfn/serve/server.py` and
  `tools/saguaro/extract_qfn_engine.py` are empty in the range (`git diff` → 0 lines), so no
  re-extraction is owed.
- **Tests really exercise the change**: the kept-set arithmetic, start-anchor stability, the ordering
  precondition, pins/root/off, `spread_max_checkpoints`, `spread_grid_new` windows/dedup/off, the file
  pick + un-sorted fallback + peak, the reclaim survival set (incl. the pinned root below the last
  target), and the LCP/condition boundaries all run and pass here; the four folder suites pin
  `SAGUARO_CKPT_SPREAD=0` at `main()` entry before the knob's first read, so their one-checkpoint
  expectations describe the off rule.
- **Hygiene**: no secrets, no paths outside the repo in the diff (folder tests honour `TMPDIR`, run
  here with `TMPDIR=./scratch`); none of the 13 commits carries Co-Authored-By / Claude-Session /
  Assisted-by trailers; `ref/diag-1529-1533.log`, the plan's evidence, is in the tree; `git status`
  clean.

## CPU test modules run (this review, one at a time, `g++ -std=c++20 -I engines/qfn/include`,
binaries under `scratch/`, `TMPDIR=./scratch`; no GPU touched, nothing run on a card)

| module | result |
|---|---|
| `conversation_cache_test` | 4841 checks passed |
| `slot_grid_test` | 25 checks passed |
| `conv_cache_test` | PASS |
| `conversation_file_test` (`-DSTRATA_NO_RLIMIT_TEST`) | 238 checks passed |
| `session_save_reclaim_test` | 124 checks passed |
| `session_log_test` | 73 checks passed |
| `turn_save_test` | 97 checks passed |
| `session_dir_test` | 86 checks passed |

plus: `scratch/check_disk_checks_api.cpp` `-fsyntax-only` clean.

## Left to the manager (GPU — deliberately NOT run here)

1. `ctest` in `engines/qfn` on the card box — the first real compile of `generate.cpp`, then every
   GPU-side suite (`FIX-REPORT.md` §"Left to the manager").
2. The report's card-test list (`REPORT-q11-qfn-ckpt-spread.md:220-239`) in its two-writer form —
   item 4b through the automatic turn-save/spill restart with a mid-history edit (both file formats,
   `SAGUARO_CKPT_SPREAD=0` as the A/B) is where review finding 2 here would show as a restored
   one-checkpoint chain; the finding-2 resume shape (a prefix-cut resuming within ~one spacing); the
   RAM-pressure `carries the deepest checkpoint of N` line; and the parked-RAM watch against
   `--conversation-cache-mib`.
3. For finding 1/2 above specifically: a slot conversation whose final user message spans a 32K target,
   then (a) the next admission's deep re-read and (b) a turn-save restart with an edit under the newest
   points — the expected symptoms if unfixed are a re-read gap > one spacing and a file that carries one
   checkpoint with no log line.
