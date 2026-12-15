# REVIEW-RESULT - int-ds4-1310: MERGE-WITH-NITS

Reviewed `git diff 482bf006e05f4410fa4501245d7d1528f2b0156d..HEAD` (the four --no-ff merges 852437432e /
5ce6160c2d / 8703dd4d22 / 04080a9f88, the cleanup 44e938c0bb, the report 41ec18faa0; 18 files, +1156/-9, the
report itself +183 of it - the report's "+973/-9 over 17 files" checks out exactly) against
PLAN-int-ds4-1310.md and REPORT-int-ds4-1310.md, read-only. No correctness bug found; the merge is faithful to
all four branches and to the plan (order, --no-ff per branch, the one REVIEW-RESULT.md add/add conflict quoted
in 8703dd4d22 and resolved to the plan's agent-file clause, the five branch agent files git rm'd in 44e938c0bb -
`git ls-files` confirms the tree is clean of REPORT-*/PLAN-*/REVIEW-*/scratch/ except this task's own report,
committed per the plan's ask and the house pattern). Three NITs, all cosmetic or observability-only; none blocks
the card batch.

## What was checked (and how)

- **Merge structure**: the graph matches the report's table - four merge commits, each with the plan's branch tip
  as second parent (e966adac96 / 5bbd30fb37 / 31e334c6ab / 77c3f9c825), in the plan's order; merge 1's first
  parent is the base 482bf006e0 (clean by construction, as claimed). The conflict resolution is recorded in
  8703dd4d22's message with both sides quoted, per the plan.
- **The net diff against base** was read file by file (the only correct review surface for a merge sequence):
  the arch-tables mechanism (src/ds4/ds4_arch_defaults.{hpp,cpp}, the call at src/ds4/ds4_main.cpp:5569-5613),
  the zero-copy combine (src/ds4/ds4_model.cu:2246, 5644, 28488-28491), the lookup skip
  (src/ds4/ds4_sfx_skip.hpp, include/maya/spec/suffix_drafter.hpp's two predicates, round()'s skip block at
  src/ds4/ds4_main.cpp:541-563, Lookup::t_mtp at :436/:591, Model::drafts_sampled_at at
  src/ds4/ds4_model.cu:29570), the recent-pick signal (src/ds4/ds4_prefetch_recent.hpp, the wiring at
  src/ds4/ds4_model.cu:2296-2301, 5877-5884, 6080-6083, 15355-15379, 15402-15421, 15552-15565, 19077,
  19170-19179), the docs/CHANGELOG/NOTICE/CMakeLists changes and the three tests.
- **Feature-OFF byte-identity**: zero-copy - `zc_combine` false keeps `halloc`, the `cudaMemcpyAsync` and
  `combine(d.ed, ..., d.cpu_part, ...)` (ds4_model.cu:5644, 28489, 28491), term for term the base's.
  Lookup-skip - the skip block is unreachable with `sfx_skip` false (ds4_main.cpp:541); the one new off-path
  write is `lk->t_mtp = keep + 1` (ds4_main.cpp:591), an unobservable member store (the branch review's NIT-1,
  disclosed). Prefetch-recent - every touchpoint is behind `pf_recent > 0` (ds4_model.cu:15402, 15552, 19170,
  6080); `pf_heat` returns immediately at 0 (15360); the end-of-run line is gated by
  `s.pf_recent > s0.pf_recent` (ds4_main.cpp:6022), false at 0. The one reordering - xp_ask's `m <= 0` check
  moved below the recent pass (the split check sits at ds4_model.cu:15545 and :15565) - is side-effect-free
  and identical in behaviour at `pf_recent == 0` (both branches `continue`). Arch-tables - the mechanism is
  default-ON but the tables ship
  empty, so apply sets nothing and prints nothing; the only new off-path behaviour is the read-only driver
  queries (cudaGetDeviceCount + the per-device attribute/property reads), disclosed as the branch's nit;
  verified the block sits after the --version (:5433), --help (:5470) and --pack-info (:5483) returns and
  before `maya::ds4::Model m` (:5615), so those paths never touch a GPU and the tables land before the load
  reads any switch, as the plan and comment say.
- **Locks / threads / stdout**: no new lock and no nested acquire - the recent-pick ring `pf_rec` is
  mutex-free by design and its three touchpoints (record at ds4_model.cu:19179, the reads inside ahead_ask and
  xp_ask) are all inside `serve_lane()` (:18967), one thread, launched once (:6107); xp_ask's recent pass runs
  under the existing `xp_mu` but touches no other lock (pf_heat / prefetch_candidates are pure; store->guess
  takes the store's own lock, never xp_mu - and ahead_ask is never called under xp_mu). The pf_heat/pf_heatv/
  pf_cand/pf_ids scratch are serve_lane-confined, as the comments say. Every new start-up / end-of-run line
  (ds4_main.cpp:5634, 6023; ds4_model.cu:5878-5884; the arch-tables' apply line) goes to stderr, so the
  stdout T-line stream is untouched; the arch-tables line prints single-threaded, before Model's threads exist.
- **Generated files**: `serve/qfn_engine.py` - empty diff vs the base (checked), untouched by any merge.
  `serve/env_switches.py` - regenerated; re-ran `tools/gen_env_switch_table.py --check` with the venv python on
  this tree: rc 0, the six new names exactly the literals the sources read (three off-switches by their
  literal-getenv shape per the branch's rationale, the other three by the scan).
- **Tests that really exercise the change**: the plan's three ctest targets, re-run one at a time on this tree
  (the build dir scratch/build-int-ds4-1310 is current with HEAD - `ninja -n`: no work to do):
  ds4_arch_defaults_test 1/1 Passed, ds4_sfx_skip_test 1/1 Passed, ds4_store_test 1/1 Passed (main calls both
  new cases, tests/ds4_store_test.cpp:1376-1377). The suites pin what is host-testable: the gate's arithmetic
  (incl. QFN's named cases and a real SuffixDrafter round sequence), the ring's bookkeeping and the store's
  queue over recents-fed guesses note by note, the tables' per-arch dispatch / off-switches / user-wins. The
  engine-side wiring (round()'s skip, the two recent passes, the combine path) is CUDA code no CPU test can
  reach - it is covered by the build (below) and the manager's card A/Bs, as the plan splits it.
- **Build check**: verified from the record - scratch/build.log ends [113/113] rc 0, zero error lines in the
  configure or build log; the 13 maya-ds4 objects exist (incl. the new ds4_arch_defaults.cpp.o, and the changed
  ds4_main.cpp.o / ds4_model.cu.o) and saguaro-ds4 (58 MB) is linked; the log's 41 warning lines are exactly
  the report's per-file breakdown (exl3.cu 14,
  weights.cpp 9, glm_fast.cu 8, ds4_kernels.cu 7, shared_expert/s2_gemv_quads/glm_ffn 1 each - all in files no
  branch touches) and zero warnings in ds4_main.cpp / ds4_model.cu / ds4_arch_defaults.cpp or any new header.
  No GPU was touched by the review either: compile-only evidence, CPU tests only.
- **Paths / secrets**: no absolute path and no secret-like string in the code diff (grep over the src/include/
  tests/docs/serve/CHANGELOG/NOTICE hunks: zero matches; the /usr/local/cuda-13.1 reference is the build
  command in the report, not code). `git diff --check`: clean. No paths outside the repo anywhere in the diff.

## Findings

### NITs (cosmetic / observability-only; none blocks)

1. **`pf_recent_hit` is only ever counted where the gate's lookahead is active** - the hit sits under
   `if (fl != nullptr)` (src/ds4/ds4_model.cu:19077), and `fl` is null unless DS4_AHEAD's lookahead is on for
   the layer; ring-only configurations (DS4_PREFETCH on, DS4_AHEAD off) count the recent guesses into
   `st.pf_recent` (ds4_model.cu:15562) but nothing can ever count their recall, so the end-of-run line
   (src/ds4/ds4_main.cpp:6023) reads "0 of the picks at the layers they led were theirs" however well the
   signal performs. Even with AHEAD on, only ahead_ask's recents carry bit 32 - the ring's recent guesses are
   counted as handed but never as hit. Metric-only (no decode effect), but §7's arm 3 tells the manager to read
   that line: in a ring-only or mixed config read the CPU-lane-miss share instead, and treat the line's M as
   lookahead-recall-only.
2. **`sfx_skip` is read at static-init time** (src/ds4/ds4_main.cpp:511), i.e. before main applies the arch
   tables (:5569+). Harmless today - the tables are empty and SAGUARO_DS4_SFX_SKIP is not a row candidate -
   but a future sm_75-table member of that name would never reach the gate (the static has already read the
   unset variable). Worth a line of comment where the first member joins a table: switches read into
   statics/early members are not table-fillable.
3. **Missing trailing newlines** in four new/changed files (their last lines): src/ds4/ds4_arch_defaults.hpp:52,
   src/ds4/ds4_prefetch_recent.hpp:98, tests/ds4_arch_defaults_test.cpp:94, tests/ds4_sfx_skip_test.cpp:137
   (plus the already-disclosed src/ds4/ds4_sfx_skip.hpp:55 and the report itself). The arch-tables branch fixed
   its .cpp's but not its .hpp's; purely cosmetic.

### INFOs

- **The report's "six CUDA ones" lists seven files** (REPORT-int-ds4-1310.md §5) - and seven .cu objects are
  in the build dir (ds4_model, ds4_kernels, ds4_vision, ds4_gguf, ds4_iq, ds4_lt, ds4_peer_calibrate). A
  wording slip; the substance (all compiled under nvcc 13.1 sm_75, rc 0) is verified.
- **The branch-disclosed nits ride along accurately** (REPORT §9.8): the unguarded-reading `t_mtp` store
  (ds4_main.cpp:591 - the store is guarded by `lk != nullptr`; the branch's nit is that the store is unobserved
  while the switch is off), the skipped round's DC cost without this round's `set_context`
  (the skip's observe_cost at ds4_main.cpp:561 vs the normal path's set_context at :575 and observe_cost at
  :615; both-switches-on, speed-only), `d.cpu_part` still allocated
  under `zc_combine` (ds4_model.cu:5349 - VRAM waste only when the switch is on), t_mtp persisting across
  requests. None changes a token; the card A/Bs judge them.
- **The zero-copy combine's ordering argument** (ds4_model.cu:28483-28489's comment) holds the same invariant
  the copy it replaces relied on (h_part rewritten only after the stream consumed it, via the next layer's
  route sync); the added seq_cst fence makes the host-side publish explicit. The branch's open items
  (whether DS4_SYNC is worth measuring at all, the d.cpu_part allocation) are already listed for the manager
  in REPORT §8/§9 - agreed, no engine-side blocker.
- **The arch-tables' empty-rows test pins the mechanism, not a value** (tests/ds4_arch_defaults_test.cpp) -
  the test says so itself and grows a value check when a member joins; the member A/B that fills the rows is
  the manager's card task (REPORT §8). Agreed with the plan's byte-identity-forcing deviation.
- The skip path's bookkeeping mirrors the existing from_lk / lookup-alone paths term for term (verify ->
  `counter += acc + 1` -> out -> rl.note -> policy.observe -> lk->windows/offered/accepted -> dc->alone.
   observe_cost; ds4_main.cpp:549-562 vs :604-626), `drafts_sampled_at` is draft()'s own predicate verbatim
  (ds4_model.cu:29570 vs :20636), and `sk.drafts >= 1` always (the gate requires pick.t > 1 and proposals > 0),
  so the skip never verifies an empty window. The gate itself is pure and its test covers the wiring's inputs
  (the branch review's split, accepted).

## GPU tests owed to the manager (none run here - no card was touched)

The report's §7 (the ONE combined 4x T4 EP card plan: baseline + the SM75_DEFAULTS=0 smoke + each of
ZERO_COPY_COMBINE / SFX_SKIP / PREFETCH_RECENT=8 on + all on, --suffix-draft on every arm, 1/2/4 chats decode +
32K read, greedy byte-compare vs baseline) plus §8's per-branch loads are all owed and correctly listed: the
per-arch regression loads and the member A/B that fills the arch tables; the zero-copy hmap smoke and the
DS4_SYNC/no-EP A/B (`--tp 1`, no `--threads`); the lookup-skip four-arm A/B (skip off/on x DS4_DRAFT_COST
off/on) and the sampled-drafts witness; the prefetch-recent gate-shape cross, EP on/off and the
multi-conversation question; the HIP compile if a ROCm box is in the batch. The report's §7 arm expectations
(the empty table byte-identical, B a no-op under EP, C's 1-chat-only + trust warm-up caveats, D's
placement-class judge) match what the code does; the §9 open questions are the right ones. This review adds one
reading note: NIT-1 above - in a ring-only config the end-of-run recall line reads 0 by construction.

## Verdict

**MERGE-WITH-NITS** - no correctness bug; feature-OFF paths unchanged in every observable respect (the arch
mechanism's read-only start-up queries excepted, disclosed); locks/threads/stdout clean; the generated files
current (qfn_engine.py untouched, env_switches.py the generator's output, --check rc 0 re-run); the plan's three
CPU test targets re-run one at a time on this tree, all passed; no paths outside the repo, no secrets. The three
NITs are for the next touch of these files, not a blocker for the card batch.

Review-run housekeeping: REVIEW-RESULT.md the only file written (force-added past the shared info/exclude that
names it, the house way) and committed; no code edited; no GPU, no engine, no nvidia-smi; no sub-agents; no
questions asked; relative paths only, no cd, no git stash, no git add -A; the diff dump and this run's notes
under scratch/ (untracked).