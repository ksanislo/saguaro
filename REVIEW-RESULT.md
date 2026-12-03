# REVIEW-RESULT - X14 `SAGUARO_DS4_READ_GROUP` (diff c13dfb56..eb9ea672 vs PLAN/REPORT-x14-chunk-activations-ram)

**Verdict: MERGE-WITH-NITS**

Reviewed: `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` (4 commits: seam+test 61b8faa2d, engine
7656bd7a3, changelog c6b081a0e, report eb9ea672b). Plan, report, the design doc (`ref/`, uncommitted - see N2),
the seam header, every engine hunk with its surrounding protocol (`flow_push`/`flow_next`/`run_dev_layers`/
`lm_begin`/`lm_end`), and the design maths. CPU modules the report names were run, one at a time:
`g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror tests/ds4_read_group_test.cpp` + ran - **PASS**;
`python tools/test_settings_doc.py` - **5/5 OK**. A scratch probe (`scratch/probe_callsites.cpp`) compiled the
exact `.cu` call-site expressions/types under `-Wall -Wextra -Werror` - clean. No GPU was used; nothing outside
this worktree was read or written beyond the brief's allowance; the working tree is otherwise untouched.

## What was verified clean (no findings)

- **Correctness (ON).** `read_group_next` (src/ds4/ds4_read_group.hpp:85) is a single finite chain visiting every
  (chunk, layer) unit exactly once for every g - verified by the test for all g incl. g>=nk and fl_n==1
  (tests/ds4_read_group_test.cpp:83-122). The engine's two orderings agree: the compute loop (ds4_model.cu:21061
  gb -> :21067 li -> :21071 k) and the flow successor `flow_next1` -> `read_group_next` (ds4_model.cu:7308) are
  both group-outer/layer/chunk, so streamed experts stay in step; the yoco filter in `flow_next` (:7293) and
  `Run::runs` (:20846) are unit-local predicates, so both sides visit the same filtered sequence in the same
  order in every schedule. `lm_state` slot `k % gsz` (:21045) is unique within a group and reused across groups
  only on one stream in enqueue order - no race with the D2H/H2D hand copies (:21097, :21117); the li==0 embed
  path re-enters chunks ascending (k, `emb_ev` at `k%2`, `k>=2` guard :21089) in every schedule. The layer cache
  protocol is untouched: slot reset keys on the layer changing (:7180), keep entries wait on item `lc_first-1`
  and hits on their writer's item index - index-based, order-agnostic; with fl_n==1 (no reset between groups) a
  cross-group hit re-reads identical expert bytes - correct, and slots only grow to `lc_n` (:7191 cap). The Engram
  prepass order (:21049-21052) matches the compute unit sequence, keeping the u-2 event pairing (:21056) sound.
  The gate `(nk - passes) * file_b > moved` (:21898) matches the design rule (ref/DESIGN-ds4-read-group-20261203.md
  §2; worked example's arithmetic checks: M=2*65536*32KB*61=262 GB, savings 357/306/255/204).
- **Feature OFF is byte-identical.** `read_group_parse` maps unset/""/0/1/garbage/negative/`>=nk` to OFF
  (ds4_read_group.hpp:35, tested :41-57). OFF at every decision point: `flow_next1` OFF branch reproduces the old
  walk exactly (old text vs :7308-7314, and the test spells the old order out, tests/ds4_read_group_test.cpp:102-109);
  keep predicate becomes `read_group_keep(k, 0, nk)` == `k + 1 < nk`, the old test (:7191 + ds4_read_group.hpp:64-68);
  the gate with `passes = 1` is the old `(nk-1) * file_b` test (:21898); `state_b = nk * hb` and the `lc_bytes`
  derivation are unchanged; `run_dev_layers` takes one group with `gsz = nk`, `state_at` = the old `k * hb`, the
  Engram list is built in the old `layer, chunk` order, and `gb == last_gb` (0) keeps the per-layer `lm_layers`
  store (:21042-21045, :21154); the stats line's else branch is byte-for-byte the old format (:23353-23355); the
  new INFO/verbose outputs fire only when grouping is active (:21929-21931).
- **Locks, threads, stdout.** No new mutexes, no nested acquisitions, no new threads (the seam is pure functions;
  the two new `fprintf(stderr, ...)` - :21930 and the enlarged :23346-23356 stats line - are single call
  newline-terminated lines, the house pattern; no interleaving risk beyond existing behavior). No getenv data
  races beyond the existing static-init pattern; the new static (:21866) matches its neighbours.
- **Generated file.** `serve/qfn_engine.py` and its source `serve/server.py` are not in the diff - no extraction
  owed. `extract_qfn_engine.py` correctly not run.
- **Tests exercise the change.** The CPU test checks the seam itself (parse, count/range, keep, permutation +
  ON/OFF orders, unit invariance, passes/bytes/traffic invariance, `worth == saving > moved`), i.e. exactly the
  functions the engine now calls; both build systems register it (CMakeLists.txt:371-374,
  .github/workflows/tests.yml:64-67, next to the DS4 CPU row).
- **Paths/secrets.** No out-of-repo paths in code or docs; no secrets; no stray files committed (scratch probe
  stayed in ./scratch/).

## Nits (none blocking; manager's call)

- **N1 - unrelated whitespace edit rides in the changelog commit.** `CHANGELOG.md:39-40`: the pre-existing
  bullet's continuation line "recorded console and network logs..." changed from 2- to 3-space indent in
  c6b081a0e. Harmless in Markdown, unrelated to X14 - revert or note it.
- **N2 - the plan's design deliverable is not in the commits, and the committed changelog points at it.**
  `CHANGELOG.md:50` cites `ref/DESIGN-ds4-read-group-20261203.md`, which lives only in this worktree: `ref/` is
  `.git/info/exclude`-excluded, and no DESIGN-* note has ever been committed (`git log --all -- 'ref/DESIGN*'`
  empty; the tracked `ref/` files are upstream seeds the manager added with `-f` per commit 2d4465d7d - "the
  house way"). The report discloses this (REPORT:41-46, open question 5), but the plan says "Deliver: the
  design" and the changelog ships a dangling reference. Fix by the manager: `git add -f ref/DESIGN-ds4-read-group-20261203.md`
  (+ the PERF-LEDGER row) or repoint the changelog at `docs/`.
- **N3 - stale layout comment.** `src/ds4/ds4_model.cu:910` still says the layer-major chunk state is laid
  "chunk k at k chunk_hand_bytes()"; with grouping on it sits at `(k % read_group) * hb` (:21045).
- **N4 - wrong function name in the docs.** REPORT:36 and DESIGN §1 call the keep block `flow_claim`; it is
  `flow_push` (ds4_model.cu:7143, keep at :7191).
- **N5 - gate maths duplicated instead of calling the seam.** `ds4_model.cu:21892-21899` inlines
  `moved`/`saved` where `read_group_state_traffic`/`read_group_worth_it` (ds4_read_group.hpp:106-131) are the
  CPU-tested source of truth. They agree today; the header's "this header is the whole policy" claim is slightly
  overstated and the duplication can drift.
- **N6 - `SAGUARO_DS4_READ_GROUP` is not in `docs/SETTINGS.md`** and not added to `ENGINE_CHECKED`
  (tools/test_settings_doc.py:46; the list checks documented-then-real, so the suite stays green - 5/5). Most
  shipped `SAGUARO_DS4_*` names (e.g. `SAGUARO_DS4_CPU_PREPARE_ROWS`, docs/SETTINGS.md:167) do carry a row;
  the report defends the dev-switch exemption (REPORT:52-54). A row would help the manager's card trials;
  manager's call.
- **N7 - known ON-path behaviors, accepted by design** (documented, listed for visibility): read progress
  coarseness - `lm_layers` stores only from the last group (:21154); its only consumer is the advisory progress
  callback (:23204-23207), no watchdog (verified: the sole load site). A group size that does not pass the gate
  falls back to chunk-major rather than to the all-chunks pass (:21898, design §4). At a group's last chunk the
  bounded keep also forgoes same-chunk reuse of a repeated expert (:7191) - the same conservatism OFF already had
  at the run's last chunk; bytes stay correct.

## GPU / build items left to the manager (never run here - no CUDA/HIP toolchain, per the brief)

1. Build `saguaro-ds4` for sm_75, sm_61 and AMD (gfx1201 / RX 9070 XT) - the edited `ds4_model.cu` was never
   compiled here (host-side control flow + RAM sizing only, nothing under `__CUDA_ARCH__`; call-site types
   probe-compiled clean, above).
2. DS4 single-GPU long read (>= 8 chunks, host RAM held back so the all-chunks pass would fail) with
   `SAGUARO_DS4_READ_GROUP=2/4`, `DS4_FLOW_STATS=1`, `--dump-logits`: grouped logits **bit-identical** to the OFF
   layer-major run (same prompt/weights/frozen profile); the verbose INFO line names the groups (:21930); stats
   show `it_file` down and `it_lc` up vs chunk-major (:23346-23356).
3. KL / quality vs the all-FP16 reference (qkl.py-style): expect exactly zero drift (identical logits).
4. Host RAM held during the read (`lm_state` + `lc`) at `g` vs the all-chunks pass: expect ~`g / nk` (:21891).
