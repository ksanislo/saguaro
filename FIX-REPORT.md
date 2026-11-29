# FIX-REPORT — REVIEW-RESULT.md findings -> what changed, or why not

Branch `saguaro/q1-ds4-elastic`, on top of the reviewed `5efd4f625`. Scope as asked: the
FIX-FIRST finding and the cheap nits. One commit per numbered item:

| finding | verdict | commit |
|---------|---------|--------|
| 1 High, stash pinned at load | fixed (per-granule pages) | `6191dfe67` |
| 2 Medium, gate misses DS4_RECENT/DS4_COPY_SWAP | not changed (out of scope) | - |
| 3 Medium, tail_alloc failure after decision | not changed (out of scope) | - |
| 4 Medium, --parallel fallback order | not changed (out of scope) | - |
| 5 nit, vacuous `maddr` clause | fixed | `cdc51c6d7` |
| 6 nit, wrong-cause / stale messages | fixed | `ca10512d0` |
| 7 nit, prompt ERR under a live reader | not changed (not cheap) | - |
| 8 nit, forced `=1` single conversation | fixed (REPORT) | `996f21a21` |
| 9 nit, `finish = "length"` at the pool edge | fixed (stderr note) | `992a71b22` |

## 1. The take stash was pinned at load, sized by --max-context - FIXED

Took the review's first option, not the deferred-whole-room minimum: deferring the whole
`top - floor` cudaHostAlloc to the first `el_take` would fix the card test but still commit the
1M-scaled room to pinned RAM the moment a card first lends, which is the same rule broken one turn
later. Now the stash is **a page per given granule** (`ElTake::spg`, `ds4_model.cu:10466`):

* `el_take` (`:10759-10772`) pins one granule page (`halloc` -> `cudaHostAlloc`, as before) just
  before it saves that granule - and only if the tail has no `DS4_LEND_SHADOW` shadow; the pin
  happens before the experts are moved, so a pin failure stops the take with nothing stranded.
  On the D2H-save or unmap failure the page is unpinned again (the bytes are still in the tail).
* `el_give_back` (`:10852-10870`) unpins each page as its granule comes back, bytes restored or
  lost (a lost granule's experts stay on the CPU lane and a re-take pins a fresh page).
* `el_report` (`:11078`) allocates nothing - the load pins no stash at all, so the RSS /
  `Unevictable` / `Mlocked` rows `tools/mem_vs_ctx.py` compares at 262144 vs 1048576 are
  ceiling-independent again, and pinned RAM is what a conversation took, returning with it.
* `el_stash_at` (`:10532`) now indexes the page table; new `hdrop` (`:3114`) unpins a buffer during
  the run and removes it from `host_allocs`, so the teardown loop (`:2794`) does not free it twice.

REPORT updated to say what the code now does: row 10 and §2 "10-11" (the old "allocated at the
first take, not at load" sentence replaced with what changed and why it was wrong), and open
question 2 narrowed to the still-open `DS4_LEND_SHADOW` shadows. The report's whole file:line map
was then re-anchored to the post-fix tree (`61bd2ff66`) - the review's "the §1 file:line map
matched the tree at HEAD" is true again at this HEAD.

## 2-4. The three Mediums (gate and ordering gaps) - NOT CHANGED, out of this pass's scope

The review itself files these as gate/ordering gaps, not fix-first; the brief here was the
FIX-FIRST finding plus the cheap nits, and each is a load-time decision change the manager should
take with the card test. Noted for that decision:

* **2** (`el_layers_ok` / the load `can_take` loop missing `recent_n > 0` and `copy_swap`): the
  review's gate-side fix is small, but the alternative it offers - routing the load decision
  through `el_take_refusal` - also settles finding 3's wording, so the two want one decision.
* **3** (`tail_alloc` fails after the pool-or-whole decision): the fallback-vs-error-exit choice
  moves when the load can still change its mind; left for the same pass.
* **4** (`--parallel` fallback frees the pool only after the whole-caches loop): not quite a
  one-line `el.reset()` move as sketched - the `d.caches` refund inside that loop reads
  `el->made`/`el` itself, so moving the reset needs the per-device numbers captured first.

## 5. `el_layers_ok`'s `!l.maddr.empty()` clause - FIXED (nit)

Dropped the clause (`ds4_model.cu:1744-1755`): at its only call site (`el_open`, before
`place_experts`) `maddr` is never filled, and mixed layers are already rejected by the `n_cls`
clause beside it, so the check could only ever pass - the comment now says why the gate is
`n_cls`-only here. `el_take_refusal` keeps its own `maddr` check (it runs after placement).
Behaviour byte-identical.

## 6. The two fallback texts - FIXED (nit)

* The whole-caches line (`:5138-5140`) now names the causes this default path can actually reach -
  "no prompt-path tail, or only a tensor-parallel or EXL3 one" - instead of blaming
  `DS4_ELASTIC_TAKE`, which the gate at `el_open` already rules out on the default route (EXL3,
  `--tp` and tail-less CUDA rigs printed the take complaint; HIP prints its own "no virtual
  memory" line as before).
* `el_fill`'s pool failure (`:11038`) reads "elastic KV: ..." like every other text.

## 7. Prompt ERR while a reader run is live - NOT CHANGED (not a cheap nit)

Making the one-conversation loop *defer* the request until `rd_live` drops means the loop (which
reads a line and runs it straight through, `ds4_main.cpp:1960-1993`) would have to hold an
admitted-but-unstarted request across a wait and retry - new loop state on the path that answers
every one-conversation request, for a refusal that is explicit (`ERR ...`, engine goes on) and
self-healing on the next line; `el_room` is shared with the decode site, where blocking would
stall generation instead. The `--parallel` loop's deferral is a different machine (requests are
already queued slots). Worth doing properly in a follow-up if the manager wants it, not as a nit.

## 8. Forced `DS4_ELASTIC_CONV=1` is not the old opt-in - FIXED (REPORT nit)

§2's opt-in sentence now states the difference (base needed `--parallel >= 2`; forced `=1` on one
conversation - and on a no-lend rig, where the base allocated whole - now keeps a bounded pool
silently and a longer prompt gets the elastic ERR), and open question 1 carries it as a question
for Ken (warn or refuse to start on forced `=1` without a lending tail?).

## 9. `finish = "length"` at the pool edge - FIXED the cheap way (stderr note)

The client-visible `finish` string stays `"length"` (the DONE protocol predates this branch and
the review called a new value something to weigh, not apply); the stop now also prints
"saguaro ds4 serve: the elastic pool can grow no further: the answer ends at N positions (its DONE
says length, but not for max_new_tokens)" to stderr (`ds4_main.cpp:2063-2069`), which is the
review's suggested distinguishable route.

## Verification

* `saguaro-ds4` rebuilt for sm_75 in `scratch/build-sm75-ds4` (target `maya-ds4`): clean, no new
  warnings from `ds4_model.cu`/`ds4_main.cpp`; `--version` runs.
* Plan-named modules re-run one at a time after the last commit, no GPU:
  `src/ds4` host unit tests `ds4_path_policy/draft_placement/prefill_stats/pcie/ram_slice/
  watchdog/marks/logprobs/ablate/engram_reader/multi_attn_plan/prompt_mem/cpu_prepare_rows/
  cpu_prepare_stub` - all exit 0; `serve.test_ds4_restore_points` (9, OK),
  `serve.test_ds41_conformance` (36, OK), `serve.test_ds4_vision` (5, OK, 2 skipped).
* Not run, not plan-named (same call as the report and the review): `tools/test_mem_vs_ctx.py`,
  `suffix_drafter_test`. Neither touches these fixes' code paths; the mem_vs_ctx-parsed lines
  ("a shared pool of Y MB", the budget marks) are unchanged by these commits.
* `tools/check_hip_compat.py`: PASS (no new unmapped CUDA name - `hdrop` wraps existing `hfree` /
  `cudaFreeHost`; `std::find` already used in this file). The ROCm-clang HIP syntax check still
  cannot run here (`/opt/rocm` absent), as the report states.
* `serve/qfn_engine.py` untouched (no change here needs the generator; it is not in this branch's
  diff, per the review).
