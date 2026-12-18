# REPORT-p3-delete-engine-refusals - 1.4 P3 item 13 (engine): delete the memory refusals, fixed floors and budgets

## Summary

- **Base:** `saguaro/q1-int-p3d` at `16db01c3af`. **Branch:** `saguaro/q1-p3-delete-engine-refusals`. CPU only,
  no card, no engine build (the engine cannot link on CPU - no ggml/llama.cpp; verification is
  `-fsyntax-only` + source pins, the house CPU checks).
- **The plan's governing constraint drove the scope:** "Delete only what the P3 paths have replaced; nothing
  new." Of the plan's deletion list, exactly one slice has its replacement in base - `slot_grow_or_end`'s
  shortfall tail, replaced by p3-grow-path **step 1** (`e08d7e9453` "a decoding slot never ends ram/vram/length
  for memory - it WAITS" + review-fix nit `0f8b6d75a0`, both verified ancestors of `16db01c3af` via
  `git merge-base --is-ancestor`). That slice is deleted here and pinned. Every other named symbol waits on a
  replacement that is NOT in base (p3-grow-path step 2's Broker, unmerged) or on a sibling deletion job
  (p3-delete-solo-session, p3-delete-qe-refusals); each is disclosed below with its replacement, not deleted -
  deleting it now would be deleting what no P3 path has replaced yet.
- **p3-grow-path was NOT merged into this branch.** Its step 2-4 work (`4b736da5f0` + the round-3/4 fix
  commits, tip `f92329d0b3`, review MERGE-WITH-NITS with M2 carried) lives on `saguaro/q1-p3-grow-path`; a
  `git merge-tree --write-tree` dry run against this base conflicts in `generate.cpp`, both
  `engines/qfn/CMakeLists.txt` files and `REVIEW-RESULT.md`, plus modify/delete on `FIX-REPORT.md` and
  `REPORT-p3-grow-path.md` (both on the shared exclude). This plan does not ask for that merge, and merging
  it would conflate two jobs' records; the manager lands grow-path on its own schedule.
- **Deleted (base line numbers):** `engines/qfn/src/program/generate.cpp:19538-19544` - `slot_grow_or_end`'s
  ram/vram classification and its refusal stderr (detail below). **Added:** `tools/test_delete_engine_refusals.py`
  (the plan's item 2 pin, CTX-1 tagged), 10 checks, green.
- **Verification (the plan's run list, exactly - "Run ONLY: that test + check_env_ban + the stdout lint"):**
  the pin test 10/10 OK (both run forms, rc 0); `tools/check_env_ban.py` rc 0 (3116 reads / 2263 pairs, all in
  the allowlist - identical to int-p3d's figures; no allowlist update owed, see below); `tools/lint/stdout_lint.py`
  rc 1 with 9 failures, **all pre-existing on base `16db01c3af`**, none from this job (detail below). Plus the
  house CPU check: `generate.cpp -fsyntax-only` byte-identical to the base baseline under the baseline's flags,
  zero diagnostics with the version macro quoted.
- **GPU work owed** listed for the manager (CB2 per the plan's line 4: card batch 2 on int-p3d runs before this
  merges into int-p3e).

## Deleted (file:line on base `16db01c3af`)

`engines/qfn/src/program/generate.cpp`, `slot_grow_or_end`'s table-exhausted tail - 7 lines (base 19538-19544),
replaced by 5 (a CTX-1 comment + the neutral hold line):

- `19538` `const bool ram = strata::core::qsa_host_pin_failed();` - the RAM classification, kept only to feed
  the refusal line below it.
- `19539` the P124e comment ("which memory ran out - kept for the line below, never an end word now").
- `19540` `const bool vram = !ram && strata::core::qsa_dev_pin_failed();` - the VRAM classification, same.
- `19541-19544` the refusal stderr, the plan's three named strings in one line:
  `"no RAM is left to pin its context, and no idle conversation is left to give it (SAGUARO_KV_HOST_ELASTIC)"`,
  `"no VRAM is left for its context, and the card's expert cache has given all it can (SAGUARO_KV_VRAM_ELASTIC)"`,
  `"the slot budget has no room to grow (SAGUARO_ELASTIC_SLOTS_MIB)"`.

The replacement (current tree 19538-19543): the CTX-1 comment +
`std::fprintf(stderr, "saguaro batch: elastic slot %d waits at %lld tokens\n", b, (long long) sl.p);`, keeping
step 1's wait untouched - the `BWAIT %d memory` protocol line (19534-19537), the `return 2` hold (19543), and
the caller's retry at the next settle. The slot's memory shortfall is now a wait with no classification and no
refusal vocabulary; `length` stays for max_context alone (CTX-2). The two `qsa_*_pin_failed()` calls were pure
atomic loads (`src/core/layer.cpp:2501`, `:3031` - `include/strata/core/layer.hpp:454`, `:507`), so dropping
them has no other effect; the function's other `qsa_host_pin_failed()` use (the ram_reclaim loop's condition,
19492) is untouched.

No other code was deleted. Nothing new was added except the comment, the neutral hold line and the pin test.

## Why this slice: the replacement already in base

`e08d7e9453` (p3-grow-path step 1, Q13/the live CTX-1 bug) and `0f8b6d75a0` (its review-fix nit N1: the
`q == 2` early return says BWAIT too) are in base - verified ancestors of `16db01c3af`. Step 1 turned the
grow path's shortfall into a wait (BWAIT + return 2); what remained of the refusal was the classification and
the stderr line this job deletes. The grow-path branch's own round-4 review (`f92329d0b3`) records step 1 as
intact and its M2 as carried: the `ram`/`vram` finish words OUTSIDE `slot_grow_or_end` (the YaRN move,
`end_slots_vram`) "still end an active slot vram for memory ... the plan title not yet true engine-wide" -
exactly the remainder this report blocks on (below). The same review notes "no engine_lines host test covers
the changed region" (item 5's run clause, kept); the new pin fills that gap for the step-1 region on base.

## The plan's remaining symbols: blocked, each on its replacement

All line numbers on base `16db01c3af` (= current tree for everything before 19538; +2 after the deletion).

- **`give_floor`** (def 17856; uses 18015, 18081-18082, 18170, 18300, 18309, 18583; the engine's own comment
  18136: "until p3-grow-path's Broker lands it is the routine floor"). The plan: "the floor is the staging
  ring" - but the staging ring's size COMES FROM give_floor (`evict_experts.hpp`: "slots [0, staging) are the
  staging ring (never given)"); no other source sizes it in base. Deleting it now leaves the ring unsized -
  that is deleting what no P3 path has replaced. Waits on grow-path step 2's Broker (its F3 thins `slot_fit`
  and rides the working-minimum give at rank 7).
- **`SAGUARO_ELASTIC_SLOTS_MIB`** (reads 7847, 17983 - both `min(env << 20, reserved)`, the slot table's
  sizing; the plan: "budgets come from the plan, MEM-8"). No plan-supplied figure for the slot budget exists
  anywhere in the tree (no planner/plan source has landed). Deleting the reads now sizes the slots by nothing.
  Waits on the same plan/Broker path.
- **`give_tail`** (def 19262) and **`slot_admit_fit`'s refusal strings** (19403-19407: "no RAM is left to pin
  ... cells of context in slot ...", "no VRAM is left for ...", "the slot budget (SAGUARO_ELASTIC_SLOTS_MIB)
  has no room for ..."). `give_tail` is used only at 19408, inside that refusal. The admission path's
  replacement is grow-path step 2's Broker admission wait (branch commit `4b736da5f0` + fixes F1/F2/F3,
  unmerged); the refusal's strings also feed the admission classifiers (22620's BRA `ram`/`solo` rule,
  30197-30217's `adm_ram`/`adm_solo`) that `serve/test_batch_admit_fallback.py` pins - deleting the strings
  without the wait would break those pins and leave admission refusing. Blocked together.
- **The `ram`/`vram` finish words of a slot outside the deleted slice** (19798 `slot_end(b, "vram", true)` in
  the YaRN move; 20473 `slot_end(b, "vram", false)` in `end_slots_vram`; 29476 `finish = vram ? "vram" :
  "ram"`): grow-path's carried M2 - "outside step-1's slot_grow_or_end scope ... the plan title not yet true
  engine-wide". These are step 2 / the engine-wide follow-on's; the plan's constraint forbids deleting them
  here. Inside the deleted slice there were no finish words at all (step 1 removed them; the pin checks their
  absence).

## Plan item 1's post-condition: the remainder and its owners

The plan asks: after, no "no VRAM is left" / "no RAM is left" text remains in engines/qfn (history comments
included). After this job, engines/qfn still carries 24 hits in 4 files - every one on a path whose
replacement is NOT in base:

- `generate.cpp` solo/restore/parked ERR paths - 26145, 26498, 26500, 26504, 26524, 26592, 27149,
  28013-28020, 29650, plus the history comment 8255: **p3-delete-solo-session** (P3-BREAKDOWN lists it on
  the same item with `solo_vram_fit` and the solo request path's ERRs; deps p3-grow-path, p3-pause-engine).
- `generate.cpp:9693` (expert-cache stderr "no VRAM is left for the expert cache") and `verify.cpp:892`:
  **p3-delete-qe-refusals** (this job's successor in the breakdown chain
  `p3-grow-path --> p3-pause-engine --> p3-delete-engine-refusals --> p3-delete-qe-refusals`).
- `generate.cpp:19403/19405` (slot_admit_fit's refusal) and the classifiers 22620, 30197-30217: blocked on
  grow-path step 2 (above).
- `device_error.hpp:7` and `vram_park_pick.hpp:2` (history comments naming the solo-path refusal): the
  solo/QE jobs' territory - the comments record refusals those jobs delete.

Deleting any of these now would violate "delete only what the P3 paths have replaced; nothing new": their
wait/pause replacements have not landed here. The post-condition closes when the chain above lands; this job
closes the replaced slice and pins it.

## Env reads and config/env_reads_allow.txt

No env read of a deleted name was removed: the deleted stderr only NAMES `SAGUARO_ELASTIC_SLOTS_MIB` /
`SAGUARO_KV_HOST_ELASTIC` / `SAGUARO_KV_VRAM_ELASTIC` inside message text; the reads remain where the budget
is sized (7847, 17983) and where the reclaim modes are configured. `tools/check_env_ban.py` rc 0: "3116
reads, all in the allowlist (2263 pairs)" - identical to int-p3d's figures. The plan's "update
config/env_reads_allow.txt" clause is conditioned on deleted names' reads, of which there are none; the
allowlist is unchanged. When step 2 lands and the budget reads go, the allowlist update comes with them.

## Plan item 2: the pin (CTX-1)

`tools/test_delete_engine_refusals.py` - 10 checks, CTX-1 tagged (the docstring carries the rule history;
the tree carries no @rule tags yet). The plan allows "a source-independent check"; the behaviour needs the
engine RUNNING (no CPU engine build exists), so the pin is the source check, extracted with
`tools/engine_lines.py`'s `between` over `slot_grow_or_end`'s two anchors:

- the anchors are unique (each occurs exactly once in generate.cpp - the extraction cannot drift);
- the wait is present: `protocol_printf("BWAIT %d memory\n", b)`, `return 2;`, the neutral hold line
  `"saguaro batch: elastic slot %d waits at %lld tokens`, the `p3-delete-engine-refusals (CTX-1)` tag;
- the refusals are gone from the region: "no RAM is left", "no VRAM is left", "the slot budget has no room
  to grow", `SAGUARO_ELASTIC_SLOTS_MIB` (the hold cites no env budget - MEM-8), and the `ram`/`vram` finish
  words (`slot_end(b, "ram"` / `slot_end(b, "vram"`).

Green in both run forms: `python3 tools/test_delete_engine_refusals.py` and
`python -m unittest tools.test_delete_engine_refusals -v` - 10/10 OK, rc 0, stdlib only. The admission
path's own pins (`serve/test_batch_admit_fallback.py`'s EngineSpeaksIt over 22620/30197-30217) are untouched
and remain the record of what admission still says until step 2 lands.

## Rules checked

- **CTX-1** (ref/SPEC-saguaro.md:35 - DECIDED, Ken 12-15 binding): a request whose prompt + answer fits
  `max_context` is answered; never refused or truncated for memory. The deleted tail was exactly a memory
  refusal attached to a running answer's slot grow; the replaced slice waits (BWAIT + return 2, the caller
  retries at the next settle) and never ends the answer. `length` stays for max_context alone (CTX-2).
- **MEM-8** (ref/SPEC-saguaro.md:56 - DECIDED, RCA B): no fixed floors against the guarantee; budgets come
  from the plan. The plan names `give_floor` and `SAGUARO_ELASTIC_SLOTS_MIB` as the targets; both wait on
  their replacements (disclosed above, not deleted). The deleted stderr's budget citation is gone from the
  replaced slice and the pin holds it gone.
- **VER-3** (ref/SPEC-saguaro.md:290 - DECIDED): spec lock on DECIDED rules only; weakening a pinned outcome
  fails the build. Nothing weakened: the admission classifiers' pins are untouched, and the new pin
  strengthens CTX-1 on the replaced slice (a re-added refusal fails the test).
- **The ERR set** (ref/SPEC-saguaro.md §7, :163-187): ERR-8 removed ("gpu_busy is gone: such a request waits
  - MEM-9, D-038") and the §7 Removed list (EngineOutOfVram/EngineOutOfRam/GpuBusy, "A test pins that no
  memory refusal exists"). The server-side vocabulary went in an earlier wave (qfn_engine.py); this job
  removes the engine-side grow-path refusal that complemented it, and the pin is the engine-side test.
- **ARCH 5.4** (ref/ARCH-saguaro.md:582 "Claims, pauses, displacement, the deadlock break"; the migration
  table's "admission wait / refusal ... wait or fail" row): the grow-or-wait shape - a shortfall waits and is
  granted through the claims/Broker path, never refused. The replaced slice now matches it; the admission
  side matches it when step 2 lands.
- **The plan's own constraint**: "Delete only what the P3 paths have replaced; nothing new." The only
  deletion is the one slice whose replacement (step 1) is in base; everything else is disclosed as blocked.

## Verification (the plan's run list, exactly)

- **`tools/test_delete_engine_refusals.py`:** 10/10 OK, rc 0, both run forms (standalone and as a module).
- **`tools/check_env_ban.py`:** rc 0 - "env ban: 3116 reads, all in the allowlist (2263 pairs)", identical to
  int-p3d's recorded figures. No allowlist change (above).
- **`tools/lint/stdout_lint.py`:** rc 1, 9 failures - ALL pre-existing on base `16db01c3af`, none from this
  job. Eight are sibling P3 jobs' test files, untouched here (`load_plan_test.cpp:155`,
  `memory_modes_test.cpp:246`, `conv_chunks_test.cpp:359`, `evict_conversations_test.cpp:23/219`,
  `evict_ple_cache_test.cpp:251`, `overrides_test.cpp:134`, `slot_binding_test.cpp:162`,
  `vlen_loan_test.cpp:32/214` - direct `printf`s to stdout, none on the allowlist). The ninth is
  `generate.cpp:4337/4339` - the base's own `--plan-json` dump (`std::fputs(..., stdout)`), verified present
  in base via `git show 16db01c3af:`; this job's diff is 19535-19545 only. The working tree differs from
  base in `generate.cpp` alone (`git diff --stat`: 1 file, +5/-7), so the base fails the lint identically.
  No allowlist entry was added here: that would be "new", and the failures belong to their owners' jobs.
- **`generate.cpp -fsyntax-only`** (the house CPU check): with the baseline's flags
  (`-DSTRATA_VERSION=0.0.0`) rc 1, output byte-identical to the pre-edit baseline (the 7 pre-existing
  STRATA_VERSION macro errors at 2263/3578/4352/10714/13927/16780, none in the diff); with the macro quoted
  (`-DSTRATA_VERSION='"0.0.0"'`) rc 0, zero diagnostics - the edit adds no diagnostic of any kind.
- **Not run** (not plan-named): the engine build (cannot link on CPU - no ggml/llama.cpp), ctest, the serve
  suite, the tools suite. The plan's run list is the three checks above; they were run one at a time.

## GPU work owed (the manager's)

- **CB2** (the plan's line 4: card batch 2 on int-p3d runs before this merges into int-p3e): the replaced
  slice's runtime behaviour on a real card - a table-exhausted slot holding with `BWAIT <slot> memory` and
  retrying at the next settle, never ending `ram`/`vram`, and the hold line's new shape on stderr.
- **The blocked remainder, when grow-path step 2 lands** (the Broker; branch `saguaro/q1-p3-grow-path`, tip
  `f92329d0b3`): `give_floor` (with the staging ring's sizing), the `SAGUARO_ELASTIC_SLOTS_MIB` reads
  (against the plan's figure - none exists in the tree yet), `give_tail`, `slot_admit_fit`'s refusal and its
  classifiers (22620, 30197-30217, with `serve/test_batch_admit_fallback.py`'s pins), and the engine-wide
  `ram`/`vram` finish words (grow-path's carried M2: the YaRN move 19798, `end_slots_vram` 20473, the finish
  classifier 29476). Then plan item 1's grep post-condition closes together with p3-delete-solo-session
  (the solo ERR paths) and p3-delete-qe-refusals (the expert-cache stderr, verify.cpp:892, the two history
  comments), with the `config/env_reads_allow.txt` update when the budget reads go.
- grow-path's own owed list (from its round-4 review) stands independent of this job: the CUDA/HIP/Metal
  builds, CB2's GM/G1/G3, the live Q13 proof, `pin_budget_test`.

## Process

No GPU, no engine build, no `nvidia-smi`; relative paths only; `scratch/` for the logs
(`scratch/p3er/syntax_base.txt`, `syntax_after2.txt`, `syntax_after3.txt`, `scratch/stdout_lint_after.txt`);
no `cd ..`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; no questions asked; no Co-Authored-By /
Claude-Session / Assisted-by lines. `PLAN-p3-delete-engine-refusals.md` left untracked (the shared exclude
1806, the house pattern for plan files); this report committed with `git add -f` (the shared exclude 1807,
the house way for branch reports). Commits: the deletion + pin test first, this report after.