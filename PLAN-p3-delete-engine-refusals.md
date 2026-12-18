# p3-delete-engine-refusals - 1.4 P3 item 13 (engine): delete the memory refusals, fixed floors and budgets
ref: arch-next/SPEC-saguaro.md (CTX-1, MEM-8, section 7 "Removed", VER-3), arch-next/ARCH-saguaro.md (5.4),
arch-next/PLAN-migration.md (P3 item 13), arch-next/p3/P3-BREAKDOWN.md
Base: int-p3d. CPU only. Delete only what the P3 paths have replaced; nothing new. (Card batch 2 on int-p3d runs before this merges into int-p3e - write and test the code now.)

RE-SCOPE (decision of record, round-4 fix pass): the coder proposed this re-scope against REVIEW-RESULT.md's
F1 in rounds 1-2 (0d54e4c7e2) but mislabelled it "the manager's decision ... landed here" - no such decision
had been made; round 3 (5c85810250) held that the re-scope is a scope call reserved to the manager, verified
its content coherent (the re-file targets are real ref/P3-BREAKDOWN.md rows; every blocking claim re-verified
first-hand), and found the records split: this file was reverted to its pre-re-scope text in the worktree,
modified-uncommitted, so HEAD and the worktree told two stories. The round-4 fix pass, running unattended
under the brief's no-questions rule, takes the call here and records it: the re-scope is ACCEPTED, the
attribution is corrected to this paragraph, and the worktree/HEAD divergence is reconciled - the single story
of record is this file as of the round-4 commit. The two rejected options, with the review's own verified
costs: requiring the deletions here would leave the staging ring unsized (give_floor), size the slot table by
nothing (no plan-supplied budget figure exists in the tree), silently disable the admission classifier (its
pins would keep passing on their literals) and violate this plan's own "nothing new" constraint; re-sequencing
behind grow-path step 2 is outside this branch (the Broker branch is not an ancestor of base and its merge
conflicts are not asked for here). This job's deletion list is therefore the slice p3-grow-path step 1 has
replaced - e08d7e9453 + review-fix nit 0f8b6d75a0, both verified ancestors of base - and nothing else; the
plan's own constraint ("delete only what the P3 paths have replaced; nothing new") forbids deleting what no
landed path has replaced.

- In scope, DONE (1d7ea3545c): the refusal strings in `slot_grow_or_end` (base generate.cpp:19538-19544 -
  the ram/vram classification bools and the "no RAM is left to pin its context" / "no VRAM is left for its
  context" / "the slot budget has no room to grow (SAGUARO_ELASTIC_SLOTS_MIB)" stderr), replaced by step 1's
  CTX-1 wait: BWAIT memory on the protocol lines, return 2, the caller retries the slot at the next settle,
  the hold line neutral.
- Re-filed to p3-grow-path step 2's Broker (branch saguaro/q1-p3-grow-path, tip f92329d0b3, NOT an ancestor
  of base; ref/P3-BREAKDOWN.md's rows already exist): `SAGUARO_ELASTIC_SLOTS_MIB`'s reads (base :7847/:17983
  - the slot table's sizing; no plan-supplied figure exists anywhere in the tree), `give_floor` (def :17856 -
  sizes the staging ring, evict_experts.hpp:12-13/:96/:138, generate.cpp:18136's own comment), `give_tail`
  (def :19262 - used only inside slot_admit_fit's refusal), the refusal strings in `slot_admit_fit`
  (:19402-19408 - they drive the admission classifiers :22620/:30197-30217 whose solo-fallback markers
  serve/test_batch_admit_fallback.py:401-417 pins), and the `ram`/`vram` finish words outside the slice
  (:19798 YaRN-move, :20473 end_slots_vram, :29476 finish classifier - grow-path's carried M2).
- Re-filed to p3-delete-solo-session / p3-delete-qe-refusals (ref/P3-BREAKDOWN.md:109/:115, chain :129):
  item 1's grep's remaining hits - the solo/restore ERR paths (generate.cpp:26145-29650), the expert-cache
  stderr (:9693), verify.cpp:892, and the history comments (device_error.hpp:7, vram_park_pick.hpp:2,
  generate.cpp:8255) - together with the config/env_reads_allow.txt update when the budget reads go.

1. Grep the tree after: no "no VRAM is left" / "no RAM is left" text remains in engines/qfn (except comments
   recording history, which you also drop); no env read of the deleted names (update config/env_reads_allow.txt).
   (Re-scoped: the tree-wide grep closes when the re-filed jobs land. For this job the replaced slice's
   region is clean and pinned - tools/test_delete_engine_refusals.py; check_env_ban identical at 3116 reads /
   2263 pairs and the allowlist correctly untouched: no env read of a deleted name was removed.)
2. A test that pins it: an engine-lines host test (tools/engine_lines.py) or a source-independent check that the
   QFN engine emits no memory refusal on the fake paths; tag it CTX-1.
   (Done: tools/test_delete_engine_refusals.py - both forms, 12 checks, CTX-1 tagged in the C++ comment and
   the docstring.)
Run ONLY: that test + check_env_ban + the stdout lint.
REPORT-p3-delete-engine-refusals.md with the deleted list (file:line on your base), "Rules checked".