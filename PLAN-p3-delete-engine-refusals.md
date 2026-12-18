# p3-delete-engine-refusals - 1.4 P3 item 13 (engine): delete the memory refusals, fixed floors and budgets
ref: arch-next/SPEC-saguaro.md (CTX-1, MEM-8, section 7 "Removed", VER-3), arch-next/ARCH-saguaro.md (5.4),
arch-next/PLAN-migration.md (P3 item 13), arch-next/p3/P3-BREAKDOWN.md
Base: int-p3d. CPU only. Delete only what the P3 paths have replaced; nothing new. (Card batch 2 on int-p3d runs before this merges into int-p3e - write and test the code now.)

Delete in generate.cpp (find by symbol; 1.3.10 lines): `SAGUARO_ELASTIC_SLOTS_MIB` (~G:7259, ~17208: budgets come
from the plan, MEM-8), `give_floor` (~G:17080 and its uses ~17240, 17306, 17568, 17909: the floor is the staging
ring), `give_tail` (~G:18446), the refusal strings in `slot_admit_fit` (~G:18536-18546: "no RAM is left to pin",
"no VRAM is left for", "the slot budget ... has no room") and in `slot_grow_or_end` (~G:18607-18624), and the
`ram`/`vram` finish words of a slot. A memory shortfall is a wait or a pause, nothing else.
1. Grep the tree after: no "no VRAM is left" / "no RAM is left" text remains in engines/qfn (except comments
   recording history, which you also drop); no env read of the deleted names (update config/env_reads_allow.txt).
2. A test that pins it: an engine-lines host test (tools/engine_lines.py) or a source-independent check that the
   QFN engine emits no memory refusal on the fake paths; tag it CTX-1.
Run ONLY: that test + check_env_ban + the stdout lint.
REPORT-p3-delete-engine-refusals.md with the deleted list (file:line on your base), "Rules checked".
