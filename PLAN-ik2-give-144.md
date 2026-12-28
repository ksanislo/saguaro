# ik2-give-144 - Inkling 2 on the model host: experts give way to chats (unit 3)
Base: saguaro/q1-int-144. CPU build and tests, CUDA + HIP compile of the changed files; NO card, no model start. ref/RULES.md binds. Nobody reads questions: decide, write the reason, finish.
Ken: a REAL port. The part moves onto the shared code (runtime/, app/model_host, serve/); the old program's loop is never called or wrapped for it. Reference for how a family does it: models/nemochonk, models/glimmer, models/qfn (quote file:line in the report). The old program (saguaro-ik2) keeps working unchanged and stays the default.
docs/design/IK2-ON-HOST.md, "Unit 3" has the plan in 7 steps: build it. Then
8. the experts in RAM give RAM back too when chats or other programs need it (runtime/experts RamStore, as models/qfn does), and context that is not used costs nothing on the card: a load at 1M context starts as fast and with as many experts on the card as one at 32K.
Where a shared part (Residency, the store's give-way) can do a step of that plan, use it instead of a new one and say so.
Tests: the family's fake-card tests plus one that FAILS without your change (prove it: take the change out, show the failure). Commit per step, REPORT-ik2-give-144.md with: done / not done (honest), new card memory booked in the plan, the exact card test commands (one T4 first), known gaps.

## Manager's decision, 12-27 (binding)
Item 8's first half (the experts in RAM give RAM back) is OUT of this job: job ik2-drive-144 builds it with the drive re-read. It is not a missing item here any more.
Still to fix from REVIEW-RESULT.md: finding 2 (no new line and answer 0 with the switch off), 3 (the load's own ghost multiplier), 4 (the forced-offload corner: no keep_now sizing where no give-way is wired), 5 (pools_vmm reset with the switch).
