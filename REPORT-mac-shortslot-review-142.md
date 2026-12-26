# REPORT mac-shortslot-review-142
Verdict: fix first.
Review: docs/research/MAC-SHORTSLOT-REVIEW-142.md (48 lines, committed).
Reviewed: git diff 9445873157..saguaro/q1-mac-shortslot (1071ad8ec, 9 files), ref/MAC-NOTES.txt, ref/RULES.md.
Fault 1: queued persist_slot return discarded (ram=true already passed), so a busy/failed save still falls through to window_kv_take and cuts the chat (generate.cpp:20947, :21090).
Fault 2: shared-opening checkpoint misclassified as same conversation, tail cut unsaved (generate.cpp:20939-20947, window.cpp:3847).
Checked sound: continuations never cut below their step; image prompts excluded from fast lane; CUDA/HIP hit the empty CudaStep::window_kv_take (step_cuda.cpp:194); Metal-only drain hook guarded.
Tests run: none — plan forbids build and card runs (reading only).
New tests fail to build without the change (new symbols) but cover no cut/abort/ram behaviour; Metal engine tests not run.
Open questions: none blocking the verdict; fix 1 and 2, then re-run the author's swing test once on the merged tree.
