# P125x card test batch 3 (manager, mortar 9070 XT 16 GB / 96 GB RAM, HIP, test/p125-card3 = dev + latest P125u/w/x/y) - FIX-FIRST. Logs: ref/card-mortar-c3/ (summary.out = the test script's output, engine/server logs). Do not start servers or touch GPUs; build the engine in a NEW dir under scratch/ (CUDA sm_75 + HIP syntax check); commit each fix; FIX-REPORT.md.
PROGRESS: the resumes reuse what was read: cut 1 at 28,160 -> continued with 42,240 reused, cut 2 -> 56,320 reused.
FIX-FIRST 1: "the low read ended before position 60000 (cut 3)" - after the 2nd resume the low read ended before the
3rd cut point. In engine.log after 00:21:58: did the read finish, error, or end at a pause that was not resumed? If it
ended with an error or was dropped, fix that; if the read is simply faster now and passes 60000 between the test's
polls, say so with the log lines and make the test's 3rd cut come from what the read reached (not a fixed position),
keeping the bar strict: each resume reuses everything read before its pause, and the read finishes.
