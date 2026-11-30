# g11 - manager's test merge onto today's dev (c581e882b + p40a 7feb95cf6): CONFLICTS - one reconcile round, then the mortar card run

Review round 3 passed (MERGE-WITH-NITS). Dev now carries u84a (upstream Maya v1.1.79..v1.1.84) and G3/G4, so merging this
branch conflicts in: src/hy4/hy4_vision.cu (~5 hunks: upstream's vision changes vs this branch's HIP/FP16 fallback),
docs/HY4-FLASH.md (2), README.md (1).
Do: `git merge saguaro/qfn-first` into this branch (NOT a rebase); resolve each hunk keeping BOTH sides (upstream's change
lands, this branch's HIP fixes survive); build saguaro-hy4 for CUDA sm_75 in a NEW scratch/ dir AND the HIP syntax check
as before; run the hy4 unit tests (hy4_elastic_test, hy4_pstream_test, hy4_snap_test: cmake -DMAYA_BUILD_TESTS=ON);
commit; FIX-REPORT.md with each hunk's resolution. Temp files under scratch/, never /tmp. Nothing else.
