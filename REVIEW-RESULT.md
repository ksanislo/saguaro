# MANAGER - FIX-FIRST (merge readiness): bring dev in and resolve the conflicts

FIX-FIRST

Your review passed (MERGE-WITH-NITS), but dev moved on since your base fba6d7e02 and the branch no longer merges: a merge
of dev 6118d904e (saguaro/qfn-first) + this branch conflicts in
- src/ik2/ik2_main.cu, 2 hunks:
  (1) ~12631: dev's nopin rule `EC.loc[...] >= 0 || (g_two.on && g_two.own[...])` (pr-take-2, upstream #1381: no host pin
      for experts GPU 1 holds) against upstream's split_unpin_plan + pin_ram_check block. Keep upstream's block AND the
      #1381 rule (or show upstream v1.1.86 already does #1381's job another way - say where).
  (2) ~13026: dev's early two-GPU setup (`two_early_done ? g_two.on : two_setup(...)`, its graph rule) against upstream's
      pfx_reserve / peer_all / lane-parity / split_pin_rest / ahead_setup / pfx_init block. Keep upstream's block with
      dev's early-setup path (find which dev commit added two_early_done - git log -S two_early_done - and keep what it
      fixed).
- docs/HY4-FLASH.md, docs/SETTINGS.md: one hunk each - keep both sides' facts.
Do: `git merge saguaro/qfn-first` into this branch (a real merge; no rebase), resolve, then rebuild saguaro-ik2 (CUDA sm_75,
MAYA_ENABLE_CUDA=ON) and every engine your diff touches (ik2, hy4, ds4, kernels/core users, engines/qfn), run
ik2_plan_test, hy4_elastic_test, the serve tests you ran before, and tools/saguaro/rename_upstream.py --check. Also run the
HIP syntax check for src/ik2 (tools/hip_syntax_check.py; toolchain /data/llm/toolchains/rocm-7.1-syntax) - AMD is
first-class. Commit; append a "merge with dev" section to FIX-REPORT.md. Stay inside your worktree.
