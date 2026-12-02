# MERGE CHECK (manager, 12-01 16:40 PST) - FIX-FIRST: the rename layer fails on this branch

FIX-FIRST

Merged onto dev and run on a clean checkout: `python -m unittest discover -s tools -p "test_*.py"` -> 1573 tests,
FAILED (failures=2): test_rename_upstream.RealTree.test_check_passes_over_the_worktree (rename_upstream.py) and
test_internal_tool_check_passes_over_the_worktree (rename_internal_maya.py). `tools/saguaro/rename_upstream.py --check`
says: 2 file(s) would change: tools/maya_bench.py, tools/test_maya_bench_compare.py.
Cause: the v1.2.4-era engines/qfn option names you map (STRATA_*) and their tests are spelled literally, and the rename
layer rewrites them. Fix: keep the old names out of the literal spelling the way the rest of the tree does it (an
exception entry in the rename tool's own exception list for exactly these mappings, or build the old prefix from
parts, e.g. "STRATA" "_" + name) - whichever the tool's documented exceptions mechanism prefers; say which. Then run
the whole tools suite and `tools/saguaro/rename_upstream.py --check` on a clean checkout (not a worktree that holds a
nested wt-allow/ folder). No GPU.
