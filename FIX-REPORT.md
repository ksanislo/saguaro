# FIX-REPORT - N1 fix pass (answers `REVIEW-RESULT.md`; 7 commits on top of 81175f93d)

Every FIX-FIRST finding fixed, every cheap nit fixed; one commit per finding. Every
number cited below was re-measured in this worktree before editing (grep / file reads /
`git show` - no binaries run). Docs only: `serve/qfn_engine.py` and `server.py` untouched,
nothing to re-extract, no GPU touched, nothing read outside the worktree (PolyStrata was
read from its in-tree copy `ref/polystrata/` only).

## Findings

### 1 (Medium, FIX-FIRST) - the static_assert count - FIXED, `9ef1a0549`

Re-measured: 54 files in `engines/qfn/src/kernels/cuda/`, 12 reference
`kCompiledGeometry` (13 assert lines, `qsa_pattn.cu` twice); 0 of the 23
`engines/qfn/metal/kernels/` files reference it (the tree's single `static_assert` is
`moe_mm.metal:135`, quant format units) and no HIP kernel tree exists
(`CMakeLists.txt:74-79`: HIP compiles the same CUDA sources). Rewrote the claim in all
three files to what is true: `compiled_geometry_mismatch()` refuses the foreign shape at
load; 12 CUDA kernel files pin it via `static_assert`, plus
`include/strata/kernels/cpu/expert.hpp:39` (assert) and the run-time compares in
`src/core/native_dense.cpp:159` / `gguf_reader.hpp:659,793`; Metal/HIP stated honestly.
The notes keep the reviewer-verified "19 references" figure, now with its full
breakdown (13 + expert.hpp + 2 reader + 1 dense + 2 test; `geometry.hpp:6,71` excluded
as comment + definition). Path-A's blocker now rests on the load-time refusal, as the
review says it should.

### 2 (Medium, FIX-FIRST) - the plan's "ALSO": PolyStrata - FIXED, `6b8a16bf5`

Read `ref/polystrata/engine/src/poly/qwen35.cpp` and the engine/docs around it (in-tree
copy; `/data/llm/ref/polystrata` itself stayed unread) and checked P0-P7 against it:
ROADMAP gains an "ALSO" section + open question 5, `ref/q36-notes.md` a full-cite
"PolyStrata" section, the REPORT decision a bullet. Verdict per phase: it is a second
*beside*-engine (own `Engine` base, kernels, serve stack; `docs/BACKENDS.md:228,266`), so
the A-vs-B call is unmoved - its own docs run strata-q36 beside strata-poly and give
q36 the reads, 8,958 vs 5,666 tok/s (`BACKENDS.md:2318-2340`); P2 has a real proven
park/spill design (`conversations.hpp:1-14,258,293`); P3/P4 offer nothing (plain
`READY %d stop`, `main.cpp:1341`; no YaRN in `qwen35.cpp`); P5/P6 same features in a
foreign tree; P7/P8 its measured sm_75/sm_61/Pascal/gfx906 paths
(`OLDER_GPUS.md:24-27,43`) and two-card split (`MULTI_GPU.md:361`) are the references
for our unmeasured silicon; P1 gets the quant refusal fact (`BACKENDS.md:2323-2324`)
and Ornith's published APEX quants + 122B sibling (`ORNITH.md:4,11-13`). The open
questions now acknowledge all of it.

### 3 (Minor) - dangling `rope_table_rows.hpp` - FIXED, `88183571e`

`grep -rn rope_table_rows` = 0 hits confirmed. P4's contract is now
`include/strata/kernels/rope_scaling.hpp`, with the Metal use-site
(`metal/src/engine/setup_host.cpp:17`) cited.

### 4 (Minor) - the "1.1 GiB" attribution - FIXED, `85f9b032c`

`git show c2947a923` re-read: it is the hybrid-start VRAM *refusal* fix and carries no
fixed buffer figure. The notes now present ~1.1 GiB as an estimate (matching
ROADMAP's heading) and say why the attribution was dropped.

### 5 (Minor) - "every differing field" overclaims - FIXED, `946a26f85`

ROADMAP and REPORT now say the table's *bolded geometry fields* are refused, and name
the two exclusions: expert count / top-k are deliberately run-time sizes
(`family_layout.hpp:103`; q36's caps accept 256 / top-8, `q36_engine.cu:972` re-read)
and the check has no PLE field (`:113-133`). `ref/q36-notes.md` already said "every
bolded field" - unchanged.

### 6 (Minor) - line-citation drift - FIXED, `30f080dd2`

Re-read all three: `llama-arch.cpp:41-42` -> `:42-43` (qwen35moe :42, qwen4exp :43);
family switch `generate.cpp:2963-2975` -> `:2962-2978` (in both ROADMAP and notes);
sampling dict `server.py:9252-9253` -> `:9253-9254`. `FAMILY_MODEL_NAMES :9241`
re-checked while at it - still correct.

### 7 (Info) - `python -m unittest serve.test_q36_config` - FIXED (cheap), `754aaad3e`

REPORT now says the command runs with cwd `engines/qfn` (module verified at
`engines/qfn/serve/test_q36_config.py`).

### 8 (Info) - vendored byte-identity vs the pinned SHA - NOT CHANGED, deliberately

Not fixable in this worktree: it needs the network fetch the run rules refuse (and the
review itself did not attempt it). Nothing in the docs claims more than "vendored at the
pinned SHA per the README's own recipe", so there is nothing to soften. Left as the
review's own suggestion: a manager with network `cmp`s the four specs against the
README's re-fetch recipe.

## Tests run / left

- Run here: nothing executable - the fix pass is docs-only; verification was grep, file
  reads and `git show` only. The plan names no test modules, so none were run (unchanged
  from the coder's report; the reviewer's CPU syntax-check re-run of
  `model_family_test.cpp` still stands).
- Left to the manager (GPU) - unchanged from `REPORT-n1-qwen36-35b.md`: `engines/qfn`
  CUDA/HIP builds incl. `strata-q36`/`strata-q36ref` (all builds but gfx906; arch tiers
  61/75, gfx1100/gfx1201), `saguaro-qfn --families`, `q36ref` + restored
  `tools/qwen35/q36_lgcmp.py`, `q36_vision_cmp`, post-P1 card smoke (`end_marker.py`,
  `health.sh`, `cardrun.py`) then `pause.py`, `save_restore.py`, `park.sh`,
  `elastic_start.py`, `p40_sweep.sh` per phase; CPU-optional: `model_family_test`,
  `python -m unittest serve.test_q36_config` (cwd `engines/qfn`), `qwen35_sampling_test`;
  network-optional: the finding-8 `cmp`.

Constraint notes: relative paths only, no cd/stash/pkill, no sub-agents, `ref/` edits
committed with `git add -f` (house way, info/exclude:39), scratch untouched (nothing to
keep), one commit per finding, no Co-Authored-By / session lines, `serve/qfn_engine.py`
untouched.
