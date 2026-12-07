# REPORT — arch14-summary

Task: `PLAN-arch14-summary.md` — read every `docs/design/arch14/*.md` on the `saguaro/q1-arch14-*` branches
and write `docs/design/arch14/SUMMARY.md`: the 1.4 work items grouped (build-time→runtime, platform layer,
renames + migrations, deps, handshake, CI, setup UX), each with rough agent-hours and order; input for the
Opus 1.4 plan.

Base: `saguaro/dev` @ `ec20e9978`. Branch: `saguaro/q1-arch14-summary`. **Inventory / plan only** — no code
changed, nothing built, no GPU touched (the plan's own terms).

## What changed

One file added:

- `docs/design/arch14/SUMMARY.md` (new, 242 lines). Distills the eight landed inventories into eight
  dependency-ordered phases (A–H) of work items, each with a source-inventory citation, a rough agent-hours
  range, and an order/depends note; plus a one-line-per-phase recommended order, a grand-total estimate
  (~514–794 rough agent-hours), and 24 de-duplicated cross-cutting open questions (OQ-0…OQ-24) for the Opus
  plan / Ken.

No other file was touched. No code, no build files, no configs.

## What was read (the inputs)

Every `docs/design/arch14/*.md` that has landed on a `saguaro/q1-arch14-*` branch, read via `git show
<branch>:<path>` (read-only, no checkout, no path outside the worktree):

| inventory | branch | status |
|---|---|---|
| `build-flags.md` | `saguaro/q1-arch14-build-flags` | read |
| `cpu-simd.md` | `saguaro/q1-arch14-cpu-simd` | read |
| `dependencies.md` | `saguaro/q1-arch14-deps` | read |
| `gpuless-ci.md` | `saguaro/q1-arch14-gpuless-ci` | read |
| `handshake.md` | `saguaro/q1-arch14-handshake` | read |
| `arch14-kernel-libs.md` | `saguaro/q1-arch14-kernel-libs` | read |
| `legacy-names.md` | `saguaro/q1-arch14-legacy-names` | read |
| `arch14-platform-dup.md` | `saguaro/q1-arch14-platform-dup` | read |
| *(ondisk-formats)* | `saguaro/q1-arch14-ondisk-formats` | **no doc** — branch tip is the base commit `ec20e9978`; that inventory has not landed |

The plan's precondition ("after the other arch14-* inventories land") is therefore 8-of-9 met. The missing
ninth is recorded as **OQ-0** in the SUMMARY and as open question 1 below; the on-disk-format group (C5) was
planned from `legacy-names.md` §7 + `dependencies.md` and flagged accordingly.

## Files

- Added: `docs/design/arch14/SUMMARY.md`.
- The directory `docs/design/arch14/` did not exist on this branch and was created for the file.
- `scratch/` left empty (no temp files were needed; all reading was via `git show`).

## Tests run and their results

**None.** The plan names no test modules (it is a read-and-write-document task: "No code changes, no builds,
no GPU runs"), and there is no code to test. The only verification performed was that the document was
written and committed cleanly:

- `git status` clean before and after the SUMMARY commit; the commit touches only `docs/design/arch14/SUMMARY.md`
  (1 file changed, 242 insertions).
- No build, no test, no GPU command was run at any point.

## GPU tests left to the manager

**None for this task.** This task ran nothing — no build, no engine, no `nvidia-smi`, no GPU test binary — so
there is no GPU verification to hand over from it. (Noted for completeness: the 1.4 work items the SUMMARY
plans — per-arch kernel libs E4, runtime VMM probes D3/E5, the handshake G, the bundled GPU runtime libs F4 —
will each need real-hardware GPU verification when they are implemented; that is future work for the manager,
not a product of this inventory/plan task.)

## Open questions

The SUMMARY carries 24 (OQ-0…OQ-24), collected from every inventory's open-questions section and
de-duplicated. The ones that most affect the Opus 1.4 plan, in priority order:

1. **OQ-0 (new, from this task):** `saguaro/q1-arch14-ondisk-formats` has no inventory doc — the on-disk
   migration group (C5) is planned from `legacy-names.md` §7 + `dependencies.md` alone. Land that inventory
   before committing C5.
2. **OQ-1 / A2:** Is ggml-cpu (external) in scope for "nothing machine-specific at build time", or does 1.4
   replace its CPU lane with the shared core layer? Blocks E6 and F1.
3. **OQ-2 / A1:** Are the model engines (DS4/Hy4/IK2/MM3/Ling) expected to build on MSVC, or GCC/Clang-only?
   Determines whether the `target()`-empty path (cpu-simd §7) is a real gap. Blocks C1 and E3.
4. **OQ-6 / A1:** The shared namespace / include-tree name (`saguaro::` / `include/saguaro/`?) — C1/C2's work
   order is fixed either way, but the name is needed before the rename sweep.
5. **OQ-7 / A3:** `maya-metal` keep-or-rename (the one user-visible binary name) and the `maya:*` metrics
   namespace (a wire name — decide with the dashboards).
6. **OQ-8…OQ-12 (C5):** the wire release-window rule for dual-read/dual-route, the `indexedDB("maya")`
   migrate-vs-fresh call, the three autotune-table magics, and `strata_tune`'s place in
   `migrate_configs.py` — all need a decision before the migration work starts.
7. **OQ-13…OQ-17 (B):** `tests/CMakeLists.txt` was never committed (dead reference or missing file?),
   `expert_parity`'s data guard, the 18 orphan `tests/` programs, `test_vs_llamacpp.py` discovery, and the
   dead `test_setup_intel_prefill.py` — settle before/while widening CI.
8. **OQ-23 (A5):** four dead references the build-flags inventory surfaced (stale `win_simd_features`, dead
   `SAGUARO_ENABLE_SYCL`, dead `glm_dsa.cmake` include, frozen `STRATA_VERSION="0.1.48-metal"`) — cheap
   remove-or-restore cleanup.

The remaining OQs (OQ-3/4/5 CPU-dispatch style, OQ-18/19/22 dependency hygiene, OQ-20/21 kernel-lib shape)
are recorded in the SUMMARY with their source sections.

## Compliance notes

- Stayed inside the worktree the whole run; every path used was relative (the only absolute path referenced
  anywhere is the worktree's own `docs/design/arch14/SUMMARY.md`). No `/tmp`, no `/opt/llm`, no other
  `/data/llm` folder was read, listed or written. Sibling-branch docs were read with `git show <branch>:<path>`
  (in-worktree git operations), never by checking out or touching another worktree.
- No GPU command of any kind (no CUDA/HIP test binary, no engine, no `nvidia-smi`); nothing was built.
- No sub-agents were started; every step was done directly, one request at a time.
- Committed after the deliverable with a named path (`git add docs/design/arch14/SUMMARY.md`, never
  `git add -A`); no `Co-Authored-By`, `Claude-Session` or `Assisted-by` lines. `serve/qfn_engine.py` was not
  touched (nor any engine source).
- This report (`REPORT-arch14-summary.md`) is named by the shared `info/exclude` (line 671), so it will be
  committed with `git add -f` — the house pattern the qfn-windows commits used for their report files.

## Commits

- `597238059` — arch14-summary: `docs/design/arch14/SUMMARY.md` (the deliverable).
- (next) — this report.