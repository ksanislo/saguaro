# REPORT — arch14-ondisk-formats

Task: `PLAN-arch14-ondisk-formats.md` — inventory every on-disk format the engines and the server write or read
(packs, expert profiles, session/slot files, calibration caches, the savings ledger, configs): header/version
fields, what invalidates them, the migrations that exist, and which need a version + migration before 1.4 ships
binaries or changes names. Deliverable: `docs/design/arch14/ondisk-formats.md` (table: `file:line | what |
engines | suggested 1.4 handling`), committed by named path.

Base: `saguaro/dev` @ `ec20e9978`. Branch: `saguaro/q1-arch14-ondisk-formats`. **Inventory only** — no code
changed, nothing built, no GPU touched (the plan's own terms).

## What changed

Two files, two commits:

- `docs/design/arch14/ondisk-formats.md` (new, 260 lines) — the inventory. Intro (headline finding: three format
  families with three levels of versioning discipline), a `ref/` exclusion note, then eight sections of
  `file:line` tables in the house style set by `handshake.md` (commit `465a452fc`):
  §1 packs and indexes (GGUF v3, strata-pack v1, `.strata` v1/v1.1, native_experts v3/v4, the DS4/MM3/HY4/QFN
  pack layouts, DSE1/HYE1 engrams, tokenizer dir, sources.json), §2 expert profiles and learned state (STRP v1,
  LNGP, the three **magic-less** raw-count formats, the HOT1 files, GLM usage/prior text files), §3 session and
  slot files (all six engines: magics, versions, identity strings, folder/cap semantics, MMI1), §4 calibration
  and tuning caches (settings.json calibration, IK2/LING calib stores, vision-memory, gemm-autotune,
  hipBLASLt/rocBLAS tables, lt-picks, tune history, presets, profiles, engine-component), §5 server state,
  configs and notes (savings ledger + its `migrate()`, turn records, the note files, sidecars, build stamps,
  install state, crash dumps), §6 shipped data/catalogs/test fixtures (with the shipped profile sizes), §7
  invalidation and existing migrations (every migration found, marked), §8 the verdict (eight numbered answers
  to the plan's question: what needs a version + migration before binaries ship or names change), §9 open
  questions.
- `REPORT-arch14-ondisk-formats.md` (this file).

No other file was touched. No code, no build files, no configs. The directory `docs/design/arch14/` did not
exist on this branch and was created for the doc.

## What was read (the inputs)

- The whole tree, read-only: every magic/version constant cited was re-verified against this checkout with
  `grep -n`/`sed -n` before the doc was written (STRSESS, MAYALST2, GMAYESS1, DS4SLOT2, DS4META3, MM3STAT1,
  MM3DSPK1, HY4CONV2, HY4STAT1, IK2CONV1, IK2HOT1, HY4HOT1, LRP2, LNGP, STRP, STRATA, DSE1, HYE1, MMI1,
  STRATA_GEMM_AUTOTUNE_V1, STRATA_HIPBLASLT_TUNING_V1, the schema fields, and every cited path). Shipped-data
  sizes taken from `ls -la data/*.bin`; the shipped-file list from `git ls-files data/`.
- Sibling inventories via `git show` (in-worktree git operations, no checkout): `handshake.md` @ `465a452fc`
  (house style + the handshake cross-references), `SUMMARY.md` @ `597238059` (this doc is its OQ-0 and feeds the
  C5 on-disk group), `legacy-names.md` §7 (the name-migration angle — cross-referenced, not duplicated).
- `ref/` was not inventoried (the plan's sibling docs' convention): the parity references write nothing the
  engines read.

## Files

- Added: `docs/design/arch14/ondisk-formats.md` (the deliverable).
- Added: `REPORT-arch14-ondisk-formats.md` (this report).
- `scratch/` was not needed (no temp files; every check was a direct grep/read).

## Tests run and their results

**None.** The plan names no test modules (it is an inventory task: "No code changes, no builds, no GPU runs"),
and no code was changed. The only verification was that every citation in the doc resolves in this checkout
(the grep/sed pass above) and that the commits touch only the named paths:

- `git status` clean before the doc commit; the commit touches only `docs/design/arch14/ondisk-formats.md`
  (1 file changed, 260 insertions).
- No build, no test, no GPU command was run at any point.

## GPU tests left to the manager

**None for this task.** Nothing was built or run — no engine, no `nvidia-smi`, no GPU test binary — so there is
no GPU verification to hand over. (Noted for completeness: the 1.4 work this inventory feeds — the C5 on-disk
group, the profile-header addition, the identity-schema convergence — will each need real-hardware verification
when implemented; that is future work, not a product of this task.)

## Open questions

Carried from the doc's §9 (and two run-level notes):

1. `data/expert-profile-qwen4.bin` is referenced (saguaro.py:789) but not in the repo — generated at setup, or
   a dead reference?
2. The two engram formats (`DSE1` DS4 vs `HYE1` HY4) differ in field order — converge in 1.4 or declare both?
3. Should the six session identity schemes become one declared record exchanged in the handshake
   (handshake.md §7.1), or stay file-internal?
4. `.strata` (container) and strata-pack (manifest + bins) are two pack formats for two engine families —
   converge, or keep two declared containers?
5. GLM slots are "emptied at start" unless `SAGUARO_GLM_SLOT_KEEP=1` (generate.cpp:1400,1446) while setup points
   the dir at install state to keep them (saguaro.py:5482) — which engines actually set KEEP on a stock install?
6. Run-level: this doc resolves `SUMMARY.md`'s **OQ-0** (the missing ninth inventory) and supplies the C5
   on-disk group's input; the C5 plan should be re-checked against §7/§8 of this doc before it is committed.
7. Run-level: the three raw profile formats (DS4/MM3/IK2 — no magic, no version) are the doc's top finding
   (§8.1); if 1.4 adds headers, the `tools/refresh_ds4_profile.py` proof record and `tools/ds4/profile.py`'s
   checks need the same change.

## Compliance notes

- Stayed inside the worktree the whole run; every path used was relative. No `/tmp`, no `/opt/llm`, no other
  `/data/llm` folder was read, listed or written. Sibling-branch docs were read with `git show <commit>:<path>`
  (in-worktree git operations), never by checking out or touching another worktree.
- No GPU command of any kind (no CUDA/HIP test binary, no engine, no `nvidia-smi`); nothing was built.
- No sub-agents were started; every step was done directly.
- Committed after each numbered step with named paths (`git add docs/design/arch14/ondisk-formats.md`, never
  `git add -A`); no `Co-Authored-By`, `Claude-Session` or `Assisted-by` lines. `serve/qfn_engine.py` was not
  touched (nor any engine source).
- This report is named by the shared `info/exclude` (line 667 of `/data/llm/maya/.git/info/exclude`, the
  worktree's git dir), so it is committed with `git add -f` — the house pattern the arch14-summary and
  qfn-windows reports used. `PLAN-arch14-ondisk-formats.md` is left uncommitted.

## Commits

- `b89045d78` — arch14: `docs/design/arch14/ondisk-formats.md` (the deliverable).
- (next) — this report.