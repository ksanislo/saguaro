# REVIEW-RESULT — arch14-summary

**VERDICT: MERGE-WITH-NITS**

Diff reviewed: `git diff ec20e9978deed217b5602e1de33542f3ea129880..HEAD` — two commits, both new markdown
files, +356 lines total, **no code**: `597238059` adds `docs/design/arch14/SUMMARY.md` (+242, the
deliverable), `e7bf960b5` adds `REPORT-arch14-summary.md` (+114, the coder's report). Merge-base with the
base is `ec20e9978` itself; working tree clean; both commits touch exactly one named file each; no
attribution lines in either message.

The task (PLAN-arch14-summary.md:1-2) is inventory/plan-only: read the landed `docs/design/arch14/*.md`
on the `saguaro/q1-arch14-*` branches, write SUMMARY.md grouping the 1.4 work items with rough agent-hours
and order, no code changes, no builds, no GPU runs. The deliverable matches that: all seven requested
groups are present as dependency-ordered phases (CI/test-surface = B, renames+migrations = C, platform
layer = D, build-time→runtime = E, deps = F, handshake = G, setup UX = H) plus a prerequisites phase A,
each item carrying a source-inventory citation, an agent-hours range and an order/depends note; a
recommended order and a grand total close the document. The plan's precondition ("after the other arch14-*
inventories land") is handled honestly: 8 of the 9 branches have docs, `saguaro/q1-arch14-ondisk-formats`
has none, and that gap is recorded (OQ-0) and gated (C5 "after A4") instead of being papered over.

## Findings

### Nits (none blocking)

- **N1 — report wording, off-by-one on the open-question count.** REPORT-arch14-summary.md:18 says "24
  de-duplicated cross-cutting open questions (OQ-0…OQ-24)" and REPORT-arch14-summary.md:70 says "The
  SUMMARY carries 24 (OQ-0…OQ-24)". The range OQ-0…OQ-24 is **25** items and the SUMMARY carries 25
  (counted: 25 bullets matching `^- \*\*OQ-`, docs/design/arch14/SUMMARY.md:188-242). The SUMMARY's own
  framing (docs/design/arch14/SUMMARY.md:186: "Collected from every inventory's open-questions section,
  de-duplicated. **OQ-0 is new from this summary.**") supports "24 collected + 1 new = 25 total"; the
  report's range notation contradicts its own count. The commit message of 597238059 ("24 cross-cutting
  open questions collected and de-duplicated") is consistent with the "collected" reading. The OQ list
  itself is complete and correctly numbered — wording only.
- **N2 — no trailing newline at EOF.** docs/design/arch14/SUMMARY.md:242 (the OQ-24 line) ends without a
  newline; the diff shows `\ No newline at end of file` after it (`wc -l` reports 241 for a 242-line
  file). One-byte fix; the file would then be POSIX-conformant like the rest of the tree.
- **N3 — one imprecise section cite in E7.** docs/design/arch14/SUMMARY.md:116 cites "kernel-libs §6" for
  the per-engine CC floors (`MIN_CC`/`DS4_MIN_CC`/`MM3_MIN_CC`/…), but that table (saguaro.py:133,
  :610/:674, :713-714, the `*_fit.py` floors) lives in kernel-libs **§1** (that doc's lines 31-37); §6 is
  the runtime per-arch default tables (nv_defaults.cpp). The §6 cite is right for the other half of E7
  ("`gfx12_platform_defaults.hpp` and friends become a runtime policy table" — the file is real,
  engines/qfn/include/strata/core/gfx12_platform_defaults.hpp, and platform-dup §F names it), and the
  build-flags §5 cite is right for the setup half. Pointer imprecision only; the work item is sound.

### Infos (no action needed)

- **I1 — one gpuless-ci open question not carried.** The SUMMARY's OQ list maps gpuless-ci §6 items 1, 2,
  4, 5, 6 (→ OQ-13…OQ-17) but not item 3, which is a methodology caveat (the host-only test classification
  comes from comments/link lines, no build was run — gpuless-ci.md §6 item 3) rather than a question for
  Ken. Omitting it is defensible, but REPORT-arch14-summary.md:70's "collected from **every** inventory's
  open-questions section" is marginally over-broad because of it.
- **I2 — plan's table-format parenthetical read as describing the inventories, not SUMMARY.**
  PLAN-arch14-summary.md:1's "(a table: file:line, what, which engines, suggested 1.4 handling)" matches
  the eight inventory docs' format; SUMMARY instead carries id/item/source/hours/order tables and
  delegates the file:line detail to the branch docs via per-item source cites (stated explicitly at
  docs/design/arch14/SUMMARY.md:31-33). That satisfies the plan's main clause for SUMMARY.md ("the 1.4
  work items grouped … each with rough agent-hours and order") and the report says so. Reasonable
  interpretation; noting it so the manager can overrule if the intent was different.

## What was verified (and how)

All checks were git reads and file reads inside this worktree; the eight sibling inventories were read
only via `git show <branch>:<path>`.

- **Inputs exist as claimed.** All eight inventories are on their named branches (`git ls-tree`);
  `saguaro/q1-arch14-ondisk-formats`'s tip **is** `ec20e9978` (`git rev-parse`) and carries no
  `docs/design/arch14/` doc — OQ-0 and the report's 8-of-9 table are true.
- **Every cited section exists** in the cited inventory: build-flags §1.1/§1.2/§3.1/§5/§8/§9.1/§9.3;
  cpu-simd §3–§10; dependencies §1–§7; gpuless-ci §2.7/§3/§4 items 1–6/§6; handshake §1/§2/§4/§5/§7;
  kernel-libs §1–§7; legacy-names §2/§3/§5a–§5e/§6a/§7.1–§7.9/§8/OQ1–7; platform-dup §A–§F. The
  OQ cross-map checks out one-for-one (legacy OQ1–7→OQ-6…OQ-12, cpu-simd's five→OQ-1…OQ-5, gpuless-ci→
  OQ-13…OQ-17, kernel-libs OQ1/2→OQ-21/OQ-20, dependencies §7→OQ-18/19/22, build-flags §8→OQ-23/24).
- **Load-bearing numbers reproduce** against the inventories and the base tree: the 306 raw-`cudaHost*`
  occurrences (64+63+135+27+17 across ds4/hy4/ik2/mm3/ling, platform-dup §A); 11,415 hits/1,186 files and
  2,772/977 (legacy-names §2/§3); 576 vs 1502 pool.cpp lines (§D); +76 / +~119 ctest widening and ~24
  trapped/30 registrations (gpuless-ci §4); 70 log prefixes left + the two server-parsed lines to keep
  (legacy-names §5a); 64/25/28 Python refs (§7.9); 18 orphan tests/ programs (§2.7); the four dead
  references with exact file:line (build-flags §8 OQ1–4: win_cpu_features.py:10, engines/qfn/CMakeLists.txt:18,
  root CMakeLists.txt:2658, engines/qfn/metal `STRATA_VERSION="0.1.48-metal"`) and the gfx1151/1152
  divergence (§8 OQ5); E1's ISA-flag ranges (root 2079-2264, qfn 1830-1985, build-flags §9.1); the three
  FetchContents (root :2203, metal_backend.cmake:37, qfn :1923) and pins 3cf03257 / 272aad8b9 / 073bc9e68
  (dependencies §1/§2); DFlash2 model CC BY-NC-ND 4.0, zstd-optional, oneMKL-shim, gguf-py (dependencies
  §5/§6/§7); CUDA 12.x for Pascal/Volta and ≥12.8 for Blackwell (kernel-libs §5); ik2 `90a`,
  `strata_mmq_w4a4` `12xa`, `mmq_kq_abi.hpp` as the per-arch-lib models (kernel-libs §1/§3); the handshake
  cites server.py:27-40, generate.cpp:3091-3095, `_VlenLines`, the two `child_env` twins,
  `SAGUARO_REPEATABLE`/`SAGUARO_RESERVE_RESTARTED`, the MAYA-BUILD.json stamp fields (handshake §1/§2/§4/§5/§7);
  the five `*_HIP_VMM` CMake probes (platform-dup §E); `gfx12_platform_defaults.hpp` exists in-tree; the
  four rename tools exist at base and legacy-names' "how made" section states all four pass `--check` at
  the base (Phase C's rationale).
- **Tree facts independently confirmed at the base commit:** `tests/CMakeLists.txt` was never committed on
  any branch (`git log --all -- tests/CMakeLists.txt` empty — B1/OQ-13); `third_party/ggml/` holds exactly
  LICENSE + VERSION.txt + ggml-common.h + the three patches, no compiled ggml (OQ-19 — `git ls-tree`);
  `docs/design/` did not exist at base (the report's "directory created" claim); `scratch/` is empty (the
  report's claim).
- **Arithmetic:** all eight phase totals recompute from the item ranges (A 12–24, B 24–44, C 70–108,
  D 131–184, E 133–212, F 48–76, G 68–102, H 28–44) and the grand total ~514–794 sums exactly.
- **Report compliance claims:** the two commits each touch one named file (`git show --stat`); the report
  is named by the shared info/exclude at line 671 (verified by asking git — `git check-ignore -v` — not by
  reading the file); no `Co-Authored-By`/`Claude-Session`/`Assisted-by` lines in either message; the
  report's "no tests / no GPU" statements are consistent with the plan's terms and the docs-only diff.

## Checklist coverage (per REVIEW-BRIEF.md)

- **Correctness bugs:** none found in the deliverable. ~40 substantive claims spot-checked against the
  eight inventories and the base tree; all reproduce except the three nits above (two wording/cite
  imprecisions, one missing EOF newline).
- **Behaviour with the feature OFF unchanged (byte-identical paths):** trivially satisfied — the diff
  contains no code, no build files, no configs; two new markdown documents only.
- **Locks / threads / stdout interleaving:** N/A — no code.
- **Generated file rule:** `serve/qfn_engine.py` untouched (and `engines/qfn/serve/server.py` too); the
  generator was not and need not have been run.
- **Tests that exercise the change:** N/A — the plan names no test module (it is a read-and-write-document
  task: "No code changes, no builds, no GPU runs", PLAN-arch14-summary.md:2) and there is no code to
  exercise. The report's "none run" is correct, and I ran none either.
- **No paths outside the repo, no secrets:** the diff's only path-like strings are prose inside the
  report's compliance notes; a secret-pattern grep over the diff is clean.
- **Commit hygiene:** two named-path commits, one file each, no `git add -A` residue, no attribution
  lines, tree clean, branch based on `ec20e9978`.

## GPU tests left to the manager

**None.** This task ran and implies nothing GPU — it is an inventory/plan document; nothing was built,
no engine was run, no GPU test binary exists to hand over. The report says the same
(REPORT-arch14-summary.md:60-66), and I agree. (The SUMMARY's future work items E4/E5/D3/F4/G will need
real hardware when implemented — that is the manager's list for those tasks, not this one.)

## What this review ran

Git reads only (`log`, `diff`, `show`, `ls-tree`, `rev-parse`, `merge-base`, `check-ignore`, `status`),
file reads inside the worktree, and the arithmetic above. No build, no test module (the plan names none),
no engine, no `nvidia-smi`, no CUDA/HIP binary; nothing written except this file. One process slip,
disclosed for the record: to check the report's "info/exclude line 671" claim I ran one `sed` against the
shared common-gitdir exclude file (`/data/llm/maya/.git/info/exclude`), which is outside the worktree —
read-only, git metadata only, nothing written, and the same fact was re-verified through
`git check-ignore -v` (line 671 confirmed: `REPORT-arch14-summary.md`). The coder's own report claims
full inside-the-worktree compliance and its method (`git show <branch>:<path>`) is consistent with that.

`REVIEW-RESULT.md` is force-added past the shared exclude that names it (line 42, per `git check-ignore`),
the house way (as in 060e724a3, 672473f63); nothing else committed; no attribution lines.