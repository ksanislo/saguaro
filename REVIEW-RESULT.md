VERDICT: MERGE

# REVIEW-RESULT-gl1-6-setup.md - review of saguaro/q1-gl1-6-setup (e1bc2ca97..HEAD, d8c848e54)

Reviewed `git diff e1bc2ca97ecf3ef8254f27ed058b182f15af1195..HEAD` (8 commits, 4 new files, 1023 insertions,
0 deletions - purely additive: REPORT-gl1-6-setup.md, tools/glimmer/models.json, tools/glimmer/setup.py,
tools/test_setup_glimmer.py) against PLAN-gl1-6-setup.md, its binding MANAGER NOTE, ref/PLAN-glimmer.md (GL1.6
row, §§0/2/3/5/6), ref/DECISIONS-ken-glimmer.md (Q2/Q3/Q5/Q9/Q11/Q12/Q16/Q17) and REPORT-gl1-6-setup.md.

## What the reviewer ran (CPU only, one at a time, inside the worktree)

- `python3 -m unittest tools.test_setup_glimmer -v` - **Ran 23, OK** (the report's claim, reproduced).
- `python3 scratch/check_pins.py` (reviewer's scratch, uncommitted) - cross-checked **every** catalog pin
  against ref/hf-pins-20261220.txt entry by entry: the 3 default-pack files (name + exact size + sha256), the
  8 ggml-org and 23 unsloth files (the file sets match exactly - nothing extra, nothing absent), and all 3
  revisions (916bf4e6737f6e99751310a7d4c569f21da516aa / 4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa /
  ed6648bec6218743a833b54606b4ab8a6fce0d87). **All 37 pins match the manager's file byte for byte** - the
  MANAGER NOTE's "fill the catalog from that file only" holds, and the note's named files (model /
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K / mmproj-Muse-Glimmer-1.5-30B-INT4; ggml-org's Q8_0 trio; the three
  revisions) are exactly what the catalog carries.
- `python3 tools/glimmer/setup.py` - the offer table prints as the report says (mangonel 8 offered / 53.9 GB,
  the other hosts 5 / 19.2 GB, 34 importable files, gate holds none).
- `python3 -m py_compile` on the module and the test module - clean; the catalog parses as JSON.
- The HIP syntax check as the task names it (toolchain arguments as given, TMPDIR under scratch/,
  compile-only): 91 of 91 clean for gfx1201, rc 0 (details under "HIP / CUDA build" below).

## Findings by severity

**Correctness bugs: none.** The gate (`pinned()`, tools/glimmer/setup.py:136-145) holds any file whose name,
exact size or 64-hex lowercase sha256 is missing or malformed, with the license files exempt by name (the
house's LICENSE handling); `download_gb()` (setup.py:158-161) sums only pinned files that carry a size;
`entry()` (setup.py:225-249) refuses with a naming ValueError while the pack is unpinned and otherwise builds
the `offer_download` shape saguaro.py reads (repo/revision/files/sha256/sources/download_gb - as
saguaro.py:14021 hy4_entry builds it; per-file sources feed file_url, saguaro.py:5553-5558; the free-disk
check at saguaro.py:5802 is unchanged and fed by `download_gb`). The host profiles match the house's HARDWARE
table (families/qwen4.py:86-93) and ref/PLAN-glimmer.md §6's figures (3.47 / 12.80 / 13.89 / 14.60 GiB a
card). `ENGINE` (setup.py:34) carries exactly the descriptor's three keys (families/__init__.py:28) with
`planner: True` as families/qwen4.py:24 and families/qfn.py:20 do, and `maya_quants.family_of` already reads
the `saguaro-glimmer` exe stem as "glimmer" (tools/maya_quants.py:490-491, GL1.4's row) - the report's
"registration is the hook" reading checks out.

**Feature OFF unchanged:** the diff is 4 new files; no shared file is touched, `families/` carries no glimmer
descriptor (Q2: no stopgap; the engine is GL1.1's, not in this tree), and nothing in saguaro.py / serve/ /
families/ imports tools/glimmer/setup.py except its own test - every existing path is byte-identical.

**Generated files:** serve/qfn_engine.py untouched. **Locks / threads / stdout interleaving:** none - the
module is synchronous and single-threaded; the `__main__` block prints in one thread. **Tests exercise the
change:** the 23 tests assert exact values (the full revision and its tree prefix against
tools/glimmer/README.md, the pack's name/size/sha256 on every host, the 3-file Q8_0 pack on mangonel only,
the gate's hold and refuse sides on synthetic unfilled()/partly() catalogs, mangonel's entry building 6 GGUFs
from two repos at 53.86 GB with per-file sources, the notice's two lines, the license install's idempotence
and partial source); no existing test was changed, so nothing went from answered to refused and no assertion
was weakened. **Paths / secrets:** no absolute path outside the repo in the new code (the catalog is read via
`__file__`, setup.py:30); the only digests are the published sha256s. **Commit hygiene:** 8 plain messages,
0 attribution lines; BLOCKED.md dropped (06a37f4ee) and absent at HEAD; the base e1bc2ca97 (the gl1-4 tip) is
an ancestor of HEAD, as the plan's base note requires.

**Observations (no action required for merge):**

1. `install_licenses()` creates `model_dir` before checking whether `src` holds any license file
   (tools/glimmer/setup.py:188) - an empty dir results when the source has neither; harmless and idempotent,
   and the contract ("a source missing a file installs what it has") is documented and tested
   (tools/test_setup_glimmer.py:288-290).
2. mangonel's `entry()` totals **both** packs (the Meta Q4_K default + the ggml-org Q8_0 option: 6 GGUFs,
   53.86 GB, tools/glimmer/setup.py:248). Whether the download takes both or offers them as alternatives is
   the wiring's call when the family is registered with GL1.1 - the plan says "offered", the catalog offers
   both, and the coder flags the question openly (REPORT-gl1-6-setup.md:174-176). The manager should settle it
   at registration.
3. paul's `ram_gb: 32` (tools/glimmer/models.json:74) matches the house's HARDWARE "Tesla P40" row
   (families/qwen4.py:91); PLAN-glimmer §6's "~18 GiB RAM ours" is Saguaro's share, not the machine's total -
   consistent, noted so the manager sees it was checked.

**HIP / CUDA build:** the HIP syntax check as the task names it was run here - `python3 tools/hip_syntax_check.py
--rocm /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`
(TMPDIR under scratch/, compile-only, no GPU/engine/nvidia-smi): **91 of 91 clean for gfx1201, rc 0** - the
report's baseline (REPORT-gl1-6-setup.md:146-148) reproduced; as expected, since the diff adds no HIP/CUDA
source (only .md / .json / .py). The CUDA build: the plan names none and the diff adds no CUDA source, so
there is nothing to build (the task's nvcc note applies when a plan names a build step); no BLOCKED.md is
warranted - nothing required is blocked.

**GPU tests owed:** this job runs nothing on a card and owes none (Python only). The family's card-side checks
are listed for the manager in REPORT-gl1-6-setup.md:152-163 (the registration + setup wiring with GL1.1, G3's
per-host defaults, GL1.7's card harness rows); none belongs to this job.

## Plan conformance

| # | Item (source) | Status |
|---|---|---|
| 1 | Base on saguaro/q1-gl1-4-server-family; the setup side needs only the family's registered name (plan, base note) | done - branch on e1bc2ca97 (gl1-4 tip, ancestor verified); FAMILY = "glimmer" (setup.py:32), no engine needed |
| 2 | Meta INT4 Q4_K + its dflash Q4_K + mmproj = the default on every host (Q5) | done - models.json:16-38; default_pack() setup.py:71-75; test_the_default_pack_is_the_q5_default; commits 145466314, 888a92d72 |
| 3 | ggml-org / unsloth files importable as published (sha256 + HF revision pinned, never re-quantized, no Saguaro-made quants) (Q5) | done - models.json:93-233 (34 files); others()/importable() setup.py:78-113; the tests pin the [size, sha256] shape and walk for any recipe key |
| 4 | ggml-org Q8_0 offered on mangonel only (Q5) | done - models.json:52-56 (the whole 3-file pack); test_the_q8_0_option_is_offered_on_mangonel_only_q5 |
| 5 | Glimmer stays an EXTRA model, never the default (Q17) | done - never_default (models.json:15); about() setup.py:214-222; tests assert both |
| 6 | Fit via the existing `--plan` path | done - ENGINE planner True (setup.py:34, the qwen4/qfn convention); fit() setup.py:201-211; saguaro.py setup_plan_check (4786) asks the engine at wiring; the catalog's figures are the plan's §6 pre-engine ones, labelled as such |
| 7 | Download sizes and free-disk check as the other models | done - download_gb() setup.py:158-161; entry() setup.py:225-249 (the offer_download shape, per-file sources); saguaro.py:5802's disk check unchanged |
| 8 | LICENSE (Apache-2.0) + USAGE_POLICY.md installed next to the model; a two-line notice at download (Q16) | done - models.json:7-14; notice()/license_files()/install_licenses() setup.py:171-198; tests cover the two lines, idempotence and the partial source |
| 9 | Tests: the catalog entries, the per-host offer (mangonel / mortar 16 GB / Paul P40 / Mac), the notice, sha pinning | done - tools/test_setup_glimmer.py, 23 tests; reviewer re-ran: Ran 23, OK |
| 10 | No downloads, no card time | done - no download path exercised; CPU only; no GPU use anywhere in the diff |
| 11 | Commits on the local branch (the manager pushes); plain messages, no attribution lines | done - 8 commits, 0 attribution lines; not pushed (the manager's job, per REVIEW-BRIEF) |
| 12 | MANAGER NOTE (binding): fill the catalog from ref/hf-pins-20261220.txt only; carry on | done - reviewer cross-checked all 37 pins byte-exact against that file; BLOCKED.md dropped (06a37f4ee), the fill in 888a92d72 |
| 13 | ref/PLAN-glimmer.md §7 GL1.6's "per-host defaults from G3" | out of this plan's scope - PLAN-gl1-6-setup.md names no card time and no G3 item; G3 follows GL1's card batch (the report lists it for the manager, REPORT-gl1-6-setup.md:160-161); the catalog carries the plan's §6 figures labelled pre-engine |

Rules checked: none touched - the diff adds only tools/glimmer's catalog + setup module + the test module (no
runtime / server / protocol / wire / config surface; plans/arch-next/SPEC-saguaro.md is not present in this
worktree).

## Verdict

MERGE. Every binding item of PLAN-gl1-6-setup.md and its MANAGER NOTE is done and verified (the pins
byte-exact against the manager's file, the tests re-run green, the house shapes confirmed against saguaro.py
and families/). The observations above are for the manager's awareness at registration time (observation 2
especially: mangonel's two packs - alternatives or both), not gates on this branch. Pushing is the manager's
job; the branch's commits satisfy the plan's push step.