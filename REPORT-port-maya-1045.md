# REPORT-port-maya-1045 — the DS4 RAM store's size classes (upstream PR #1045), ported

PORT TASK, per PLAN-port-maya-1045.md: the plan's item is top-10 item 7 (#1045) of
REPORT-up-maya-1207 (the 12-07 intake survey), and the plan makes it CONDITIONAL —
"conditional on whether our DS4 runs --ssd-cache (answer Q3 first)". Q3 is answered first below
(§1); the condition is MET, so the port proceeded. No GPU run, no engine run, no nvidia-smi, no
CUDA/HIP binary: everything here ran CPU-only at nice -n 19 inside the worktree.

## 1. The applicability gate — Q3, answered first (the plan's rule)

**Q3: do our DS4 deployments run `--ssd-cache`?  YES — on the RX 9070 XT (AMD), as a shipped
default, not a user opt-in.** The evidence, all in this tree:

- `saguaro.py:8719-8723` — the DeepSeek GGUF setup writes `--ssd-cache auto` into the config on
  AMD under Linux (`hip and not WIN and quant not in DS4_EXL3 and "--ssd-cache" not in args[:-1]`),
  unless the args already carry it. The comment beside it: "RX 9070 XT + 91 GB, GSQ-RCO IQ2_XS:
  decode 4.4 -> 11.1 tok/s, the same prompt speed".
- `docs/DIVERGENCE.md:231-235` — the same divergence, documented: "`--ssd-cache auto` on AMD GGUF
  configs (upstream default off): the setup writes it on AMD under Linux for every DeepSeek quant
  but the EXL3 ones … Gain: decode 4.4 -> 11.1-13.2 tok/s on the 9070 XT".
- `docs/BENCHMARKS.md:43` — the measured DS4 row ran with it: "DeepSeek-V4.1-Flash-1017 GSQ-RCO
  IQ2_XS, 64K context, --ssd-cache auto | 14.6 tokens/s".
- `docs/AMD_SAGUARO.md:327`, `docs/SETTINGS.md:1168` — the same story user-facing.
- `tools/card_tests/amd_ds4mm3_rerun.sh:5,25` — the AMD re-measurement runs with the setup's
  `--ssd-cache auto`; `tools/test_setup_ds4.py:446-452` pins the behaviour (the store value kept
  when the user's own args carry `--ssd-cache`, absent otherwise).

On NVIDIA (the 4x T4 boxes) the setup does NOT write it, and whether a deployment passes it by hand
is a deployment fact the repo cannot answer (`configs/` holds three examples — Hy4-Flash and two
Inkling — no DeepSeek; the survey itself notes "repo configs are deployment-generated"). The survey's
own fit column for #1045 says "DS4 --ssd-cache **iff our deployments use it** (Q3); 4x T4 (256 GB)
and 9070 XT (96 GB) both stream", and its §8 manager batch lists "DS4 store size classes if ssd-cache
is on (#1045)" under the 4x T4 row. The condition is met by the AMD class alone — a machine that
ships and runs the store automatically is exactly the machine the +24% capacity is for ("if yes,
this is arguably #3", the survey's note 7) — so per the plan ("If the report marks it … conditional,
answer that first in a REPORT and stop if it does not apply") the answer is yes and the port stands.
The T4/P40 rows are graded "if ssd-cache is on" in the manager's list (§5).

**Source recovery.** The plan cites `/data/llm/saguaro-q1-up-maya-1207/REPORT-up-maya-1207.md` and
`/data/llm/ref/` — off-limits under the run brief (never read, listed or written). The source report
was recovered from this repo's own git history: `git show f39bb5dcd:REPORT-up-maya-1207.md` (the
last of its six revisions, before the task's report files were dropped at 6138a04be) into
`scratch/port-maya-1045/REPORT-up-maya-1207.md`. The PR itself was already local:
`refs/remotes/origin/pr/1045` = `23500accb` (mw00/project-maya), five commits — e16356e52 (the
reconstruction), a5393d572 (a test), a44601d73 (a merge of upstream/main **at 56b5216ab = v1.1.67**,
whose `ds4_store.hpp`/`ds4_store_test.cpp` are byte-identical to the branch's v1.1.64 base — verified,
so the merge brought the PR's files nothing new), 80c4aa7c7 (review fixes), 23500accb (the cap for
the kept room) — and `git diff 56b5216ab..origin/pr/1045` over the five files is therefore exactly
the PR's work (the merge-base of origin/main and the PR head is 56b5216ab). No network operation of
any kind was used.

## 2. What changed — three named-path commits on `saguaro/q1-port-maya-1045` (base ec20e9978, saguaro/dev)

**cf740931d — step 1, the engine side (4 files, +1043/-155).** One commit, because the store's API
change breaks every caller (the old test calls the removed vector `slot_layout` overload; the model
too): splitting would leave the tree uncompilable between commits, and the PR's own first commit
moves them together.

- `src/ds4/ds4_store.hpp` (+233/-104) — a slot is its layer's own size now (`slot_layout` per Geo:
  each region the matrix's aligned-read span at any lead, whole pages — "a layer's slot follows its
  matrices' sizes, not where they sit in the files"); layers of one size share a **Class** — its own
  free list, its own lru/lfu order, its own chunks — and the budget counts every class's chunk bytes,
  so the same RAM holds more experts than slots of the largest size would (upstream: +24%, 11,700 vs
  9,430 in 114 GB). A class keeps the share of the budget it took (at load: by the preload's order)
  until a give-back moves it; while a class holds no slots, the room for its first chunk stays kept
  for it (`floor_` = min(chunk_slots, budget/one-slot-of-every-class), `kept_for`: at most its hold)
  — in the budget and in the RAM the others grow into — and that chunk needs only halfway from
  `floor` to `grow_room` free beside it (`ram_need`), so a class that asks late, or whose chunks were
  given back, still gets slots and not one given back again at once. `Slot.gen` + `Hold.gen`: a
  slot's release/next check the generation, not (layer, e) — the old match could decrement a NEW
  hold's pin when a slot was dropped and refilled for the same expert (the PR's a5393d572 test).
  `preload` takes `leave` in budget bytes and passes a full class over (a later one's may have room);
  new API: `by_count` (the preload's tail: lowest count first, equal counts across the layers in
  turn — without it the first layers' slot sizes would take the budget's tail), `slot_bytes(layer)`,
  `classes()`, `held_bytes()`; `Geo.n_hold` (a class has no more slots than its layers' sum — the
  CPU lane's, where the VRAM's never come in). The victim search, the shrink (now byte-driven, any
  class's newest chunk first), the per-class `watch()` grow gates: all per the PR.
- `src/ds4/ds4_model.cu` (+44/-20, `init_store`) — hand-ported onto our diverged copy: `spare` read
  before the layer loop; per-layer `sb = slot_layout(gl)` with smin/smax for the log; `cap` at each
  expert's own size (`spare ? l.n_exp : in` per layer); without SPARE, `none_in` keeps the first-chunk
  room of a slot size none of whose experts the lane reads at load, **on top of** the lane's experts
  (23500accb); the start line now "…%.1f GB, each expert at its own size (slots of %.2f to %.2f MB…)";
  the preload list through `by_count` (VRAM's least-counted first, then the unseen, equal counts
  across the layers in turn), `hot_in` counted by what preload actually held (a full class is passed
  over: a later one may come in), the load line "X GB of its Y GB" + the per-size shares line.
- `tests/ds4_store_test.cpp` (+764/-29) — the PR's 31 new host-only checks: sizes, capacity,
  per-class eviction (lru AND lfu), shrink, landing, `slot_follows_bytes`, floor, preload_sizes,
  class_cap, cancel_kinds, the guess/demand fail/evicted/shrunk class families, floor_hold/regiven,
  ram_room, by_count, hold/release_refilled (the gen fix), the asked_guess family,
  preload_evict_class, put_no_slot/put_evicted_class.
- `CMakeLists.txt` (+2/-2) — the test's comment: ~1 → ~2 MB, "slots of each layer's own size" named.

**74b979c6b — step 2, the docs (docs/SETTINGS.md, +15/-5).** The PR's text with the SAGUARO_ names:
the new slot-size bullet (9.12-11.34 MB experts on the 2.25 bpw set; the size counts those bytes),
the policy bullet's "among the experts of the same slot size" + the class-share/first-chunk-kept rule
(6 GB = halfway from FLOOR to GROW), the preload bullet's unseen-after-VRAM order, the log sentence
(GB + slot sizes + per-size shares), the `--ssd-cache` row's "each expert counted at its own size"
and the GROW row's halfway rule.

**dd74868f6 — step 3, the manager's card script** (`scratch/port-maya-1045/run.sh`, +371, added with
-f past the gitignored scratch/, the house way): modes `ab BIN_OLD BIN_ON CONFIG` (the A/B for a port
with no switch of its own: two builds, same prompt, `--ssd-cache` on both — exactness = the greedy
tokens identical rep for rep, exit 2 with the first differing position otherwise; speed = the old-vs-
new prompt/decode tok/s beside the load lines' experts-held figure, graded POS/NEU/NEG), `host BUILD`
(the repo's own ctest ds4_store_test gate, listing pre-check first — ctest exits 0 when it finds no
tests), `build` (cmake + maya-ds4 AND ds4_store_test into a NEW dir, BACKEND/ARCH/JOBS), `dry`. The
config JSON is read-only; `--pack --ids --ssd-cache --n --parallel --serve` dropped (the script
supplies its own); every run carries `SAGUARO_DS4_SLOT_KEEP=0` and `--profile-readonly` so a run
persists nothing outside OUT.

**Fidelity, verified.** The store header and the test file are byte-identical to the PR's HEAD but
for the house rename layer (namespace `maya::ds4` — 2 and 7 lines; the "saguaro ds4:" log prefix —
one pre-existing line the patch does not touch): `git show origin/pr/1045:<file> | diff -` shows
exactly those lines. `ds4_model.cu`'s whole `init_store` was diffed against the PR's HEAD: the only
seven differing lines are ours already (the `mx_e_off`/`n_exp` layer filter — "the store takes a
layer's experts as a run a role", SAGUARO_DS4_RAM_TIER, saguaro_env, the saguaro log prefix ×4). The
diffstats match the PR's own per-file stats (store 337, model 64, tests 793, CMake 4).

**No new switch — the plan's rule, applied.** The numerics do not change: the store is a pure cache,
the same bytes computed the same way (docs/SETTINGS.md's own line "It changes no arithmetic"; the
survey grades it "Exact? yes … answers unchanged"; the 11-24 triage's exact column says yes). So per
the plan ("else ON only if bit-identical (prove with the repo's exact tests)") it is ON as upstream
ships it, behind the existing `--ssd-cache` (default off; the setup writes auto on AMD) — and the
repo's exact test (tests/ds4_store_test.cpp, the PR's extended version) was run and passes (§3); the
on-card same-tokens A/B is the manager's (§5). No NOTICE.md change: main-tree Project Maya MIT code,
and NOTICE.md:3-8 already credits Project Maya/Strata with their unchanged LICENSE — the house
precedent for upstream ports (fe7a30174, 92af4d4d3) touched no NOTICE.

## 3. Tests run and their results (all CPU-only, nice -n 19, one at a time)

The plan names no test module; these are the repo's own gates for the files changed — the sibling
port tasks ran exactly these kinds (the survey's §8 even lists "#1045's store layout tests" under
CPU-only).

1. **ds4_store_test — the repo's exact test for the store** (the plan: "prove with the repo's exact
   tests"): built fresh into `scratch/port-maya-1045/build` with the test header's own build line
   plus warnings — `g++ -std=c++17 -O2 -Wall -Wextra -pthread -I src/ds4` — **zero warnings**;
   run: **ALL OK, rc 0** — the 12 pre-existing + 31 new checks, O_DIRECT opened on this file system
   (the refused-direct-read fallback path exercised too: "unbuffered reads of file 0/1 fail - it is
   read through the page cache"), the fake model's ~2 MB of files written and removed by the test.
   Re-run at HEAD after all three commits: **ALL OK, rc 0**.
2. **Stub-TU syntax check of the ds4_model.cu changes** (no nvcc/hipcc on this box — the first real
   CUDA/HIP compile is the manager's): the three edited regions sed-extracted verbatim into
   `scratch/port-maya-1045/model-stub.cpp`, compiled against the REAL ds4_store.hpp with the
   tree-specific symbols stubbed (Layer/G/mx_part_bytes/file_read/now_ms/store_request/store_env):
   `g++ -std=c++17 -fsyntax-only -Wall -Wextra` — **rc 0, zero warnings**.
3. **tools/saguaro/rename_upstream.py --check** (the intake gate): green on the four changed files
   AND tree-wide ("CHECK OK: the rename layer is applied") — the port keeps our rename layer.
4. **tools/test_settings_doc.py**: **5 OK** (the docs gate — every SAGUARO_* setting serve/ and
   saguaro.py read is still on SETTINGS.md; no name dropped or renamed; the sibling port ran it for
   its SETTINGS.md change).
5. **run.sh, off-card** (the card halves were never run — they load a model on a card): `bash -n`
   clean; the dry runs print the 4 expected engine commands (2 reps × 2 arms, alternating), the 2
   ctest commands and the cmake pair, with a synthetic config, and write nothing; the config-arg
   filter (the dropped list, the pack resolved against INSTALL/the config's cwd, the config's "env"
   NOT applied), the PROMPT_FILE `@file` form, and the error paths (missing config; missing/both/
   neither prompt; MAXNEW/REPEATS/SSD_CACHE/BACKEND validation; missing build dir; unknown mode;
   usage) exercised; the ab verdict's two branches end to end with fake engines — identical tokens:
   rc 0, "EXACTNESS: … bit-identical", the per-run tok/s lines printed; differing tokens: rc 2,
   "first differing token: position 4 (old 13, new 99); 1 of 8 / 8 differ", "EXACTNESS: FAILED";
   the host gate green against a throwaway cmake project registering ds4_store_test (1/1 passed) and
   dying on a build dir without it (the ctest-exits-0 trap) and on a missing dir.

Not run, and why: the plan names no other module; the setup tests (test_setup_ds4.py) pin behaviour
this port does not touch (saguaro.py unchanged); test_repeatable_switches.py scans engines/qfn only
(the sibling port found the same).

## 4. What was NOT ported, and why

Nothing of the PR's: all five commits' changes to the five files are in (the diff is against the
PR's HEAD 23500accb, so 80c4aa7c7's review fixes and 23500accb's cap-for-kept-room are folded in —
the PR's history is four commits + a merge, and the plan says port what the PR does). The PR touches
no serve/ side and no setup side (the store's switch is the existing `--ssd-cache`; saguaro.py's
writing of it on AMD is unchanged — `keep_args` already carries `--ssd-cache`/`--ssd-policy`).
The two older store PRs (#897/#963) stay superseded (the 11-24 triage's rule, the survey's note 7).

## 5. The manager's GPU list, per host class (the plan's 12-07 rule; nothing was run here)

- **RX 9070 XT gfx1201 (HIP): APPLIES — the production class** (the setup writes `--ssd-cache auto`;
  DIVERGENCE.md's 4.4 → 11.1-13.2 tok/s machine). `run.sh build BACKEND=hip` (the first real HIP
  compile of the changed TU), then `run.sh host BUILD` (the in-tree ctest gate), then `run.sh ab
  BIN_OLD BIN_ON CONFIG` with `SSD_CACHE=auto` on the production DeepSeek GGUF config (the 9070 XT
  row: GSQ-RCO IQ2_XS, the machine that streams) — print per class: EXACTNESS (the arms' greedy
  tokens identical = bit-identical; a difference is the port falsifying its claim, exit 2) and SPEED
  on vs off (old store vs new: decode/prompt tok/s + the load lines' experts held at the same
  budget — upstream +10% decode, +12% prompt, +24% capacity).
- **4x T4 sm_75 (CUDA): APPLIES** — the survey's §8 T4 batch lists "DS4 store size classes if
  ssd-cache is on (#1045)". `BACKEND=cuda ARCH=75`; `SSD_CACHE=auto` (the setup does not write it on
  NVIDIA — the script forces it); one T4 at a time (the survey's DS4 A/Bs are single-card).
- **P40 sm_61 (CUDA): APPLIES to a single-P40 DS4 build** (`ARCH=61`; the port adds no sm_70+
  intrinsic and no CUDA-only name — rename/check gates green). No owed survey row; run it if a P40
  DS4 config exists and the row is wanted.
- **Mac Metal: NOT APPLICABLE** — DeepSeek-V4.1-Flash has no Metal path (the store is DS4 engine
  code; src/metal serves the other engines — the sibling port's finding, unchanged here).
- Also owed on any class: the real nvcc/hipcc build of maya-ds4 (the stub TU only syntax-checked the
  changed statements; the first real compile of ds4_model.cu is the manager's).

## 6. Open questions

1. **#1045 is an OPEN PR upstream** (head 23500accb, 2026-11-18; the survey found it open at
   maya-prs-full.txt:159) — if it merges changed or rebased, re-diff against origin/main.
2. **The +24%/+10%/+12% figures are upstream's**, on upstream's hardware (114 GB rigs); our fleet's
   gain is unmeasured — the manager's ab grades it. A box whose RAM already holds every expert shows
   NEU by construction (the store holds all of them either way); the 9070 XT's 91 GB and the T4s'
   256 GB are different pressure points.
3. **Per-class eviction** means an expert of a full class cannot give way for one of another class:
   a workload mixing layer sizes could shift hit rates between classes. Upstream measured decode
   +10% net; our A/B is the check on our packs (the per-size shares line in the log shows the split).
4. **The T4/P40 deployments' `--ssd-cache` usage** is a deployment fact the repo cannot answer
   (configs/ holds three examples, none DeepSeek; deployment configs are generated elsewhere). Q3's
   "yes" is proven for the AMD class only; if a T4 deployment already passes `--ssd-cache` by hand,
   the T4 row moves from "if on" to owed — the manager knows the deployments.
5. **CHANGELOG line owed at the merge** (the house's: not at port time); the plan's target is 1.3.6
   (VERSION is 1.3.5-dev; the release process owns the bump — untouched here).
6. The PR's review-fix commit (80c4aa7c7, "margin for a size's first chunk") and the cap commit
   (23500accb) are folded in silently — noted because the PR's history is four commits + a merge and
   a reviewer diffing against the FIRST commit would see more than the port took.

## 7. Disclosures

- No GPU run, no engine run, no nvidia-smi, no CUDA/HIP binary loaded on a card; the card script's
  ab/host-build halves were never run here (dry mode and fake-engine tests only).
- `serve/qfn_engine.py` untouched (no engines/qfn change — the generated-file rule not engaged);
  `saguaro.py` untouched (the setup's `--ssd-cache` writing is unchanged); VERSION/CHANGELOG
  untouched (the release process owns them, target 1.3.6).
- The plan's cited `/data/llm/saguaro-q1-up-maya-1207/REPORT-up-maya-1207.md` and `/data/llm/ref/`
  were NOT opened (off-limits under the run brief): the source report was recovered from this repo's
  git history (`git show f39bb5dcd:REPORT-up-maya-1207.md`) into `scratch/port-maya-1045/`, and the
  PR's commits were already local (`refs/remotes/origin/pr/1045`). No network operation of any kind.
- One git-metadata touch, disclosed the way the sibling reviews disclosed theirs: `git rev-parse
  --git-common-dir` + `cat` of the shared info/exclude (what git check-ignore/add read on every
  command) to confirm the REPORT-*.md ignore and the force-add precedent before committing — no code,
  data or config outside the worktree was read, no other /data/llm folder, no /tmp, no /opt/llm.
- One `cd scratch/port-maya-1045` slip inside a test command (against the run rules' no-cd): it
  stayed inside the worktree, the command's relative paths failed harmlessly, and every check was
  re-run from the root; the shell cwd resets per invocation, nothing persisted.
- The scratch evidence (the recovered report, the three patches, the PR's model.cu extraction, the
  init_store extractions, the stub TU + the three region .inc files, the built test binary, the
  synthetic config, the fake engines, the throwaway cmake projects, the run logs) stays untracked
  under `scratch/port-maya-1045/`, except `run.sh`, committed with -f per the house way.
- This report is force-added past the shared info/exclude that names REPORT-*.md, the house way; the
  plan's "never commit REPORT/PLAN files" line yields to the run's operator instruction to write and
  commit the report — the precedence bbe979a27 and 682d53ddb recorded. PLAN-port-maya-1045.md is
  left uncommitted, per the plan and the precedent.
- Named-path commits (git add of the named files only, never `git add -A`), no Co-Authored-By /
  Claude-Session / Assisted-by lines; no sub-agents; no git stash; no pkill/pgrep -f; the worktree's
  three commits each touch only their named paths.