# Review — qfn-host-plan-143 (re-review at the fix HEAD)

VERDICT: MERGE-WITH-NITS

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is not present in this worktree, verified by path; D-069 checked by reading every changed doc: card product names — T4, P40, RX 9070 XT, gfx1201, sm_61, sm_75 — appear only as RULES.md test targets and hardware facts in card-test lists, never as a decision criterion).

Re-review of `git diff d4bdf7d066b56dbd9b8c38fdcde7396418ec57a2..HEAD` at `04dbd3c986` (15 commits: the plan's five steps, the report, the prior FIX-FIRST review, the six fixes `0201ddc526`..`12c6a95698`, and the fix report `04dbd3c986`). The prior review (FIX-FIRST, F1-F6) is carried in git at `f304105be1`; this review verifies each fix and re-runs every check at HEAD. Docs-only diff: `docs/design/QFN-ON-HOST.md`, the five `docs/design/qfn-host-units/*.md`, `REPORT-qfn-host-plan-143.md`, `FIX-REPORT.md`, `REVIEW-RESULT.md`. No source file, no `compile_commands.json`, no build file, no generated file (`serve/qfn_engine.py` untouched): **CUDA build and HIP syntax check not applicable** — the branch changes no CUDA/HIP file, so there is nothing to compile; stated per the standing rule. No test module is named by the plan (a planning job wrote no code), so none run; no GPU test binary, no engine, no `nvidia-smi` load.

## Prior findings — all six verified fixed

- **F1 (High) — fixed (`0201ddc526`).** Unit 1 split into 1a-1e, Unit 5 into 5a-5e, each sub-unit ≤ ~2,000 moved lines with a span table (`docs/design/qfn-host-units/unit-1-one-card-greedy.md:27-33`, `unit-5-multi-card-batch.md:17-23`); the §3 table row and the inventory rows were updated to name the sub-units (`docs/design/QFN-ON-HOST.md:46-69,147,151`); both briefs carry the "split further before starting, and name the new split here" clause (`unit-1:41-42`, `unit-5:26-28`). I re-verified every span boundary against the tree: `main()` at `generate.cpp:1868` (30,814 lines), P8 serve banner at :9134 (the 1a-1e/serve boundary), split search :4951, session carve :5179, CPU pool :6478, R4 slot storage :7210, fill :7912, hit path :8426, graphs :8549, BSlot slots :14929, elastic give :15288, grow-path :17091, pregrow :17276, pipelined groups :17967, `SAGUARO_SLOT_ADMIT` :19802 — all named lines are the cited constructs. Arithmetic: 1a ~1,832, 1b ~1,479, 1c ~1,299, 1d ~1,422, 1e ~1,234; 5a ~228, 5b ~1,071, 5c ~1,091, 5d ~876, 5e ~1,835 — all under 2,000.
- **F2 (High) — fixed (`904d7be56b`).** Unit 1's G1 is now short-prompt only, consistently in three places: §4 (`QFN-ON-HOST.md:163-172` — "32K and 120K prompts are Unit 2's G1"), the Unit 1 brief (`unit-1-one-card-greedy.md:77-80` — "32K/120K are not Unit 1 gates — they are Unit 2's G1"), and the report's manager list (`REPORT-qfn-host-plan-143.md:52-54`). Unit 2's brief owns the long-prompt G1 (`unit-2-prefill-pipe.md:41-42`). The contradiction is gone; the first goal is testable as specified.
- **F3 (Medium) — fixed (`91fd651a5a`).** §4 now says Units 2 and 3 are parallel-safe, each depending only on Unit 1e, "Unit 3 does not wait on Unit 2" (`QFN-ON-HOST.md:174-176`), agreeing with the §3 table's parallel-safe column (`:148-149`) and both briefs (`unit-2:4-5`, `unit-3:4-5`).
- **F4 (Low) — fixed (`9bc97df8ff`).** `QFN-ON-HOST.md:65` and `unit-3-ram-ssd-giveway.md:25` now cite `model.hpp:529-530`. Verified: `give_way` at `include/saguaro/model/model.hpp:529`, `take_back` at :530.
- **F5 (Low) — fixed in `QFN-ON-HOST.md` (`26c0b9a50d`), one instance remains — see N1.** `QFN-ON-HOST.md:58` now reads "`StepOut`'s logits window and `DraftOut::q_window`" and `:100` cites `DraftOut::q_window` at `model.hpp:355-360`. Verified: `struct DraftOut` at :355, its `q_window` member at :360, `struct StepOut` at :332 (no `q_window` of its own).
- **F6 (Low) — fixed (`18ceab5068`, `12c6a95698`).** `REPORT-qfn-host-plan-143.md:34-36` names its own commit `e43105a84a`; the stale line counts are gone.

## Plan conformance

| Plan item | Status |
|---|---|
| 1. Read the tree as it is today; table of function, lines, who does it afterwards | done — `docs/design/QFN-ON-HOST.md:19-69` (`82d36461c2`; rows re-pointed at sub-units by `0201ddc526`). Line numbers re-verified at HEAD (see F1 above and the citation checks below) |
| 2. Feature-by-feature host gaps; nothing lost or slower | done — `QFN-ON-HOST.md:85-122` (`82d36461c2`); the tensor-parallel finding (QFN has none to port) is stated as a gap, not a port (`:99`, `:156-159`) |
| 3. Order of work as one-agent-job units, ≤ ~2,000 moved lines each, builds/passes alone, today's path default until the last, move/change separated, parallel-safe named | done — `QFN-ON-HOST.md:124-159` (`4fcf8b2abb`; split into 1a-1e / 5a-5e by `0201ddc526`). Each unit names files, CPU proof, card test owed; the parallel-safe column and §4 name what runs at once. See O2 on 1e's move/change boundary |
| 4. First goal: Qwen4 on ONE card, all in VRAM, greedy-identical | done — `QFN-ON-HOST.md:161-185` (`4fcf8b2abb`; made testable by `904d7be56b`): Units 1a-1e, short-prompt G1, G4 hard gate, LegacyDriver untouched |
| 5. Risks, worst first, with early signs | done — `QFN-ON-HOST.md:187-235`, 8 risks each with an early sign and a mitigation (`4fcf8b2abb`) |
| Design doc `docs/design/QFN-ON-HOST.md` | done (235 lines) |
| Ready-to-use briefs of the first five units in `docs/design/qfn-host-units/` | done — 5 files (`58f6327030`; updated by `0201ddc526`, `904d7be56b`), each with goal, split where needed, non-goals, CPU proof, card test owed, files, commit rule |
| `REPORT-qfn-host-plan-143.md` (the short version) | done (`e43105a84a`; updated by `18ceab5068`, `12c6a95698`, `904d7be56b`) |
| Fix report for the prior FIX-FIRST | done — `FIX-REPORT.md` (`04dbd3c986`), all six findings fixed; I verified every claimed fix against the tree, not the report |

Citation spot-checks at HEAD (all match the docs): `qfn_model.cpp:40-71` refuses `bind`/`prefill`/`decode` by name; `qfn_model.hpp:8-9` cites "~31K lines"; `qfn_spec.hpp` — `kTrainedContext = 262144` at :56, caps at :251-259 (`read_beside`..`turbo = {drop, skip}`), `mtp.blocks = 1` in `state_parts`, weights unsized; `glm_model.cpp` bind :2805 / prefill :2814 / decode :2842 with the Status-check pattern at :2842-2850, `read_begin` :2824 / `read_finish` :2834 (Unit 2's cited range :2814-2840 covers them); `nc_model.cpp` :246/:2447/:2565; `host_plan.hpp:434` give_way/take_back seat; `generate.cpp` — dflash2 refused for Qwen4 :2765-2770, dmtp single-conversation :3233, `--vision` :685, `--draft` parse :2313, INFO line :6126, resident RAM :9490, conversation cache :11389, adaptive tier :13579, foreign pressure :16107, YaRN elastic :17875, checkpoint start :25303; file sizes prefill.cpp 7,179 / verify.cpp 6,437 / mtp.cpp 3,032 / expert_source.cpp 7,524 / metal window.cpp 4,629 / conversation_file.cpp 1,726 / session_dir.cpp 1,737 — every one exact. `host_main.cpp:1005` carries `decode_share`.

## Findings

### Low

- **N1 — the F5 naming error survives in the Unit 4 brief.** `docs/design/qfn-host-units/unit-4-drafting-turbo.md:11-12` says the host verifies drafts "through `StepOut.q_window` (`include/saguaro/model/model.hpp:351-360`)". `q_window` is `DraftOut`'s member (`model.hpp:355-360`); `StepOut` (:332) holds only `logits`. This is exactly the error F5 fixed in `QFN-ON-HOST.md:100` (`26c0b9a50d` touched that file only), left behind in the brief Unit 4's coder will follow. Fix the name and the range (`DraftOut::q_window`, `:355-360`) — a one-line doc edit, not a merge blocker.

## Observations (not findings)

- **O1 — "No `tp_` anywhere" is loosely worded** (`QFN-ON-HOST.md:99`). Word-boundary `\btp_` count in `generate.cpp` is 0 (re-verified), so the substance — QFN has no tensor parallel to port — is right; the 198 substring hits are `mtp_` names. Carried from the prior review as a wording note; no action required.
- **O2 — Unit 1e moves and changes in one sub-unit.** The plan's rule is "moving code and changing code never in the same unit" (`PLAN-qfn-host-plan-143.md:6`); sub-unit 1e moves expert fill/hit and graph capture (~1,234 lines) *and* fills in `bind()`/`decode()` plus closes `CudaStep`'s seat methods (`unit-1-one-card-greedy.md:33,44-53`). The design's own rule gloss (`QFN-ON-HOST.md:130-133`) separates *extraction units* (verbatim) from *behaviour units* (one change, behind a switch, OFF until measured, one load log line), and the brief honours that structure: 1a-1d are extraction-only, 1e's behaviour is switch-gated and G4-hard-gated. I read the rule as satisfied in substance — the prior review saw the same structure and flagged only sizing — but the Unit 1 coder should keep 1e's moved blocks verbatim (the P4 `--check` pattern) so the extraction half stays checkable, and split 1e further if the behaviour work does not stay confined to the seam.

## Checks required by the brief, and their results

- **Correctness:** docs-only; every line-number and file-size citation above re-verified at HEAD, none wrong except N1's struct name.
- **Feature-OFF behaviour unchanged:** no code in the diff; the plan keeps `serve/qfn_engine.py` + `saguaro-qfn --serve` the default until Unit 8 (`QFN-ON-HOST.md:137-139,182-185`). Byte-identical paths are a future-unit obligation, each brief repeating it.
- **Locks / threads / stdout interleaving:** not applicable — no code.
- **Generated file:** `serve/qfn_engine.py` not in the diff (empty).
- **Tests that exercise the change:** the plan names no test module and the branch changes no code; the unit briefs name the CPU proofs each future unit owes (`ctest -R 'qfn|...'`, `check_non_linux`).
- **Out-of-repo paths / secrets:** grep over all changed docs found none (the only `/opt`-shaped hits are `strata/config/options.hpp` false positives).
- **Weakened tests:** none — no test file in the diff.
- **Push:** not done, not required — the manager's job; the branch's commits on the local branch satisfy the plan's finish step.

## GPU / card tests left to the manager

None run here (docs-only, CPU-only job; no CUDA/HIP file changed, so no build or syntax check was due). The manager's standing list is `REPORT-qfn-host-plan-143.md:48-69`, as updated by the fixes: Units 1a-1e owe G1 (short prompts only) + G4 + G3 after 1e; Unit 2 owes the long-prompt G1 and the read-beside band; Unit 3 owes resident-mode greedy/band/hit-rate, foreign-pressure give-way and cold-SSD fetch; Unit 4 owes MTP G1/G3, Turbo KL and dmtp; Unit 5 owes G1/G3 on 2x/4x T4 (P2P pairs) after 5e, batch-beside-read and park/restore under batch; Units 6-8 owe their brief-listed gates (briefs for 6-8 to be written before those units start, per the report's open question 1).

## Blockers

None. No `BLOCKED.md` needed: every check in this review was reachable inside the worktree, the branch changes no code (no CUDA/HIP build or syntax check due), and the one open item (N1) is a one-line doc nit the coder can fix without any manager decision.