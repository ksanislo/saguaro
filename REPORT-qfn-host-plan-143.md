# REPORT-qfn-host-plan-143 — the way of the Qwen engine onto the shared model host

Plan: `PLAN-qfn-host-plan-143.md` (5 steps + design doc + first five unit
briefs). Role: coder. Base: `saguaro/q1-merge-142b` (`d4bdf7d066`). **No code
change: a plan.** CPU only; no GPU run, no engine, no `nvidia-smi` load.

## The short version

Qwen (`engines/qfn`, family `qfn`/`qwen4exp`) is declared but not hosted:
`models/qfn/qfn_model.cpp:40-71` refuses `bind()`/`prefill()`/`decode()`
because the load and run loop still live in `engines/qfn/src/program/generate.cpp`
(30,814 lines, one `main()` at :1868). The design doc maps every part of
`generate.cpp` to its host owner, lists the eight feature gaps (RAM/SSD
experts, prefill pipe, two-stage split, drafting/Turbo, saves, pictures, 1M,
batch/give-way/Metal/HIP/metrics — plus the finding that QFN has **no tensor
parallel** to port), and sequences the work as eight one-agent-job units
(≤ ~2,000 moved lines each, move-only vs change-only, today's
`serve/qfn_engine.py` path the default until the last unit). First goal:
Qwen4 on one card, all in VRAM, greedy-identical to today's engine (Unit 1).

## What changed (files, commits)

- `docs/design/QFN-ON-HOST.md` (new, 232 lines) — steps 1-2: inventory table
  (function/area, line range, who does it afterwards) and the feature-by-
  feature gap table; steps 3-5: unit order (8 units, parallelism, rules),
  first goal, risks worst-first (8 risks, each with an early sign).
- `docs/design/qfn-host-units/unit-1-one-card-greedy.md` (82 lines),
  `unit-2-prefill-pipe.md` (54), `unit-3-ram-ssd-giveway.md` (58),
  `unit-4-drafting-turbo.md` (56), `unit-5-multi-card-batch.md` (56) — ready-
  to-use briefs: goal, what moves/changes, explicit non-goals, CPU proof,
  card test owed, files, commit rule.
- This report.

Commits: `82d36461c2` (steps 1-2), `4fcf8b2abb` (steps 3-5),
`58f6327030` (five unit briefs), this report committed after. Named-path
`git add` only; no attribution lines; nothing pushed.

## Tests run and their results

None — the plan names no code change and no test module to run, and this job
wrote no code. Verification was by reading the tree as it is today (line
numbers re-checked against HEAD, not carried from old papers) and by the
housekeeping checks above (`git diff --stat`: 6 files, +538, docs only;
working tree clean). The ref/ reports consulted: `REPORT-p4-qfn-host-api.md`,
`REPORT-p4-qfn-model-1.md`, `REPORT-qfn-mu6b-2.md`,
`REPORT-qfn-mu8-one-cmake.md`, `RULES.md`.

## GPU / card tests left to the manager (none run here)

Every unit's brief lists its card gates; the standing list, in order:

1. **Units 1a-1e** (after 1e): G1 greedy-identical vs `LegacyDriver` (short
   prompts only, one card, all VRAM — no prefill pipe yet; 32K/120K are
   Unit 2's G1); G4 save→restart→restore (hard gate); G3 one-chat decode
   band on 1x P40 (sm_61) and 1x RX 9070 XT (gfx1201/HIP).
2. **Unit 2**: G1 long prompts; read-beside decode band (one chat, two chats,
   prompt reads); keep-read resume.
3. **Unit 3**: resident mode on 9070 XT and P40 (greedy-identical, band, hit
   rate); foreign-pressure give-way; cold SSD expert fetch.
4. **Unit 4**: G1 with MTP on; G3 with `--batch-mtp` off/on; Turbo KL check;
   dmtp single-conversation.
5. **Unit 5**: G1/G3 on 2x and 4x T4 (P2P pairs only); batch beside read;
   park/restore under batch.
6. **Unit 6** (brief not written — the plan asked for the first five): picture
   request G1; 120K/262K/1M greedy-identical.
7. **Unit 7**: Mac round — G1/G4/G3 + residency/wired-memory, as written in
   `ref/REPORT-qfn-mu6b-2.md`, then seam deletions in own commits.
8. **Unit 8**: full soak G1/G4/G3/GM/GS on all four RULES targets, then the
   default switch.

## Open questions

1. **Units 6-8 briefs** were not requested (first five only). Write them
   before those units start; Unit 6 (pictures + 1M) and Unit 7 (Metal) are
   already sketched in `QFN-ON-HOST.md` §3.
2. **`qfn_spec.hpp` weights are unsized (0 bytes) and no placement is
   reported** — Unit 1 sizes weights at bind; Unit 5 prices placement from
   `split_search`. If bind-time sizing cannot cover the host plan's
   `must`+cache booking, the plan shape needs revisiting before Unit 1's
   card test.
3. **`mtp_kv` `blocks = 1`** (settled in `ref/REPORT-qfn-mu6b-2.md`) must be
   re-checked against the CUDA session layout in Unit 1 before G4.
4. **Tensor parallel**: QFN has none. If Unit 5's card test shows
   layer-split + CPU lane losing to a TP baseline, a new TP unit is needed —
   a decision for the manager with the card numbers in hand.
