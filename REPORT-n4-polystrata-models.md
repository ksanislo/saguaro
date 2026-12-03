# REPORT-n4-polystrata-models.md — PolyStrata's other models (planning)

Plan: `PLAN-n4-polystrata-models.md`. PLANNING only — read code, write the roadmap; no engine code,
no GPUs, no model downloads. Base: `saguaro/q1-n4-polystrata-models` off dev @ 63c8b66cc (1.2.9-dev).
Deliverable: `ROADMAP-polystrata.md` (repo root).

## What changed

- **451e5f39a (step 0)** — the PolyStrata ground truth into `ref/polystrata/`, added with `-f` past
  the shared `ref/` exclude (the house way, like n3's `ref/gemma4` at 97b9526ae). The plan's clone
  (`/data/llm/ref/polystrata`) is off-limits from this worktree; a copy of it was seeded into this
  worktree at `ref/polystrata/` (docs/ + engine/src/poly/ only, no `.git`, no setup.py; release notes
  through 0.2.7, engine packages 0.1.52, bench-results through 2026-11-28). Committed: the whole
  `engine/src/poly/` minus its `*_test.*` files and `fattn_mma.patch` (82 files, ~58K lines: the
  shared `engine.cpp`/`engine.hpp`/`main.cpp`, the nine architecture classes, the shared kernels),
  plus `docs/{BACKENDS,MODELS,DETAILS,Q8_KV,AMD_HIP}.md`, `docs/release-notes-0.2.7.md`, the English
  `docs/models/*.md` the roadmap cites, and a provenance `ref/polystrata/README.md`. Dropped:
  bench-results (41 MB), media (20 MB), translations, history, paper, terminal-previews. Nothing
  kept was edited. (Before noticing the seeded copy I had extracted five llama.cpp arch files from our
  own history into `ref/polystrata/`; those five files were removed before the commit — no trace.)
- **507555673 (step 1)** — `ROADMAP-polystrata.md`: per model (the qwen35moe family — Tiel Coder,
  Clover, MiniCPM-V 4.7, Groot, Ornith — plus LFM2.5-24B-A2B, Flint 40B-A2.5B, Kolibri 1, Laguna):
  architecture, engine coverage, weight license, sizes per quant and fit on 1x/2x/4x T4, RX 9070 XT,
  P40, M2 Max, PolyStrata's measured speeds, port effort, parity work, and a recommended order with
  value per effort; the engine-shape question answered (adopt one-engine-many-model-files for small
  MoE inside `engines/qfn`, keep vendor binaries for the flagships, take poly files through the
  two-week Strata sweep); an upstream-gains section comparing poly's inkling2/deepseek4/glm5next with
  `src/ik2`/`src/ds4`/`src/` (GLM) and naming the shared-path takes (GDN MMA on sm_75, `--kv q8_0`,
  staged-tile MMQ, route-prior).

No file outside `ref/polystrata/` and the two root markdowns was touched. `serve/qfn_engine.py` was
not touched, so no `tools/saguaro/extract_qfn_engine.py` run is owed.

## Key findings (detail in the roadmap)

- n1's engine path is already on dev: `engines/qfn/src/qwen35/q36_engine.cu` behind the family switch
  (generate.cpp:2963-2977); n1's branch itself is still at the dev tip. So Clover / Tiel Coder /
  MiniCPM-V 4.7 / Groot / Ornith are **catalog entries once n1 lands** — exactly the plan's hope.
  Groot is confirmed setup-only (its GGUFs declare `qwen35moe`).
- PolyStrata's `strata-poly` is one binary, nine architectures, ~500-600-line arch classes on an
  11K-line shared Engine — vs our 16-26K-line per-family engines. `engines/qfn` already has the
  shape's pieces (family switch, `model_family.hpp` refusal, `strata --families`, and `src/dsv41`
  as `strata-dsv41`, OFF, "family switch … after first light").
- q36's parity debt (named in the roadmap §5): READY says only `stop` (q36_engine.cu:3667), default
  `--max-context` 32768 as int (:3724), fp16 KV only (`k_kv_f16`), no YaRN/elastic past trained, no
  session-dir persistence, no fatal trace seen; the AVX1 CPU pool exists.
- Licenses: Clover / Flint / Kolibri / Inkling 2 Apache 2.0; LFM2.5 under the LFM Open License
  (commercial only under $10 M/yr); Tiel, MiniCPM-V, Groot, Laguna unconfirmed in the snapshot.
- Laguna: poly registers Laguna S 2.1 (118B-A8B class), experimental, no model page, no Metal
  kernels for its YaRN turn / softplus gate yet.

## Tests run

None. The plan names no test modules and forbids code changes; nothing of ours was edited, built,
started, or downloaded, so there was nothing to test. (No py_compile/C++ rows owed: zero source
files changed.)

## GPU

No GPU touched: no CUDA/HIP binaries run, no engine, no nvidia-smi. **GPU items for the manager from
this run: none** — this plan produced no builds and no card rows. (The roadmap's later phases will
generate them — e.g. the GDN-MMA sm_75 port's KL gate, q36 T4/P40 measurements, Flint/LFM2.5 card
runs — but none exists yet.)

## Open questions

1. The seeded `ref/polystrata/` copy appeared inside this worktree mid-run (it was not in `ref/` at
   session start; timestamps 00:30, untracked). I read and committed from it as worktree material.
   If the manager seeded it, fine; if not, its provenance is worth confirming — it has no `.git`, so
   the exact upstream commit is unknown (version anchored by release-notes-0.2.7 / 0.1.52 instead).
2. The seven roadmap open questions (Metal for the q36 family; the four unconfirmed licenses and the
   LFM clause vs our download-by-reference rows; Clover's off block-guesses; Groot's owed correctness
   check; Kolibri's 19,200-expert cache shape; pinning a real upstream commit at the next Strata
   sweep; whether Ornith 122B belongs to the q36 shape or the vendor tier).
3. Whether the 58K lines of reference poly code in `ref/polystrata/` should stay long-term or be
   pruned to the nine arch files + engine.hpp after the roadmap is digested (I kept the whole
   non-test tree so later port plans are self-contained).
