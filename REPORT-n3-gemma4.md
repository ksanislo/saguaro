# N3 - Gemma 4 roadmap: report (Saguaro 1.3, dev @ 63c8b66cc base)

Planning task (PLAN-n3-gemma4.md): read code, write the roadmap, no engine code, no GPUs, no model
downloads. Done: `ROADMAP-gemma4.md` committed. Two commits of ref/ material precede it.

## What changed / files

- `ref/REPORT-a1-engine-parity.md`, `ref/REPORT-a2-parity-127.md` (commit 97b9526ae) - re-extracted
  from this repo's git history (a1 at 737d44876, a2 at ea56ad97d), the house step-0 habit: the a2
  table is the parity checklist the roadmap's phases must satisfy.
- `ref/gemma4/` (same commit) - the Gemma 4 ground truth, `git show saguaro/hy4:...` of
  `engines/hy4/third_party/strata-llama` (llama.cpp at pin `3cf03257f...`, byte-identical to
  upstream): `gemma4.cpp` (the model graph), `gemma4-assistant.cpp` (the drafter),
  `mtmd-gemma4v/a/uv/ua.cpp` (the towers), plus `README.md` with provenance and the companion facts
  read from the same branch (`llama-arch`, `llama-hparams`, `llama-model.cpp` excerpts noted by line).
- `ROADMAP-gemma4.md` (commit 5b53a05cf) - the deliverable: architecture as it matters to an engine
  (attention pattern, head dims, norms/softcaps, per-type RoPE, MoE shape of 26B-A4B, dense 31B,
  vision tower, the assistant drafter vs our MTP, tokenizer/EOG trio), the recommended home
  (native `src/gemma4` on the ik2-class skeleton; pinned-llama.cpp bridge + Maya-Metal door;
  Basalt logic-only; PolyStrata audit pending), kernel carry-over per card generation, six
  merge-sized phases each with its card tests, memory-fit estimate tables for 1x/2x/4x T4, RX
  9070 XT, P40, M2 Max, the Gemma ToU license note for the README, risks, open questions.
- ref/ was added with `-f` past the shared exclude (`.git/info/exclude:39`), the house way; scratch
  working copies (`scratch/hparams.h`, `scratch/hparams.cpp`, `scratch/llama-model.cpp`,
  `scratch/llama-arch.cpp`) stayed in gitignored `scratch/`.

## Deviation from the plan (read-only refs)

The plan's reference paths (`/data/llm/ref/basalt`, `/data/llm/ref/strata-main`,
`/data/llm/llama.cpp-latest`, `/data/llm/ref/polystrata`) are other `/data/llm` folders, off-limits
from this worktree by the run's rules. The plan's own escape hatch ("Everything you need is in the
worktree (git history included)") covers most of it: the same llama.cpp Gemma 4 sources live in our
history on `saguaro/hy4` at exactly the pin QFN's ggml uses (`engines/qfn/third_party/ggml/VERSION.txt`
= `3cf03257f...`). What NO amount of history gives: Basalt's model logic (the plan bans its kernels
anyway) and **PolyStrata** - the third candidate source stays unaudited; the roadmap carries it as an
explicit P0 task and keeps the phase structure port-agnostic.

## Tests run

The plan names no test module and this is a docs/planning change (one markdown file plus ref/
copies); like the a1/a2 audits, nothing was built or run, no server started, no GPU touched, no
model file opened or downloaded. No Python was executed. Every factual claim was grepped against
this tree (line refs re-checked: `ik2_kernels.cu:7704`, `tools/ik2_fit.py:39`,
`CMakeLists.txt:1318`, `ik2_main.cu:2108`, `src/ling/ling_model.cu:638-647`,
`include/maya/platform/fatal_trace.hpp`, README.md:80, `ref/upstream-llama.cpp/llama-vocab.cpp`
tokenizer lines, the strata-llama excerpts).

## GPU tests left to the manager

None for this change (no binary exists to test; the commit is markdown). The manager owes the card
tests the roadmap schedules once its phases execute: P1 `end_marker.py` + smoke benches (1x T4, RX
9070 XT), P2 `pause.py` both modes / `save_restore.py` / `elastic_start.py` / 1M-class mem-vs-ctx /
paused-vs-control greedy parity, P3 image smokes (T4, 9070 XT, P40), P4 drafting on/off answer
identity + speedups + pause-with-drafter - as named in ROADMAP-gemma4.md section 4.

## Open questions

1. P0's hparams dump from a real GGUF's METADATA only (allowed) settles: trained context (native
   1M or YaRN-extrapolation - the same question a2 left open for DS4/MM3), window size, the
   `sliding_window_pattern` array, `shared_kv_layers`, per-class head dims, both rope bases, vocab,
   expert counts/widths, PLE dims, softcap value, and whether the 31B's 60 layers are hybrid SWA or
   all-global (a 2-card vs 4-card story on 16 GB cards).
2. Does the shipped 26B-A4B config set `use_bidirectional_attention: "vision"`? Decides the P3 mask
   work (our FA kernels are causal-only).
3. Is the assistant GGUF the only drafter (no nextn block in the target)? The graph says the target
   carries no nextn tensors - confirm on a real file.
4. PolyStrata audit (needs a worktree that may read `/data/llm/ref/polystrata`): port its gemma4
   kernels (sm_60/70/75 + HIP, per the plan) or write ours on ik2's arch classes? Prerequisite of
   the P1 kernel plan.
5. Pack strategy: ik2-style Strata SQ packs plus which community quants read in place; whether the
   PLE table gets its own pack-format treatment (READ_LAZY + IQ gather).
6. Should P0 build the engine skeleton against the pinned llama.cpp model code as a temporary driver
   (the QFN-bridge route) purely to run the CPU parity harness, before native kernels land? The
   roadmap assumes yes for testing, no for shipping.
