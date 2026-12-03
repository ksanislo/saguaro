# REPORT - N2b: Qwen3.8-27B roadmap, second pass with the reference sources

Branch `saguaro/q1-n2b-qwen38-27b-refs` off dev (c13dfb561). Planning only, per the
plan: no engine code, no GPU touched, nothing downloaded.

## What changed

Five commits, each one step of the plan (the plan itself is one paragraph; the
steps are the roadmap's sections):

1. `2dad12259` step 1: decision + model/geometry.
2. `403f4672f` step 2: the hot-path revision frame (the plan's core ask).
3. `203573f22` step 3: multi-card, the speed bar, phases P0-P8.
4. `e8ef6c7f0` step 4: memory fit, risks, open questions.
5. `23dc8ba25` step 5: self-review pass over the finished file (cite and pointer
   fixes listed in the message).

One file added, tracked: `ROADMAP-qwen38-27b.md` (449 lines). `serve/qfn_engine.py`
untouched - `engines/qfn/serve/server.py` untouched too, so
`tools/saguaro/extract_qfn_engine.py` owes nothing.

## What the second pass concluded (vs the first pass, which stays for comparison at
## ref/ROADMAP-qwen38-27b.md, untracked)

- Decision stands as (A), sharpened to the plan's alignment question: **the dense
  variant of the q36 engine** - the 35B roadmap's path B with a dense-FFN branch;
  the parity phases are one payment for both families, 35B P0 intake lands first.
- The plan's revision frame is delivered as six hot-path sections (GDN decode, GDN
  prompt scan, attention, dense FFN mat-vec, prompt GEMM, MTP), each naming the
  kernel source per sm_75 / sm_61 / HIP / Metal. Key per-path findings: our own
  `gdn_chunk_sm75.cuh` is the sm_75 GDN-prefill answer (the branch's GDN MMA is
  Ampere/MFMA-gated); PolyStrata's `gdn_mma*` headers are the opt-in switch/cap
  pattern only (its kernel body is not vendored); the dense FFN margin is
  re-measured against the branch's own retuned Q8_0 MMVQ (~246-269 GB/s at these
  shapes), not inherited from the ~4x DIVERGENCE claim; P40 rides `q8_sm60.cuh`.
- The speed bar is now concrete: the q27-branch llama.cpp (Q8_0, -sm tensor,
  par-launch + EAGER + graph-chunk, tuned MMVQ, graph_mtp) - P0 re-measures it
  clock-locked; tok/s numbers stay with the manager's card run.
- Geometry pre-derived (n_embd 5120, n_ff 17408, 16q/4kv head 256, GDN 16k/48v x
  128, vocab 248320, fp16 cache exactly 64 KiB/pos) from the branch's own perf
  shapes + Basalt's cache math; P0 still pins it from GGUF.
- First-pass corrections: the DFlash2 27B pack exists (z-lab) - risk 6 re-scoped;
  TP members replicate per-card whole-context caches, so the first pass's memory
  table was optimistic at tp2/tp4 for fp16 KV (fixed with int8-KV lanes);
  first-pass refs verified present in this worktree's history (origin/pr/775 with
  tests/q35/q38check.py, 14ba7a627, 6612542e1, cfc7686c0, 7f97c35ac, b1ec14561).

## Tests run

The plan names no test module (planning task; N2 and the n3 review precedent:
"plan names none, markdown diff, none owed"). None were run, none owed: the diff
adds one markdown file. Verification actually done, CPU only:

- every in-tree `file:line` cite in the roadmap re-grepped/sed-read against the
  tree before and after writing (q36_engine.cu anchors, sm75_series.hpp,
  gdn_chunk_sm75.cuh header, q8_sm60.cuh header, model_family.hpp, CMake guards,
  SPEEDS/DIVERGENCE lines);
- every `ref/...:line` cite re-read against the vendored copies;
- the two 737k-line branch diffs navigated surgically: their mutual diff (334
  lines) isolates the branch-unique work, and the key hunks were extracted under
  `scratch/diffs/` (mmvq tuning, par-launch meta-backend block, graph-chunk, PDL
  gate, GDN-MMA gates, q27b perf shapes) - scratch only, nothing committed;
- history pins resolved: `git cat-file -t` / `git ls-tree origin/pr/775 -- tests/q35`.

## GPU work left to the manager (the roadmap's card rows, per phase)

- P0: rebuild the q27 branches (env `CUDA_MODULE_LOADING=EAGER`,
  `GGML_META_PAR_LAUNCH=1`, spin 0) and re-measure the 4x T4 clock-locked profile
  -> the bar row for the docs/SPEEDS draft table.
- P2: single-card loads/answers + `--bench` vs llama.cpp same card same quant
  (RX 9070 XT, P40, 1x T4) + a GDN-decode micro-bench row.
- P3: PP rows 8K/32K vs the bar's reading number; prompt-attention fattn A/B.
- P4: `pause.py` both modes + batch throughput A/B.
- P5: 4x T4 `--bench` vs the bar (the phase's pass/fail), `--tp 2` row,
  `health.sh` + `pause.py` under TP, tp4-vs-2xtp2 measurement.
- P6: `save_restore.py`, `park.sh` / `park_beside.sh`, `elastic_start.py`,
  long-context rows past the trained length.
- P7: picture read/answer rows + `end_marker.py` with images.
- P8: drafting on/off A/B; HIP RX 9070 XT flip; P40 stated figure; Metal chain.

## Deviations, disclosed

- The reference sources live in `ref/` as the manager's untracked copies (the
  shared exclude). Unlike the n4 round this pass did not force-add them; cites are
  worktree-verifiable now but not repo-verifiable - stated as risk 7 in the
  roadmap itself.
- The first pass's file was named `ROADMAP-q38-27b.md` on its branch; this pass
  writes the plan's named `ROADMAP-qwen38-27b.md` on this branch. Both exist in
  the repo's history; the N2 one is superseded by this one.
- This report is force-added past the shared `REPORT-*.md` exclude (house way);
  the roadmap is a normal add. Commits carry no Co-Authored-By / Claude-Session /
  Assisted-by trailers.

## Open questions

The roadmap's own seven (file naming for the nextn block; the bar's exact served
config; chunk-scan occupancy at 16k/48v on 40 SMs; trained reach from metadata;
tp4 vs 2x tp2; MIT intake of the branch's T4 CUDA wins; sampled-MTP KL vs
graph_mtp). Plus two for the manager:

1. Is the q27 branch work itself tracked anywhere a Saguaro box can rebuild it
   (the branch checkouts live on mangonel, outside this worktree)? P0 needs the
   exact build.
2. Should a later round force-add `ref/basalt` + `ref/polystrata` + these diffs to
   git (with provenance lines and license notes, the n4 way) so the roadmap's
   cites survive a clean clone?
