# REPORT-n3b-gemma4-refs - Gemma 4 roadmap, second pass with the reference sources

PLAN-n3b-gemma4-refs.md, role coder, branch saguaro/q1-n3b-gemma4-refs off saguaro/dev (base
c13dfb561). Planning only: no engine code, no GPU, no downloads, no builds, no tests run (the plan
names no test modules; the task is markdown).

## What changed

- **2d4465d7d** - the reference material committed into `ref/` (added with `-f`; `ref/` stays
  excluded at .git/info/exclude:39, the house way):
  - `ref/polystrata/` + `ref/basalt/` as the manager seeded them, with provenance READMEs saying
    what was kept, what was not, and that their bytes came from the reference clone and cannot be
    cmp-checked from this worktree (unlike `ref/gemma4/`, which was re-extracted byte-exact from
    97b9526ae and cmp-verified, the way n3 seeded it - `ref/gemma4/`, `ref/REPORT-a1-engine-parity.md`
    and `ref/REPORT-a2-parity-127.md` restored from that commit).
  - `ref/ROADMAP-gemma4.md` - the first-pass roadmap, kept so the revision can be diffed.
- **6c4d24942** - `ROADMAP-gemma4.md` at the root (the n3 deliverable's place, whole file), the
  first pass revised against the two trees.

## What the revision did

- **Filled every estimate the sources answer** (cites throughout): window 1,024 and the 5:1 SWA
  pattern per size (26B-A4B 30=25+5, 31B 60=50+10, 12B 48=40+8); widths and expert counts
  (2,816/2,112 + 128x704 top-8; 5,376/21,504; 3,840/15,360); trained context 262,144; k_eq_v full
  layers keeping one cache with K rotated at read time; partial proportional rotary; two rope bases
  (1e6/1e4 as loader defaults, to confirm on a real file); softcap required non-zero by basalt
  (pack.cpp:86); softmax top-k with ggml's 6.103515625e-5 gate-sum floor; dense GELU MLP beside the
  routed experts; down-only per-expert scales; the 27-layer 16px 3x3-pool 280-cell vision plan with
  `<|image>`/`<|image|>`/`<image|>` and unscaled rows; the drafter's `gemma4.assistant.*` geometry
  and `draft_tokens`.
- **Demoted PLE and the shared-KV tail**: both reference loaders refuse those keys
  (poly gemma4.cpp:89-92) and no shipped size carries them - what n3 called "the genuinely new
  piece" is parked (roadmap 1.2, 1.6; risk list updated).
- **Corrected the EOG trio** to `<turn|>`, `<eos>`, `<|tool_response>` (no trailing pipe;
  ref/upstream-llama.cpp/llama-vocab.cpp:2909-2911 - the n3 pass wrote `<|tool_response|>`).
- **New section 2A - the PolyStrata audit** (n3's pending task): what strata-poly (our ik2's engine
  family) already runs and gives to port (the gemma4 class, int8/int8k/q4_0/fp8 KV formats,
  kv_grow, CUDA graphs, layer_split, batch/batch_mtp, save_state/load_state, dump-vs-llama.cpp,
  the drafter loop with draft_model/draft_vocab), what it lacks against the a2 parity table (serve
  line protocol, pause/keepread words, slots on disk, host KV elastic, YaRN, sm_61/Pascal, AVX1
  rows, fatal trace), its measured rows (4070 Laptop 8 GB 92-93/2,240; 5090 353-356/8,420-8,480;
  AMD beta), and the per-phase port-vs-new decisions (P1 port the class + base options; P2 port
  kv_grow/save_state, write the house words/slots/host-KV/YaRN; P3 port the sees()/images()
  plumbing, write the tower reader + mask; P4 port the draft loop, adopt basalt's last-of-each-kind
  binding; P5 new).
- **Section 5's estimates replaced** by basalt's measured pack/fit tables and polystrata's shipped
  file rows, with our SQ-10/15/20 + UD-Q4_K_XL anchors kept.
- **New P0 questions the sources raised**: the metadata key-name discrepancy between the two
  reference readers (`key_length` vs `key_length_full`, `head_count_kv` vs `head_count_kv_full`);
  the pre-tokenizer discrepancy (basalt adapter.cpp:19-21 "no pre-tokenizer" vs llama.cpp's gemma4
  pre at llama-vocab.cpp:2149,2232); the license question (basalt's page says Apache-2.0 where n3
  assumed the Gemma ToU).
- **Anchors re-verified on this base** (the first pass cited 63c8b66cc): the saguaro-ik2 CMake block
  is now CMakeLists.txt:1271 (was :1318), ik2's elastic start comment ik2_main.cu:564-573, ling's
  re-rotate ling_model.cu:639-656; unchanged: ik2_kernels.cu:7704, tools/ik2_fit.py:39,
  ik2_main.cu:2108, ling_drafting.hpp:1-12, README.md:80, the ggml pin 3cf03257f, docs/MODELS.md:40,
  docs/SPEEDS.md rows.

## What ran / how it was verified

- Nothing was built, started or measured; no tests ran; no GPU was touched; nothing outside the
  worktree was read or written (the reference clone paths were never opened). Method: read/grep of
  the seeded trees and our tree, `git show` extraction for the restored files (cmp-verified), and
  the a1/a2 audits as the parity checklist.
- Scratch: `scratch/a1.md`, `scratch/a2.md` (the extracted parity audits; `scratch/` is gitignored).

## Left to the manager (GPU / outside this worktree)

- Nothing is owed by this planning pass itself. The roadmap's per-phase card tests (P1 smoke bench +
  `end_marker.py`, P2 `pause.py`/`save_restore.py`/`elastic_start.py`, P3 image smokes, P4
  drafting identity + speedup) stand as written for when the phases run.
- P0 needs a public Gemma 4 GGUF's metadata keys read (no weight download) - a manager/download
  step, since this worktree forbids downloads.
- Optional anchor for the port: PolyStrata's page has no T4-class row; a manager run of a
  strata-poly build on a T4 would pin what the ported kernels should reach on our baseline card.
- The n4 branch's larger `ref/polystrata/` snapshot (kernels.hpp, the Turing int8 TC rows,
  AMD_HIP.md) is worth pulling before P1's kernel plan freezes (roadmap open question 7).

## Open questions

The roadmap's section 8 stands (softcap value, rope bases on the real file, head/kv-head counts and
the key names the conversion writes, the pre-tokenizer, the bidirectional key confirm, drafter-only
confirm, pack set + int8k timing, license, 31B/12B scheduling). None block the roadmap; all feed P0.
