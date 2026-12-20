# REPORT-gl0-3a-slice-runner.md — job GL0.3a-slice-runner (the real-slice parity wiring)

Base f239e83c0 (the tip of saguaro/q1-gl0-3a-slice-parity, the plan's base), branch saguaro/q1-gl0-3a-slice-runner.
Commits: e8393c096 (the driver), 1a9697098 (the runner), this REPORT. CPU only: no GPU runs, no engine runs, no
card time, no read of /opt/llm (the plan's rule - the manager runs the real slice). The only out-of-worktree paths
are the two toolchains the brief names (/data/llm/toolchains/rocm-7.1-syntax, .../llama.cpp-3cf03257) and
/usr/local/cuda-13.1/bin/nvcc.

## What was built

**tools/glimmer/glm_step_driver.cpp** - the C++ entry the decode step needed: config.txt (T, geometry, eps,
freq_base, window, split, fmt, local pattern) plus the per-layer named f32 inputs (q/k/v/gate, qn/kn), and it
runs the family's fused decode step (glm_attn_decode_step, the CPU twin - the engine's per-step entry) over them
TOKEN BY TOKEN (rows = 1, the decode loop's shape), writing the step's seams back as raw f32: Qcur/Kcur_normed
(the local layers' pre-rope value via the same shared glimmer_qk_rms_norm call the step's stage 1 makes -
glm_attn_ref_test's grading pattern), Qcur/Kcur_rope (local, out of the step's post-RoPE scratch - the decode's
actual input), attn_out, attn_gate_sig, attn_gated. No GGUF, no GLD, no goldens here - the runner owns all of
that. The K/V format is the caller's (the runner uses F32, the goldens' path); the ring carries window+16 slots
and the global store splits at the caller's split. Builds standalone CPU-only, no warnings (the llama_ref.cpp
pattern): g++ -O2 -std=c++17 -Wall -Wextra -I include -I models over the driver + the family CPU twin + the
shared CPU twin.

**tools/glimmer/slice_parity.py** - the runner the plan names: --slice <gguf> --goldens <dir> [--tokens N]
[--work DIR]. For every golden the manifest lists:

- the projections the step reads are the golden's own attn_norm seam through ref.py's mm() - the Q4_K weights
  via gguf.q4_k_decode (bit-equal to llama.cpp 3cf03257) and the activations via the Q8_K path mm() routes Q4_K
  weights through (gl0-1b) - so the comparison isolates the step from ref.py's upstream error, the same pattern
  as glm_attn_ref_test. The golden's own token ids drive everything (check-real's rule).
- ref.py's full forward runs beside them, giving ref.py's own rel on each seam - the 1.2x baseline.
- grading is the manager's ruling (ref/DECISIONS-ken-glimmer.md, 12-20), literal: a seam passes at
  rel <= 4.5e-2 (ref.py's measured real-slice floor x ~1.3) AND rel <= 1.2x ref.py's rel on that seam, so the
  kernel cannot hide behind the loose bar where ref.py is accurate. A seam with ref.py's rel at 0 is held to 0.
- per-layer worst rels print beside ref.py's; rc 1 on any failing seam.

Both manifest layouts are handled: the real-* runs (slice + golden sha256-verified against the manifest, tokens
file cross-checked - check-real's verification unchanged, keys mirroring goldens.py's check_real) and the tiny
fixture's single golden (its deterministic trunk regenerated into the work dir when --slice is not the file the
manifest pins - goldens.py's check writes it the same way). The driver is rebuilt on mtime (goldens.py's build's
rule). Shape normalization: the goldens' K seams collapse n_head_kv = 1 into head_dim, so a side whose element
count matches is reshaped to the golden's before the compare.

Design choices, and why:

1. Token by token, not one rows = T call: the decode loop's shape, so the ring's wrap and the global store's
   tiers behave as on the card; a rows = T call would corrupt the early rows' ring views once T passes the
   2064 capacity - the real 3072 golden included.
2. The graded seams are the decode step's own: Qcur/Kcur_normed, the local layers' roped, attn_out,
   attn_gate_sig, attn_gated (o_proj onward is projection, not the step). 26 seams on the tiny golden, 33 on
   the real 5-layer slice (its 84-seam count - 6 global + 16x5 - 2 rope-only-on-local - says 4 local + 1
   global; the runner reads the pattern from the slice's config, never hard-codes it).
3. The store configuration mirrors glm_attn_ref_test's and scales: F32 K/V, ring window+16, global split T/2
   (the tiny test's 20-at-40 rule - both spans get read).

## Tests run, with results

- **The plan's required end-to-end - the tiny goldens, in tree - PASSES**, deterministically (three runs,
  identical numbers): `python3 tools/glimmer/slice_parity.py --slice scratch/glimmer-parity/tiny-glimmer.gguf
  --goldens tests/fixtures/glimmer` -> 26 seams, every seam PASS, worst kernel 2.024e-07, worst ref 6.467e-07,
  bar 4.5e-02. The kernel tracks ref.py's own error on every seam (kernel <= ref everywhere on tiny, so the
  1.2x clause never binds there); the runner's ref rels reproduce the committed tests/fixtures/glimmer/manifest.json
  values exactly (Kcur_normed-3 6.467e-07, Qcur_normed-0 2.010e-07).
- **The paths the tiny golden cannot reach, de-risked for the real 3072** (scratch/exp-ringwrap.py, kept in
  scratch - the plan names the tiny goldens as the end-to-end, and glm_ring_test already pins the view/slot
  arithmetic with 1,049,114 checks): T=2100 over the tiny geometry (window 2048, capacity 2064 - the ring wraps
  at 2064 and the window clips from token 2048 on; the global store splits at 1050), every seam graded against
  a numpy f64 reference in ref.py's order. Worst rel 3.501e-07 against a 1e-5 bar - PASS. Per seam: norm
  1.6e-07, rope 1.7e-07, attn 3.5e-07 local / 3.3e-07 global (worst token 1805, last token 6.9e-08 - the wrap
  and clip are clean at the end of the sequence), sig bit-exact (0.0), gated 1.0e-07. It also confirms the
  f32 theta walk stays bit-consistent with ref.py out to position 2099 (ts agrees between powf and numpy -
  the rope seams would show ~1e-4 otherwise).
- **HIP syntax (the brief: never deferred)** - 92/92 over the default src glob and 1/1 for the family
  glm_attn.cu passed explicitly, clean for gfx1201 (rocm-7.1-syntax + llama.cpp-3cf03257, -j 16). This diff
  adds no GPU sources; the result re-proves the gl0-3a build state on this base.
- **CUDA sm_75** - standalone nvcc 13.1 object compiles of src/kernels/cuda/glimmer_attn.cu and
  models/glimmer/kernels/glm_attn.cu, 2/2 clean (-arch=sm_75 -std=c++20). The full cmake sm_75 build was
  proven on these unchanged sources in gl0-3a (REPORT-gl0-3a-attn-decode.md); no GPU source differs.
- tools/glimmer/slice_parity.py: py_compile clean, --help works.

## Verification done against the real-layout code path (which cannot run here)

The real slice and goldens live under /opt/llm, which this job may not read (ref/BLOCKED.md). What was checked
by inspection instead:

- every seam name the runner reads is one llama.cpp's graph records: goldens.py's SEAMS (lines 58-62) and
  llama_ref.cpp's keep_node list carry attn_norm-, Qcur_normed-, Kcur_normed-, Qcur_rope-/Kcur_rope- (local
  layers only), attn_out-, attn_gate_sig-, attn_gated-. The real goldens hold 84 seams each (gl0-1b), which
  the rope-only-on-local rule pins at 4 local + 1 global layers -> the runner grades 33 seams on the real slice.
- the manifest keys (slice_sha256, runs[real-*], golden, golden_sha256, tokens_file) mirror check_real's reads
  exactly (goldens.py:308-324), so the manager's run fails loudly - never silently - on a mismatched slice,
  golden, or tokens file.
- the numeric path ref.py takes on the real slice (mm's Q4_K -> q4_k_decode + the Q8_K activation path) is the
  one gl0-1b's check-real ran to produce the 2.94e-2 / 3.49e-2 floors the 4.5e-2 bar is set from.

## Deviations from the plan (all deliberate)

1. The real-slice run itself is the manager's - the plan says so ("the manager runs it on the real slice"), and
   this job's harness forbids /opt/llm. Delivered here: the runner, the tiny end-to-end passing, the wrap/clip
   de-risking at the lengths the real 3072 reaches, and the real-layout path verified by inspection.
2. The ring-wrap experiment lives in scratch/, not as a committed test: the plan names the tiny goldens as the
   end-to-end, and the view/slot arithmetic underneath is already pinned by glm_ring_test. The script is at
   scratch/exp-ringwrap.py in this worktree if the manager wants to re-run it.
3. The 1.2x clause is literal, including the ref-rel-at-0 case (held to 0). On the tiny golden no graded seam
   sits at 0 (the run above: every ref rel > 0). The real golden's attn_norm-0 starts bit-exact (gl0-1b), but
   attn_norm-0 is not a graded seam; the first graded seam is Qcur_normed-0, downstream of it.

## What the manager runs next

- The real pass (the plan's own command shape):
  `python3 tools/glimmer/slice_parity.py --slice /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf --goldens /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens`
  (add --tokens 512 or --tokens 3072 to grade one golden). Expected: the kernel's rels land near ref.py's
  measured floors (2.94e-2 at 512, 3.49e-2 at 3072 - the Q8_K-path rounding both sides share), under the 4.5e-2
  bar and within 1.2x ref.py on every seam; the per-layer table names any seam that fails and by how much.
  The sha256/token verification runs first, so a moved or mismatched real file fails loudly.
- The card checks stay the manager's (gl0-3a's REPORT lists them): on-card kernel parity against these goldens
  and the real slice, the TC routing and its bits, the real geometry (2 K/V heads x 16 Q rows, head 128), both
  K/V formats, and the long-position RoPE on the card (cosf/sinf against the f64 reference at large theta).