BLOCKED: the gl0-3a plan's slice-parity test is a required item that cannot be completed in this worktree — the real
5-layer Q4_K slice and its goldens live outside it, and reading a Q4_K slice needs a dequantizer that has not landed.

# BLOCKED.md — gl0-3a-attn-decode (job GL0.3a): the item the manager must action

The review (REVIEW-RESULT.md) is FIX-FIRST on the brief's binding rule: one PLAN-required item is deferred by the
coder. It is not a defect in the delivered code, and it cannot be fixed by the coder here — it needs a tool and
access outside this worktree. One sentence each, then why / what was established / what would unblock it.

1. **The real 5-layer Q4_K slice parity (PLAN-gl0-3a-attn-decode.md:22; REPORT deviation 1, REPORT:76-78).** The
   plan's Tests require "CPU reference vs gl0-1's goldens on the tiny model and the slice (layers 0-4: 3 local +
   the first global)". The tiny-model half is delivered and green (glm_attn_ref_test, the fused step at the manifest's
   1e-5 bar over the tiny trunk's 3 local + 1 global layer, worst rel 4.41e-07). The slice half is blocked three
   ways, all outside this worktree:
   - **The slice is outside the worktree.** The real 5-layer slice
     (slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf, created by the manager per MANAGER-NOTE.md:6-7) lives
     under /opt/llm/models, which a job here may not read.
   - **The Q4_K dequantizer has not landed.** Reading a Q4_K slice needs a Q4_K dequantizer in gguf.py; a real Q4_K
     slice is llama-only until then (MANAGER-NOTE.md:12-13: "G2 needs a Q4_K dequantizer in gguf.py first"). Building
     one is not part of GL0.3a's scope.
   - **The slice's goldens do not exist.** The parity needs gl0-1's goldens on the real slice, which need the
     llama.cpp CPU reference logits on it — recorded as "still owed (the manager's)" (MANAGER-NOTE.md:12-13).
   **What would unblock it:** the manager lands the Q4_K dequantizer, produces the slice's goldens (the llama.cpp CPU
   reference logits on the real slice), and makes the slice readable from the worktree; the slice-parity test can
   then run the gl0-3a CPU reference against them. Until then the plan's "and the slice" half of the golden-parity
   test is open. This is the gl0-1 F1 ground continued (gl0-1 fetched the slice; the dequantizer + goldens are the
   remaining open pieces).

Everything else in the job is done and verified first-hand: the shared + family attention-decode kernels, the six
CPU tests green (parity 19716, kv_fmt 7717, ring 1049114, rows 2137, fake_host 226, ref 23), the plan's two required
build checks passing (the CUDA sm_75 build of maya_kernels + glimmer_kernels, and the gfx1201 HIP syntax check 92/92
over the default src glob + 1/1 for the family kernel), and the generated registry generator-consistent. The
remaining card obligations (on-card kernel parity, the TC paths, the real-slice G2 KL) are the manager's per the
plan's own rule and are listed in REVIEW-RESULT.md.

Note: REVIEW-RESULT.md's one correctness finding, F2 (the INT4/INT8 quantise scale floor constant, 2.72x Meta's
2^-24), is coder-fixable and is NOT a BLOCKED item — it is reported there for the coder to fix (the three code sites
+ the test transcription).