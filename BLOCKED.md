BLOCKED: the plan's one required measurement - the gl0-3a CPU attention reference over the real 5-layer Q4_K slice against gl0-1b's goldens - cannot be run in this worktree, because the slice and the goldens live under /opt/llm, which this job's harness forbids reading.

# BLOCKED.md - gl0-3a-slice-parity: the item the manager must action

The plan's step 1 is done: saguaro/q1-gl0-1b-real-goldens is merged (commit 6ab585c97) - the Q4_K dequantizer
(gguf.q4_k_decode), the Q8_K activation path (ref.py's mm), and the real/check-real runner (goldens.py) are in the
tree, the merged tools py-compile clean, and the incoming side touches no build file, so the C++ build is untouched
by the merge. The job's measurement half - "run the gl0-3a CPU attention reference over the real slice against
gl0-1b's goldens at the manifest's bar; report the worst relative error per layer" - is blocked on data access, not
on code or tooling. This file supersedes the merged gl0-1b review's BLOCKED.md: its item 1 (the goldens' move) is
asserted done by this plan's own wording ("the slice goldens in /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/
goldens/") though it cannot be verified from here (the read is forbidden), and its item 2 (the bar) is settled by
the plan's "at the manifest's bar" wording - the real goldens' manifest records REAL_BARS = 1.5e-2 (REPORT-gl0-1b-
real-goldens.md).

1. **The real slice and its goldens are under /opt/llm, which this job may not read.**
   - **What the plan names:** the goldens at /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/goldens/ and the slice
     at /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/Muse-Glimmer-1.5-30B-INT4-Q4_K-5layers.gguf
     (2887603104 B, sha256 f7a14fcd... per REPORT-gl0-1b-real-goldens.md), with "Host q4 (mangonel), where the
     slice is: read-only" - this job does run on mangonel, so the plan expected the slice to be readable here; the
     job's harness does not allow it.
   - **What the harness forbids:** the job brief ("never read, list or write any path outside it (no /tmp, no
     /opt/llm, no other /data/llm folders) - such a command is refused AND ends your run") and the session's own
     permission config (opencode.json: external_directory "*" deny, with allowances only for /data/llm/maya/.git/*,
     /data/llm/toolchains/*, /usr/local/cuda-13.1/*, /usr/local/cuda/* - no /opt/llm). No read of /opt/llm was
     attempted, per the brief.
   - **What was tried first (everything reachable):** the worktree holds no copy - the only .gld/.gguf files in it
     are the tiny-model fixtures (tests/fixtures/glimmer/tiny-glimmer.llama.gld + manifest.json) and the unrelated
     data/glm5-synth.gguf, and no file over 50 MB exists anywhere in it. Git history holds none - every ref and
     every object checked (the repo's largest blob is a 71 MB src2.tar; the goldens are 2.5 GB / 14.9 GB and the
     slice 2.9 GB, far beyond any object here, and no LFS is configured). No sibling branch carries a copy or an
     in-worktree runner (checked gl0-1b, gl0-2, gl0-3b, gl0-8 tips). The gl0-1b job's own copies (its gitignored
     scratch/glimmer-goldens) live in another /data/llm worktree, which is forbidden ground too.
   - **What would unblock it (any one):** (a) the manager adds a read allowance for
     /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K to this job's external_directory policy (the pattern the
     toolchain allowances already use) and re-runs the job; or (b) the manager copies the slice + goldens into the
     worktree (e.g. under scratch/ or tests/fixtures/glimmer/) and re-runs; or (c) the manager runs the parity
     manager-side, where the plan-named paths are readable.

2. **Even with access, the parity needs wiring this base does not have - a fact the manager needs before re-running.**
   The gl0-3a branch's golden-parity test (models/glimmer/tests/glm_attn_ref_test.cpp) is hard-wired to the tiny
   model's goldens; goldens.py's check-real runs ref.py (the numpy full-model reference), not the gl0-3a C++ decode
   step. No existing runner drives the gl0-3a CPU attention reference over a real slice, so the unblocked job must
   first add that wiring - the Q4_K dequantizer it needs is now in tools/glimmer/gguf.py (bit-equal to llama.cpp
   3cf03257's dequantize_row_q4_K, per gl0-1b), and the golden record layout is check-real's (85 records: tokens +
   84 llama.<seam> per layer) - then run it at the manifest's bar (REAL_BARS = 1.5e-2) and report the per-layer
   worst rel. The wiring was not built speculatively here: it cannot be tested against the real data from this
   worktree, and its design choices (which seams the per-layer worst ranges over, and whether the test's
   projections model the Q8_K activation path ref.py's mm() now routes Q4_K weights through) are ones the gl0-1b
   review left to the manager.

Everything else the plan names is done: the merge (step 1) is committed, the tree is clean, no GPU/engine/
nvidia-smi was run (the job is CPU-only and nothing here needed a card), and no path outside the worktree was read,
listed or written. GPU/out-of-worktree work owed to the manager: the two unblock options above, and the card-side
checks the gl0-3a REPORT already lists (on-card kernel parity against these goldens once they are reachable, the
TC paths, the long-position RoPE).