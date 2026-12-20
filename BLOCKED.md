BLOCKED - gl0-7-dflash2: the PLAN's required test "parity vs llama.cpp's dflash graph on ... real
drafter slice (proposed block equal)" cannot be done in this worktree, because the real drafter slice
(and its goldens) do not exist here and fetching them is the manager's task.

Why: PLAN-gl0-7-dflash2.md's Tests bullet 1 names the tiny drafter AND the real drafter slice. The
real slice is not in the tree and cannot be fetched from a job worktree: REPORT-gl0-1-fixtures.md:70-75
(GL0.1, the base's binding fixture report) puts the real-weight slice fetch the manager's task
("Meta's GGUF and the destination /opt/llm/models/… are outside this worktree, which the job may not
touch"), and states "until then a real slice is llama-only" - `goldens.py run --ref` on a real Q4_K
slice needs a Q4_K dequantizer in tools/glimmer/gguf.py that GL0.1 did not implement and this job did
not add (that dequantizer is needed only for the `run --ref` path, not for the llama.cpp-golden path
the harness already has). The coder delivered the item as "harness ready for it"
(REPORT-gl0-7-dflash2.md:139-147) and listed the real shape under the card-check list (REPORT's item
2), which mis-files a CPU test as a card check; per REVIEW-BRIEF's binding plan-conformance rule the
required item is FIX-FIRST whatever the reason, and because the reason is a missing file + a manager
action the coder cannot fix, it is recorded here instead of deferred silently.

What was tried / verified (this review, first-hand): the tiny drafter's parity is held end to end and
re-verified green - the harness (tools/glimmer/llama_ref.cpp --dflash-golden, ref.py's DFlashModel,
goldens.py make/check), the committed tests/fixtures/glimmer/tiny-dflash.llama.gld, and the 65-check
C++ fixture test (ctest -L glimmer 8/8; worst rel 8.96e-07 at the 1e-5 bar; the proposed block equal
token for token; the TP2 / TP4 splits' picks and probabilities exactly equal; test_fixtures.py 13 OK
incl. DRAFT-1). The fixture test reads its goldens by name from the fixture dir, so pointing it at a
slice's goldens is a harness tweak (head_fixture_test's argv is the precedent). I confirmed no real
slice or drafter GGUF exists anywhere in the worktree (tests/fixtures/glimmer/ holds only the tiny
files; data/ holds no Glimmer weights), and the CUDA sm_75 build + the HIP syntax check (91/91 as the
plan names it, 3/3 with the family's .cu files named) pass - the harness side is ready the moment a
slice exists.

What would unblock it (the manager's pick): (a) fetch the real drafter slice per GL0.1's recipe
(REPORT-gl0-1-fixtures.md:90-95: HTTP-Range fetch of meta-models/Muse-Glimmer-1.5-30B-GGUF rev
916bf4e6737f's drafter GGUF into /opt/llm/models/Muse-Glimmer-1.5-30B-INT4-Q4_K/slices/, ~3 GB
discipline - never the whole file, goldens beside on NVMe, never in git), then run the harness on it
(llama_ref --dflash-golden + goldens.py) to produce the slice's goldens and point the fixture test at
them - discharging the plan's item as a CPU test; or (b) formally move the item (e.g. into the
GL1.x / card-check batch the REPORT already lists), since the job half of it - the harness and the
tiny parity - is delivered and verified. Note: the separate FIX-FIRST finding F1 (the GPU top-k's
inverted shift condition, models/glimmer/kernels/dflash2.cu:341) is coder-fixable and does NOT need
this unblocking - it is a one-line fix the coder can make now.