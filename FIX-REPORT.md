# FIX-REPORT.md: REVIEW-RESULT-changelog3-144 fixed

Base: saguaro/q1-changelog3-144 at 6e59067dff (the review's HEAD). Review: ./REVIEW-RESULT.md (FIX-FIRST).
Docs only; no code, no card, no build.

## Finding -> what changed

### FIX-FIRST

1. **docs/SETTINGS.md:1879 stands wrong on the moved-pack path** (plan item 2; the report's "no doc mentions the
   moved-pack path" claim was also untrue). Fixed, commit 9e5f386b18. The `--pack-info` row's sentence
   "A pack whose weights were moved or cleaned up still reads perfectly and only fails at the load: it is called a
   `DEAD PACK` here." is split into the two cases, per the code: a pack whose model folder was moved still reads and
   loads - each file is taken beside the pack by name and size (as GLM's pack always did;
   include/saguaro/core/pack_model_dir.hpp:37-50's `pack_weights_file`, used at src/ds4/ds4_packinfo.cpp:441,
   ds4_model.cu, mm3_pack.hpp, hy4_pack.hpp) and pack-info's own warning says the load reads them there
   (ds4_packinfo.cpp:430-431, :463-466; a missing `model_dir` is a warning there since fde38b9723) - while a pack
   whose weights were cleaned up still reads perfectly and only fails at the load: that is the `DEAD PACK` case
   (ds4_packinfo.cpp:626-631). The same commit corrects REPORT-changelog3-144.md's claim (its lines 41-42): the
   moved-pack path is mentioned once, in that row, and the row stood wrong; the report now says so.

### Nits

2. **CHANGELOG.md pairs two different quantities** (18.00 GiB is the plan's VRAM expert-cache booking, 12.65 GiB is
   the engine's RAM store). Fixed, commit d7bb6e5b74 (re-wrapped as b96c911fbd): the Ling bullet now reads "it booked
   18.00 GiB of expert cache on the card and a 26.51 GiB RAM store that left the chats 0.49, where the engine's RAM
   store took 12.65 and 14 were free" - the card booking and the RAM ask are named apart, and the pairing the review
   flagged no longer invites a card-cache-vs-RAM-store comparison. All four figures are the record's own
   (REPORT-ling-plan-figures-144.md at c6ba82f57b, lines 6-9 and 90; the 26.51 was the plan's RAM ask against the
   engine's 12.65).

No finding was declined; both the FIX-FIRST and the nit were cheap and are done.

## Build / test duty

The fixes touch no C++/HIP/CUDA file - no HIP syntax check is owed, no CUDA target is owed, nothing deferred. The
review names no test module; the plan (PLAN-changelog3-144.md) names none either, so none was run. No GPU of any
kind was used: no card test, no engine, no nvidia-smi/rocm-smi.

## GPU tests left to the manager

None: the review found no GPU test owed by this change (docs only), and these fixes are docs only too.

## Rules and conduct

Worktree-contained; relative paths only; no cd, no git stash, no pkill -f / pgrep -f; no sub-agents; scratch files
none needed; no path outside the repo touched. Commits named-path (no git add -A), no Co-Authored-By /
Claude-Session / Assisted-by lines; FIX-REPORT.md committed with -f per the shared git-dir's exclude (line 43 names
it, as it names every branch's REPORT); nothing pushed - the manager's job.