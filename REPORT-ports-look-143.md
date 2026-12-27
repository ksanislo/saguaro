# REPORT-ports-look-143

ports-look-143: what a new family needs from the shared host, read from the two that work. Base
saguaro/q1-merge-142c (branch head f0959635ef). Review and docs only, CPU only; ref/RULES.md binds.

## What changed

- `docs/design/NEW-FAMILY.md` (new, 191 lines, the plan's 200-line cap): the guide for moving a model
  onto app/model_host, written from models/glimmer and models/nemochonk and the host itself.
  Sections: the seat (registry, describe/factory); the files a family has and why; every method of
  include/saguaro/model/model.hpp with when the host calls it, on which thread, what it must never do;
  the order of start, plan, bind, read, step, save, give-way, stop; the checklist of every place a
  family is named outside its folder (CMake, app/model_host, families/, serve/, saguaro.py, tools/,
  configs/, docs/) with file:line; the tests a family must have; the two families' differences listed
  without a reason. Every statement checked against the code and cited file:line.

## Files

- docs/design/NEW-FAMILY.md (added, committed 4969a1aa33).

No code, CMake, config or doc outside that file changed.

## Tests run and their results

None. The plan is review and docs only and names no test module; the run rule is to run only the test
modules the plan names, so nothing was run. The change is a new markdown file: no build, no HIP check
(the change has no HIP part - nothing to compile), no CUDA build, no GPU use of any kind. No GPU tests
were added or changed, so none are left to the manager beyond the existing `<family>-device` labels.

## Open questions

1. ref/ARCH-saguaro.md - the interface's charter, cited by every header in the tree - is not in this
   worktree (ref/ holds RULES.md, forced-paul.out, gguf-headers-nemochonk.md). NEW-FAMILY.md cites the
   code instead. If the guide should carry ARCH citations, the charter has to land in ref/.
2. Section 7 lists the two families' differences without attributing reasons, as the plan asks. Which
   of them are deliberate (and which should converge) is the manager's call; the doc names no reason.
3. runtime/experts/src/residency.cpp:498-499 reads nemochonk's expert-profile file format by name. A
   new MoE family needs either a generic format or its own reader there - a decision, not a blocker.
4. The host's automatic K/V-window rule (resolve_window, host_main.cpp:542-582) applies only to a
   family with caps.kv_host_tier and a placement (:551-552); a family without a host tier keeps every
   cell in VRAM. Stated as fact in the doc; whether that is the right default for a new family is the
   manager's.

No BLOCKED.md: every step of the plan was done here.