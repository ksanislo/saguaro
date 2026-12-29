# REVIEW-RESULT-changelog3-144 (re-review after FIX-FIRST)

MERGE

Verdict: MERGE - the previous review's FIX-FIRST (finding 1: docs/SETTINGS.md's `--pack-info` row on the moved-pack
path) and its nit (nit 2: CHANGELOG's Ling bullet pairing the 18.00 GiB VRAM booking with the 12.65 GiB RAM store)
are both done and verified against the code and the record, none declined; the full diff 2be18c7dea..HEAD
(46c2c3632d, 7990f47767, 6e59067dff, 9e5f386b18, b96c911fbd, 086b1eb959) is docs only - CHANGELOG.md,
docs/SETTINGS.md, docs/design/LING-ON-HOST.md, REPORT-changelog3-144.md, FIX-REPORT.md - and carries no new
finding. FIX-REPORT.md's own citations all check out (listed below).

Rules checked: none touched (docs-only change, no code, no switches, no engines; plans/arch-next/SPEC-saguaro.md
absent, verified - ref/RULES.md and D-069 checked instead)

## The two fixes, verified

1. **Finding 1 (previous FIX-FIRST) - done, commit 9e5f386b18.** docs/SETTINGS.md:1879's `--pack-info` row now
   splits the two cases: "A pack whose model folder was moved still reads perfectly: each file is taken beside the
   pack by name and size (as GLM's pack always did) and a line says the load reads them there; a pack whose weights
   were cleaned up still reads perfectly and only fails at the load: it is called a `DEAD PACK` here." The code
   backs every clause: `pack_weights_file` (include/saguaro/core/pack_model_dir.hpp:37-50) takes the file from the
   named folder where it is, else the pack's parent's copy by name and size (`need` bytes at least), and is used by
   pack-info itself (src/ds4/ds4_packinfo.cpp:441) and by the three engine readers (src/ds4/ds4_model.cu:504,
   src/mm3/mm3_pack.hpp:95, src/hy4/hy4_pack.hpp:150); pack-info's warnings say exactly that ("model_dir ... is not
   there (moved, or cleaned up): the load takes the files from the pack's folder's parent where it has them",
   ds4_packinfo.cpp:430-431; "N of the M files taken from ... beside the pack ... - the load reads them there",
   :463-466); `DEAD PACK` is printed only when files are missing or short (:626-633), so a moved folder's pack
   still exits 0 ("the pack can load (warnings above)"), while a cleaned-up pack fails at the load. "As GLM's pack
   always did" is the header's own claim (pack_model_dir.hpp:6-7). The report's untrue claim is corrected in the
   same commit: REPORT-changelog3-144.md:42-44 now names the row as the one place the moved-pack path is mentioned
   and says it stood wrong.
2. **Nit 2 - done, commit b96c911fbd.** CHANGELOG.md:83-87's Ling bullet now reads "it booked 18.00 GiB of expert
   cache on the card and a 26.51 GiB RAM store that left the chats 0.49, where the engine's RAM store took 12.65
   and 14 were free" - the card booking and the RAM ask are named apart, so no VRAM-cache-vs-RAM-store pairing
   remains. All four figures are the record's own (REPORT-ling-plan-figures-144.md at c6ba82f57b, lines 5-9: the
   plan's "expert cache 5825 of 20480 slots (18.00 GiB)" and "RAM store up to 26.51 GiB, 0.49 GiB ... stays for the
   conversations" against the engine's "a RAM store of 12.65 GiB" and "0.5 GiB of RAM where 14 GiB were free"; the
   before/after table at :89-90 agrees). The bullet's first sentence ("priced every cache slot at the largest
   expert and asked the room for every expert up front") matches the table's "ling before" row.

## Re-verified independently this round (the prior round's checks, re-run)

- The four switches are all off by default (CHANGELOG.md:63 "Four switches, all off until measured"):
  `SAGUARO_HOST_READ_JOIN` (app/model_host/host_main.cpp:1329, `v && v[0] == '1'`), `SAGUARO_HOST_POINTS`
  (models/glimmer/glm_spec.hpp:185-186 and models/nemochonk/model/nc_spec.hpp:243-244, same gate),
  `SAGUARO_READ_STOP_LAYER` (models/qfn/qfn_read.cpp:98, `atoi != 0`), `SAGUARO_HY4_HOST_JOIN`
  (models/hy4/hy4_spec.hpp:451-454, `atoi(e) == 1` only) - and the lead's "the switches off by default, the fixes
  on" (CHANGELOG.md:17-18) is right because the ik2 give-way is on by default
  (src/ik2/ik2_main.cu:13263, gate `!v || !*v || std::atoi(v) != 0`).
- Hy4's joined-pass bullet (CHANGELOG.md:72-73): the drafter clause matches models/hy4/hy4_family.cpp:188-191 and
  the comment at hy4_spec.hpp:447-450 ("with the drafter on the step's rows run one after the other whichever is
  on - the engine's forward_rows refuses the drafter's hring").
- Inkling bullet (CHANGELOG.md:77-82): `SAGUARO_IK2_HOST_GIVE=0` the way back matches the gate above; the 73K/49K,
  4.7 GiB and 17 + 17 figures are docs/design/IK2-ON-HOST.md's own Measured table (:294-298), and the doc's "on
  unless `0`" (:45) matches.
- Late-prompt bullet (CHANGELOG.md:91-93): the family list "GLM, DeepSeek, Hy4, MiniMax, Inkling, Glimmer and
  NemoChonk as Ling and Qwen did" is 52ab29b65c's message verbatim.
- Server-waits bullet (CHANGELOG.md:106-110): serve/model_host.py:301 (`PLACE_S = 120.0`), :451 `_activity`, :464
  `_worked`, the life check and the end at :643-666; 76a9dd0b28's message carries the before-behaviour.
- Moved-pack bullet (CHANGELOG.md:111-113): pack_model_dir.hpp:37 as above.
- Turn-reuse bullet (CHANGELOG.md:128-133): the six families and "DeepSeek and Hy4 stay as they were: without
  tools their templates drop earlier thinking" are 1abee3f3ea's message verbatim; Qwen is c648f3bfb1's; the
  22-26 / 75-128 figures are the plan's own P40 measurement (no commit carries them - the report's open question 1,
  the manager's to answer, not blocking: the plan names them).
- Saved-chats bullets (CHANGELOG.md:149-155): the start check is runtime/conv/src/store.cpp:1965-1974
  (`Store::start_room`, one line with the count and the GiB freed) on the host's first turn
  (runtime/sched/src/host_loop.cpp:331-338, "never a chat in use"); "0 tokens" is d6474eb9e6's (its message);
  the re-setup cap is saguaro.py:14255 (`session_cap_kept`, cd19cc8837's message). All three commits verified
  ancestors of merge 903c2b62df (`git merge-base --is-ancestor`).
- Step 2's doc fixes: docs/SETTINGS.md:2684's `--session-dir-gib` row names the start check (matches the code
  above); docs/design/LING-ON-HOST.md:65-71's RAM paragraph matches models/ling/ling_spec.hpp:674-681,
  runtime/mem planner.hpp:245-260 and app/model_host/host_plan.hpp:490 (verified the prior round, unchanged since).
- The env side: `SAGUARO_IK2_HOST_GIVE` allowlisted (config/env_reads_allow.txt:2025) and generated
  (serve/env_switches.py:1184); `SAGUARO_HY4_HOST_JOIN`'s read is in models/hy4, outside the scanner's TREES
  (tools/gen_env_switch_table.py:23 - `src`, `engines`, `models/qfn`, `runtime/mem`), so no allowlist line and no
  SETTINGS.md row, per ref/RULES.md 12-28 and hy4-joined-144's own routing.
- FIX-REPORT.md's citations: every one checked - pack_model_dir.hpp:37, ds4_packinfo.cpp:441/:430-431/:463-466/
  :626-631, ds4_model.cu:504, mm3_pack.hpp:95, hy4_pack.hpp:150, and the CHANGELOG figures against
  REPORT-ling-plan-figures-144.md.
- Brief's standing checks: no locks/threads/stdout interleaving (no code); no generated file changed (the diff
  touches no serve/ file - serve/qfn_engine.py and serve/env_switches.py untouched); no paths outside the repo, no
  secrets in the diff; D-069 clean - the card names (Tesla P40, Tesla T4, RX 9070 XT) are measurement settings on
  existing lines and the plan's own figures, no decision by a card's product name.

## Plan conformance

| Plan item | Status |
|---|---|
| 1. CHANGELOG.md's 1.4.4 section: the eight named items (host-slow-read 76a9dd0b28, ik2 give-way 078611112f, Hy4 joined pass 449b225fcf, late prompt 52ab29b65c, moved pack folder b94058aabe, turn reuse c648f3bfb1 + 1abee3f3ea, session cap from the start 903c2b62df with its merge's siblings 3caf8f4fae/d6474eb9e6/cd19cc8837, Ling's plan 2be18c7dea), each read at its commit, nothing the code does not do; the lead's "all off" fixed | done (46c2c3632d; nit 2's rewording b96c911fbd) - every line present and verified against its commit message and the code at HEAD, this round re-run independently |
| 2. docs/SETTINGS.md and docs/design/*-ON-HOST.md: each of those items stands as the code is; fix what is wrong or absent | done (7990f47767 for LING-ON-HOST.md's RAM paragraph and the `--session-dir-gib` row; 9e5f386b18 for the `--pack-info` row - the prior round's finding 1) - the report's "already standing" claims (IK2-ON-HOST.md, HY4-ON-HOST.md, the env side) re-verified above |
| REPORT-changelog3-144.md: line -> commit | done (6e59067dff; its untrue "no doc mentions the moved-pack path" claim corrected in 9e5f386b18) - the map's rows check out against the code and the commits |
| (prior round's FIX-FIRST) finding 1 and nit 2 fixed, none declined (FIX-REPORT.md) | done (9e5f386b18, b96c911fbd, FIX-REPORT.md in 086b1eb959) - both verified against the code and the record above |

No test changed from "answered" to "refused/fails"; no weakened assertion (no test touched). No item deferred.
Pushing is the manager's job - the branch's six commits are here; not a finding.

## Findings

None new. The previous round's finding 1 (FIX-FIRST) and nit 2 are both fixed and verified; nothing in the diff
stands wrong against the code or the plan.

## Build / test duty

The diff touches no C++/HIP/CUDA file - no HIP syntax check is owed and no CUDA build is owed, nothing deferred.
The plan names no test module, so none was run; no GPU of any kind was used by the coder or by me (no card test, no
engine, no nvidia-smi/rocm-smi).

## GPU tests left to the manager

None: the change is docs only; no card run is owed by it.

## Open questions (the manager's, unchanged from the report, none blocking)

1. The turn-reuse P40 figures (22-26 against 75-128) ride on the plan's own measurement; no commit in the tree
   records them.
2. `SAGUARO_HY4_HOST_JOIN` sits outside the env scanner's TREES (models/hy4); hy4-joined-144 routed the TREES
   extension to the manager.
3. The lead's wording ("the switches off by default, the fixes on") is the coder's; the section is the manager's to
   phrase.

Review written and committed alone (REVIEW-RESULT.md, named-path -f past the shared git-dir's exclude the way every
prior review commits it); no code edited; worktree-contained; relative paths only; no cd, no git stash, no pkill -f
/ pgrep -f; no sub-agents; scratch/ unused (nothing to stage); no Co-Authored-By / Claude-Session / Assisted-by
lines; no git add -A; nothing pushed.