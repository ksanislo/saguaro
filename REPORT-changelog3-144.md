# REPORT-changelog3-144: the 1.4.4 notes and docs brought to what came in after 7c73ae19f8

Base: saguaro/q1-int-144 (tree at 2be18c7dea). ref/RULES.md binds. Docs only: no code, no card, no build.

## What changed, and the line -> commit map

Step 1 (commit 46c2c3632d, CHANGELOG.md only). Every plan item, each read at its commit (`git show --stat` +
message, and the merge's side commits where the plan named a merge) before writing:

| CHANGELOG 1.4.4 line | commit | where the figures come from |
|---|---|---|
| lead: "the switches off by default, the fixes on" (was "all off by default") | 078611112f | the ik2 give-way is on by default; the lead claimed all off |
| Four switches (was Three): `SAGUARO_HY4_HOST_JOIN` | 449b225fcf | models/hy4/hy4_family.cpp:174-188, hy4_spec.hpp:451 (`join_on()`); off until measured; the drafter's rows run one after the other (the engine's `forward_rows` refuses the drafter's hring) |
| Faster, Inkling bullet extended: the cache gives way as the chats grow, on by default, `SAGUARO_IK2_HOST_GIVE=0` the way back; the 73K/49K P40 figures | 078611112f | src/ik2/ik2_main.cu (the gate `!v || !*v || atoi != 0`); the figures are the commit's own Measured table in docs/design/IK2-ON-HOST.md (4.7 GiB given, 17 + 17 tok/s) |
| Faster, new: Ling's memory plan books what Ling uses; 18.00 vs 12.65 GiB, 0.49 vs 14 GiB free | 2be18c7dea | REPORT-ling-plan-figures-144.md's own P40 figures; the code: models/ling/ling_spec.hpp:675-681, runtime/mem planner.hpp:245-260 |
| Faster, new: a short prompt during a long read is read first, on every engine (the seven named as Ling and Qwen did) | 52ab29b65c | the merge message's own family list; `reads_yield` on the seven families, host ordering only where the smallest block has no first-block guard |
| Fixed, new: the server waits for a model host that shows life; the fixed 120 s end and the reload | 76a9dd0b28 | serve/model_host.py (`_activity` / `_worked`, `PLACE_S` 120.0, the heartbeat); the 2ba72b7b1f commit message's own before-behaviour (quit, SIGTERM, SIGKILL, 140 GB loaded again) |
| Fixed, new: a DeepSeek, MiniMax or Hy4 pack finds its model files beside it when the folder was moved | b94058aabe | include/saguaro/core/pack_model_dir.hpp (`pack_weights_file`, name + size beside the pack, as GLM's pack always did) |
| Fixed, the turn-reuse bullet widened: Qwen + Ling, Inkling, GLM, MiniMax, NemoChonk, Glimmer; the P40's 22-26 against 75-128; DeepSeek and Hy4 stay | c648f3bfb1 (Qwen), 1abee3f3ea (the six) | serve/model_host.py, serve/qfn_engine.py; the 22-26 / 75-128 figures are the plan's own (the manager's P40 measurement - no commit in the tree carries them); "stay as they were" is 1abee3f3ea's message and REPORT-turn-reuse-families-144.md's step-1 table |
| Saved chats, new: the size limit holds from the start | 903c2b62df (3caf8f4fae) | runtime/conv/src/store.cpp:1965 (`Store::start_room`, the one line's count and GiB), runtime/sched/src/host_loop.cpp:334 (the host's first turn; never a chat in use) |
| Saved chats, new: the leaving line no longer says "0 tokens" for a file-holding chat | 903c2b62df (d6474eb9e6) | the merge's side commit; the file's size and "holds no tokens of its own" |
| Saved chats, new: a re-setup keeps the cap the config before carries | 903c2b62df (cd19cc8837) | saguaro.py's `session_cap_kept` (keep_args on `--session-dir-gib`) |

The plan named 903c2b62df for the size limit; that merge carries three commits (3caf8f4fae, d6474eb9e6, cd19cc8837)
and all three are now in the notes, each a line of its own above.

Step 2 (commit 7990f47767). Each of the eight items checked against the code in docs/SETTINGS.md and
docs/design/*-ON-HOST.md; two places stood wrong or missing, both fixed:

- docs/design/LING-ON-HOST.md's RAM paragraph described the pre-fix grant ("the plan grants what the guaranteed
  chats' state leaves ... lets the chats hold only the rest"). The code since 2be18c7dea: the ask is every expert at
  its real size (the ceiling), the grant is the out path past what the cards hold (planner.hpp:245-260,
  ling_spec.hpp:675-681), and the chats are planned with the room the granted experts leave (`chats_room`,
  host_plan.hpp:490). Rewritten to that.
- docs/SETTINGS.md's `--session-dir-gib` row missed the model host's start check (903c2b62df): a folder over the cap,
  or on a disk under its reserve, sheds its old files at the start, in the write's own order, one line with the count
  and the GiB freed (store.cpp:1965, host_loop.cpp:334-337). Sentence added.

Checked and already standing, no change needed: IK2-ON-HOST.md (078611112f updated it - "on unless `0`" at :45, the
Measured table at :294ff, the card-test commands name `=1` explicitly, harmless); HY4-ON-HOST.md (449b225fcf updated
it - :20, :81, :101 match `join_on()`); no doc mentions the slow-read wait, the late prompt or the turn reuse, so
none stands wrong on them. The moved-pack path is mentioned once - SETTINGS.md's `--pack-info` row - and that row
stood wrong (a moved folder's shards are taken beside the pack and the pack loads; only a cleaned-up pack is a
`DEAD PACK`); split into the two cases per REVIEW-RESULT's finding 1. The env side: `SAGUARO_IK2_HOST_GIVE` is allowlisted
(config/env_reads_allow.txt:2025) and in the generated serve/env_switches.py; `SAGUARO_HY4_HOST_JOIN`'s read is in
models/hy4, outside the scanner's TREES (tools/gen_env_switch_table.py:23), so it carries no allowlist line and -
not read by serve/ or saguaro.py - no SETTINGS.md row, per ref/RULES.md 12-28 and hy4-joined-144's own report.

## Files changed

- CHANGELOG.md (step 1)
- docs/design/LING-ON-HOST.md, docs/SETTINGS.md (step 2)

## Tests run and their results

None: the plan names no test module, and the diff is docs only - no C++/HIP/CUDA file, so no HIP syntax check and
no CUDA target is owed, nothing deferred; no CPU test module named, none run. No GPU of any kind: no card test, no
engine, no nvidia-smi/rocm-smi. No card run is owed by this change; the card runs the eight items' own branches
listed for their managers stand where they were.

## Open questions (the manager's)

1. The turn-reuse P40 figures (22-26 against 75-128) ride on the plan's own measurement; no commit in the tree
   records them. If the notes should cite a repo record, the measurement needs one.
2. `SAGUARO_HY4_HOST_JOIN` sits outside the env scanner's TREES (models/hy4); hy4-joined-144 routed the TREES
   extension to the manager and this plan did not change that - the switch is documented in HY4-ON-HOST.md only.
3. The lead's new wording ("the switches off by default, the fixes on") is mine; the section is the manager's to
   phrase.

Committed with -f per the branch's standing pattern (the shared git-dir exclude names REPORT-changelog3-144.md,
ref/RULES.md 12-28, and the plan names this report as the deliverable); named-path add, no git add -A, no
attribution lines, nothing pushed. Worktree-contained; relative paths only; no cd, no git stash, no pkill -f /
pgrep -f; no sub-agents; serve/qfn_engine.py not touched.