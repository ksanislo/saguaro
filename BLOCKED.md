The scope of PLAN-setup-start-144 item 4 - whether "After ANY download" requires the family's header check for all
eight model families or only the plan's two issue families (NemoChonk #67, Inkling 2 #70) - is a decision only the
manager can make, so the branch is held FIX-FIRST until it is settled.

Why: the coder implemented item 4 for NemoChonk (nemochonk_header_check, saguaro.py:18472) and Inkling 2
(ik2_header_check, saguaro.py:16958), noted GLM already reads its architecture after download, and noted Glimmer is
the separate glimmer-files-144 job - but deferred the six further families that download model files (qwen4/qfn, ds4,
ernie, hy4, ling, mm3) as "follow-up work, not in this plan's list" (REPORT-setup-start-144.md:90-94, :180-182). The
plan's item 4 says "After ANY download the setup reads the file's header with the family's own check before it writes
the config" (PLAN-setup-start-144.md:14), and it carves out Glimmer by name - a family that is not in this plan's
issues at all - which only makes sense if the author was enumerating every family's download and excluded Glimmer
alone. On that face the six are in scope, and a deferred required item is FIX-FIRST whatever the reason
(REVIEW-BRIEF.md:11).

The coder's counter-argument is technically sound and is why this is a scope question rather than a plain miss: the
header check runs after the sha256, so it can only catch a file that is the correct published bytes yet still cannot
start - exactly #67's split shard (published, sha256-valid, refused by the one-shard loader) and #70's zstd pack
(published, sha256-valid, refused by a zstd-less engine). For the six families the published files start, and sha256 +
file_incomplete already cover a cut or damaged download, so a header check there would always pass. Whether the author
meant the check for six families where it adds nothing over the sha256 is a scope/intent call the coder resolved
alone; it is not mine to enforce or to wave through.

What I tried: read the whole diff (b707ee98bb..HEAD); re-ran all twelve test modules the report names under
/opt/llm/saguaro/.venv/bin/python, one at a time, all OK; confirmed each of the six deferred families does download
model files (qwen4_files_step saguaro.py:15126, ds4_model_step :11884, ernie_model_step :12536, hy4_model_step
:16510, ling_model_step :17741, mm3_gguf_model_step :12985) and does have a family load-time check that could be
mirrored the way nemochonk/ik2 were (ds4 "DSE1" pack magic, models/ds4/ds4_pack.hpp:85-89; hy4 general.architecture,
models/hy4/hy4_spec.hpp:40-42; ling general.architecture, models/ling/ling_spec.hpp:144-145) - so the deferred work is
implementable, not blocked on a missing tool, file or access.

What would unblock: the manager confirms the intended scope of item 4, either (a) "ANY download" means all families,
and the coder extends the header check to qwen4/qfn, ds4, ernie, hy4, ling, mm3, mirroring each family's own load-time
check as was done for nemochonk/ik2; or (b) item 4 covers only the issue families, and the plan is amended to record
that - in which case the coder's current implementation is complete and the FIX-FIRST lifts. Until the scope is
settled, item 4 cannot be marked done and the branch cannot merge. (A second, smaller item is referred to the manager
in REVIEW-RESULT.md F2: the Flash menu test changed from "answered" to "refused" because every Flash pack is a
three-shard split, so #67's filter refuses all of Flash - a real consequence of the plan but one the plan never states
outright, and Flash is unreachable in this release anyway.)