# REPORT - job 142, shared openings

Changed: wrote `docs/research/SHARED-OPENINGS.md` (199 lines, limit 200) - what the Qwen engine
shares (checkpoints, borrow, pin=N) and where it cuts; what the host does today (root_scan,
save/find/mount_root); what a cut inside the first user message needs (a named N + a `Submit`
field; the Store needs no change); per-model state sizes; RAM/VRAM costs; a small first step
(`--root-doc`, default off) and its CPU test. No code changed, no build, no card run (document-
only task, per PLAN). Tests run: none - the proposed test is `app/model_host/tests/host_loop_test.cpp`,
named in the doc as the next step. Open questions: who names N (client/server/setting); NemoChonk
Flash's per-cell figure; `kMaxRoots = 8` sizing; Glimmer's pack-dependent `kv_global` cost.
