# PLAN-l9.md - L9: Ling-3.2-air `--parallel` (several conversations at once) - step plan

Goal (PLAN-l9-ling-parallel.md section 5): maya-ling becomes the last NVIDIA engine with `--parallel`,
parity with GLM / DS4 / MM3 / IK2 / QFN: per-conversation K/V on the elastic reservation
(src/ling/ling_elastic.hpp - the drafter's span per conversation too), decode steps over the live
conversations, `READY ... multi=<n>`, PAUSE / keep per request id as serve/server.py sends them
(`rid=<id>` on GEN, `T/PP/DONE/ERR <rid>`, `STOP <rid>`, `PAUSE <rid> [keep]`), setup writing
`--parallel` where memory allows (tools/ling_fit.py, saguaro.py), and `new_read=` / `read_ms=` on
the PP lines. The solo path stays exactly as today when `--parallel` is 1. No GPU is touched here:
CPU tests only, the build and the card smokes go to the manager's list in the report.

Step 0 (ref/): the parity re-audit REPORT-a2-parity-127.md lives in another worktree
(/data/llm/saguaro-q1-a2-parity-127/) - this run may not read or copy outside its own worktree, so
the copy is SKIPPED; the wire facts it maps were read directly from serve/server.py instead
(READY words :1720-1743, _route :1927, _generate_multi :2575, pause/stop :2736-2758).

Step 1: src/ling/ling_serve_wire.hpp - the control-line rule grows the multi forms:
`STOP <rid>`, `PAUSE <rid>`, `PAUSE <rid> keep` (rid 0 = every request; `PAUSE keep` stays solo).
tests/ling_unit_test.cpp section 9 extended; the test built and run on CPU (CI line, workflows/tests.yml).

Step 2: src/ling/ling_elastic.hpp - the reservation grows per-conversation spans:
`reserve_span(ctx, ..., n_conv)` lays out n_conv whole per-conversation spans (2 regions a MLA layer +
the drafter's pair per conversation), plus `region_of(span, conv, layer_pair)`; the old single-span
call form keeps its exact output. Unit test section added to ling_unit_test.cpp, run on CPU.

Step 3: src/ling/ling_model.hpp / ling_model.cu - the conversations.
- Options::parallel (default 1; the solo default keeps every code path as today).
- Refused at load: --parallel > 1 without elastic KV, with --tp, or over more than one GPU (said lines).
- The elastic K/V reservation takes n_conv spans (ling_elastic step 2); an ElasticRegion names its
  conversation; the backing calls (kv_back_gpu / kv_unback_gpu / kv_conv_advance / reset and the
  restore's back) back ONE conversation's regions when multi - the bound one - and every region as
  today when solo.
- Per-conversation state: its own device buffers for every KDA layer's state / conv_state, the MTP
  block's state / conv_state / hring, per-conversation drafter KV; host-side per-conversation:
  rope level / delta, conv_hi_ / conv_mrope_, the drafter's mtp_tokens_ / mtp_done_ / prompt-hidden ring.
- `conv_count()`, `conv_bound()`, `conv_bind(s)`: swap the bound conversation's host state and repoint
  every affected pointer; the CUDA graphs go per conversation (a slot's graph is captured on its
  first steps under its own bind; solo uses slot 0 exactly as today).
- save_kda_snapshot / restore_kda_snapshot act on the BOUND conversation unchanged (their pointers are
  the bound one's); conv_backed tracking per conversation so a switch never unbacks another's rows.

Step 4: src/ling/ling_main.cu - `--parallel N` on the command line + usage line, and the solo PP
lines carry `new_read=` / `read_ms=` (QFN's meaning, as DS4/MM3/GLM/IK2 already do: this read's own
tokens from where it started, this read's own running time; appended key=value behind the unchanged
positional fields). serve/test_server.py's MayaOwnReadFields pin and serve/test_priority's format pin
follow; CHANGELOG entry.

Step 5: src/ling/ling_main.cu - the multi serve loop (`if (multi)`, the solo loop below untouched):
reader sets per-rid stop/pause flags (step 1's rule); GEN/GENI carry rid=<id>; every own line tags
`<rid>` after its keyword; READY says `stop pause multi=<n>` (+ `keepread` where restore points
exist); a request binds a conversation (the idle one whose state its prompt reuses the most, else an
empty one, else the least recently used - set aside first); prompt reads go in pieces between the
answers' steps (a piece ends prefill at its macro-block budget; the model stands at the block
reached, so the next piece continues the read - the same boundary an interrupted-and-kept read
resumes at); every live request gets its decode step per round (its own drafter rounds alone; the
switch is pointer swaps, no state copies); PAUSE / STOP per rid end one request with the state kept
as solo keeps it; DONE per request; a bare STOP ends every one; conversations give their backing
back to the elastic pool when idle and the pool asks. Solo (--parallel 1) keeps today's loop verbatim.

Step 6: tools/ling_fit.py - `max_parallel(vram_gbs, ctx, kv, ...)` and `parallel_note(...)`: the
conversations a machine backs (each one's KV at full context on top of the trunk plan, elastic
give-way noted), used by saguaro.py. tools/test_ling_fit.py extended (CPU).

Step 7: saguaro.py - Ling joins PARALLEL_FAMILIES; check_parallel knows it; the setup / start path
writes `--parallel N` where ling_fit says the memory allows (refused with a line where it does not);
docs/LING.md + docs/AMD wording and the Models-page places follow. tools/test_setup_ling.py extended.

Step 8: re-extract serve/qfn_engine.py ONLY if engines/qfn/serve/server.py was edited (expected: it
is not touched - serve/server.py already drives multi engines generically, the M1 precedent).

Step 9: CPU runs (one module at a time): tests/ling_unit_test.cpp (g++ CI line), serve/test_priority.py,
serve/test_server.py, serve/test_multi.py, serve/test_fair.py, serve/test_lost_read.py,
tools/test_ling_fit.py, tools/test_setup_ling.py, py_compile of the touched Python. No GPU, no server
starts. GPU work for the manager: the CUDA/HIP builds, the engine smokes listed in the REPORT.

Step 10: REPORT-l9-ling-parallel.md committed: what changed, files, tests + results, GPU list,
open questions (batched decode steps vs the serialized round-robin first cut, per-conversation graph
capture cost, the give-way policy numbers, elastic YaRN with several conversations).
