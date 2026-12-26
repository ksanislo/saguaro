# shared-openings-gl-142 - REPORT

Base: saguaro/q1-int-141l. CPU only: no card run, no engine started, no GPU test binary run.
The model-host (Glimmer) part of docs/research/SHARED-OPENINGS.md section 6, and no other part:
a request may name the end of a long document inside its first user message; the host keeps
the state there as a shared opening, reusing the root path the system prompt already uses.
The Store, `save_root`, `find_root` and `mount_root` are unchanged.

## What changed

Steps 1-3 (commit 353003b0a5):

- `runtime/conv/include/saguaro/conv/root.hpp:35` - `conv::root_cut(prompt, turn, min_root, cut)`:
  the named cut, kept only past the leading run's end (`root_scan` at `min_root` 1), before the
  last turn boundary, and at or past `min_root`; else -1. Pure, so the tests pin it directly.
- `runtime/sched/include/saguaro/sched/host_loop.hpp:72` - `HostConfig::root_doc`, off by default.
- `runtime/sched/include/saguaro/sched/host_loop.hpp:94` - `Submit::root_doc = -1` (none named).
- `runtime/sched/src/host_loop.cpp:495` - `HostLoop::open` tries `root_cut` when the switch is on
  and a cut is named; on any failure today's `root_scan` stands. The existing picture rule
  (`host_loop.cpp:499`, a shared opening holds no picture) applies to a named cut as to any root.
  Same rows are read either way: a mount copies the state read at exactly `[0, cut)`, and the
  chat reads on from `cut`; rounding is only that of the shared opening already in use.
- `runtime/serve/src/engine_server.cpp:245` - the bgen k=v `root_doc` (integer, >= 0) becomes
  `Submit::root_doc`; anything else is no cut. The wire codec is unchanged: `root_doc` rides the
  existing `sampling` k=v table, so old hosts ignore it and old servers never send it.
- `app/model_host/host_main.cpp:109,171,297,1003` - `--root-doc`, the `--settings-file` key
  `"root_doc"`, passed to `HostConfig`, with one load line saying it is on when it is.
- `serve/model_host.py:81,501` - config `"root_doc"` becomes `--root-doc`; a request's sampling
  `_root_doc` is sent as the bgen k=v `root_doc`. `NEW_FLAGS` gains `--root-doc` (0 values) so an
  older host is not started with it. `tools/test_cfg7_completeness.py:314` pins the new key.
- `docs/models/glimmer.md` - "Shared openings" section: the setting, its checks, off until
  measured, and the card test below.

Step 4 (commit d327437a65):

- `runtime/sched/include/saguaro/sched/host_loop.hpp:208` - `Row::root_tried`; a shared opening's
  copy that fails (too little memory for it, or a failed copy) is not waited on and not re-tried:
  `runtime/sched/src/host_loop.cpp:630` falls through and reads as today. (Before this, a short
  mount held the row; the plan's "too little memory for the copy (then read as today)" is now
  literal, for system roots as for named cuts.)
- `app/model_host/tests/host_loop_test.cpp` - `root_doc_cases` (both seats), plus a
  `Gate::alloc_budget` fault switch; `serve/test_model_host.py` - `root_doc` in `host_args`.

## Tests run (CPU only, one module at a time)

- `host_loop_test` (built in `scratch/build-cpu`, host seat + gpu::fake device seat): **OK**,
  0 failures - including the new `root_doc_cases`: `root_cut`'s checks; chat 1 reads the
  document (`reused == 0`, `roots == 1`), chat 2 and a third chat mount exactly the cut
  (`reused == 84`, tokens equal to `toy::toy_greedy`, prefill delta = prompt - cut), a
  document differing in its last token shares nothing (`roots == 2`), another document gets
  its own root, the switch off reverts to the system opening (42), a cut below `root_min` or
  at the last turn boundary falls back to the scan, donor gone first (resident 1, parked) and
  sharer gone first both leave the other chat and the root usable, the first chat saved
  meanwhile is taken from its file after a restart, too little memory for the copy reads as
  today (`reused == 0`, `root_uses == 0`) and a failed copy likewise, and two chats at once
  read the document once.
- `serve.test_model_host.HostArgsTest` + `OlderHostTest`: **3 tests OK**.
- `tools.test_cfg7_completeness`: **15 tests OK**.
- CUDA: `saguaro_host` built with `nvcc` 13.1, `-DCMAKE_CUDA_ARCHITECTURES=75`, `-j 6`: **rc 0**
  (the first configure attempt at sm_61 was refused by nvcc 13.1 - "Unsupported gpu
  architecture 'compute_61'" - so 75, the T4's, was used). No GPU code was run.
- HIP: **no check needed, none run.** No changed file has a HIP or CUDA part (no `.cu`/`.hip`
  file changed; the changed headers are included only by C++ TUs - `host_loop.cpp`,
  `host_main.cpp`, the host tests, and `models/glimmer/tests/glm_draft_loop.cpp`).

## Step 5 - the card test (named, not run)

`shared-openings-gl-142 card test`: Glimmer, greedy, one card, four chats each beginning with
the same 20,000-token document and a different short question, run once with `--root-doc` off
and once with it on (same pack, rows, chunk, sampling). Measure time to first answer for the
second, third and fourth chats and the tokens read (the host's per-slot done lines and the
"a new chat takes N tokens of a shared opening" line). Pass: with it on, the three later
chats read only their questions (about 20,000 fewer tokens each) and their answers are
identical to the off run. Until it passes on a card, `--root-doc` stays off. A driver that
sets `_root_doc` is needed for it - see open questions.

## Open questions

- Who names N: nobody does yet. This step only honours a named cut; the server-side resolver
  (the research doc's follow-up - hash prompts to find the shared prefix, or a client mark)
  is not built, so no shipped path sets `_root_doc`. The card test needs one.
- A host "do not re-park the mounted prefix" rule (the engine's `pin_sibling`) is still
  missing: each mounting chat holds its own copy once parked or saved, as today.
- `kMaxRoots = 8` (unchanged): enough for one agent's fan-out, or should it follow
  `keep_bytes`? Glimmer's per-token `kv_global` cost needs the pack geometry to price.
