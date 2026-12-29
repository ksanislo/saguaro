# REPORT-host-late-prompt-144

A short prompt that arrived while a long read was under way waited for that read. The host already held the fix -
a least-left-first read ordering gated on `Model::reads_yield` (`host_loop.cpp:436` sorts on `decoding() ||
reads_yield()`, `:487` re-sorts on `beside || (reads_yield && >1)`, `:990` wires `ReadCtx::yield` from
`reads_yield`) - but the seven families left `reads_yield` at its default false (`model.hpp:652`), so during a pure
prefill the ordering never engaged. All seven now declare it; three also end the read at a block boundary on
`ReadCtx::yield`. `models/qfn` untouched (the reference); `models/ling` is the way ported.

## Step 1 - per family (capability before -> after)

`reads_yield` was false for all seven (default, `model.hpp:652`). None overrides `reads_together` (default 1,
`model.hpp:594`); `read_turn_ms` defaults 0 (`model.hpp:580`) except ik2. "Worst case" is what a late short prompt
waited for before this change.

| family | reads_yield (now) | reads_beside | read chunk | late-short worst case (before) |
|---|---|---|---|---|
| glm | true `glm_model.hpp:52` | engine!=null `glm_model.cpp:396` (stub false `:34`) | engine `prefill_chunk()` `glm_model.cpp:578` | the whole read under way; one call is one chunk, its kernels not interrupted `glm_prefill.cu:4654` |
| ds4 | `p_->bound` `ds4_runtime.hpp:41` (def `ds4_runtime.cpp:375`) | false (default) | engine `prompt_chunk()` `ds4_runtime.cpp:365` | the whole read; the engine's feed() stops on the stop flag only, not ReadCtx::yield |
| hy4 | true `hy4_family.hpp:30` | false (default) | kChunk=1024 `hy4_spec.hpp:27` (`hy4_family.cpp:52,82`) | the whole read; one call is one Tc block, run_row looks at the stop before the call `hy4_run.hpp:25` |
| mm3 | `engine_!=null` `mm3_runtime.cpp:246` | engine_ && stages_ `mm3_runtime.cpp:341` | engine `chunk()` `mm3_runtime.cpp:239` | the whole read - measured: a 200-token prompt in a 6K read waited 34 s on two T4 (plan preamble) |
| ik2 | true `ik2_model.hpp:59` | false (default) | geo_.chunk `ik2_model.hpp:50` | the whole read; one call is one g_hchunk pass, in_passes reads its flag before the first pass `ik2_hosted_call.hpp:108`; turn 1000 ms `ik2_model.hpp:52` |
| glimmer | true `glm_model.hpp:82` | bound && read_rows>0 && graphs && !held `glm_model.cpp:2962,2703` | 4096, else 0 (no wide read) `glm_model.cpp:3033` | the whole read; the wide read ends at its call's end (no block to give way at) |
| nemochonk | true `nc_model.hpp:211` | false (default) | max_chunk*4 `nc_model.hpp:206` | the whole read; a read is several passes (`read_pass` `nc_model.cpp:2581`) |

With `reads_yield` false, `host_loop.cpp:990` left `ReadCtx::yield` null and `:436`/`:487` did not reorder during a
prefill, so a late prompt queued behind the read under way in arrival order - its first word waited for that read
(the `:487` comment: "a short prompt's last tokens wait for a long read's whole call"). With it true the host takes
the read with the least left first.

## Step 2 - what changed

All seven return `reads_yield` true (ds4 `p_->bound`, mm3 `engine_ != nullptr`, the rest literal true), so the
host's existing least-left-first ordering engages.

Three also check `ReadCtx::yield` at the block end where they already check the stop flag, so a read under way can
end inside a call, not only between calls. Each is guarded so `done` is never 0 - the host reads a stopped call with
`done <= 0` and no parts as a cancel (`host_loop.cpp:1169`):

- nemochonk - between the passes of `prefill()` (`nc_model.cpp:2625`); a pass is the smallest block (a whole pass
  over the streamed experts), and at least one has run by the check.
- glimmer - at each kReadSub(=16) walk's end in `do_prefill()` (`glm_model.cpp:2883`); the check needs `t0+m < n`,
  a walk remains, so the first has run.
- mm3 - at an engine-chunk boundary in `prefill()` (`mm3_runtime.cpp:275`) and the read-beside seat's `run_read_cb()`
  (`mm3_runtime.cpp:655`); the `a > 0` guard.

ds4, ik2, hy4 and glm take the host's ordering only. Their smallest block carries no first-block guard, so a yield
wired in could end a call at done 0 (a cancel): ds4's `set_yield` lacks Ling ReadFeed's `blk > 0` guard
(`ling_host_seam.hpp:51`); ik2's `in_passes` reads its flag before the first pass (`ik2_hosted_call.hpp:108`); hy4's
`run_row` looks at the stop before the call and one call is the engine's single Tc block (`hy4_run.hpp:25`); glm's
chunk prompt-path kernels are not interrupted (`glm_prefill.cu:4654`). The plan's "do not cut it smaller" leaves the
block to the engine; the engine's first-chunk guard is the follow-up that would let a read end inside a chunk.

## Step 3 - the test

`late_prompt_case` (`host_loop_test.cpp:2684`): a 600-token read under way in chunks of 100, and a 50-token prompt
arriving after two of its chunks. Asserts `order[0] == 1` (the short prompt's read is the next call - it went
first), `s[0].read` sorted and ending at 600 (the long one carries on, never starts again), `wrong == 0`, and both
chats answer as `toy_greedy`. Checked discriminating: with `LanedModel.yields=false` the order is `0 1 0 1 0 0 0`
and `order[0]==1` fails (host and device seat); with it on, `1 1 0 0 0 0 0`.

## Tests run

- `host_loop_test` (CPU, `scratch/build-cpu`): exit 0, 0 failed, both seats.
- CPU build of the model layer: nemochonk_model, glimmer_model, mm3_model, ik2_model, hy4_model, glm_model compile
  (nc_model.cpp, glimmer glm_model.cpp, mm3_runtime.cpp, and the glm/ik2/hy4 headers through their .cpp).
- CUDA build (nvcc 13.1, arch 75, `scratch/build-cuda`): maya-ds4's `ds4_runtime.cpp.o` and all six model objects
  rc 0. No `.cu` file touched, so there is no HIP part to syntax-check.
- `tools/check_env_ban.py`: clean (exit 0); no new `SAGUARO_*` read (reads_yield is a C++ override, not an env read).

## Switch (ref/RULES.md 7)

`reads_yield` is unconditional, Ling's way - the plan names porting `models/ling/ling_host.cu` prefill(), and Ling
(`ling_host.cu:448`) and QFN (`ba3ee8faaa`) declare it unconditionally too. Output is bit-identical: this is
scheduling only (the same tokens per conversation, a different read order), so there is no switch to gate and no KL
check. No new env read.

## Card test (for the manager)

No card run here (CPU only, per RULES). A card run must show: on two T4, MiniMax on the host, a 6K read under way,
a 200-token prompt sent mid-read - before, its first word took ~34 s; after, the short prompt is answered after at
most one engine chunk (mm3 ends the read at a chunk boundary on ReadCtx::yield), so first-word latency falls to
about one chunk's read time, and the long read finishes with identical tokens (bit-identical output). The long read's
own throughput must not degrade (its chunk count / speed kept, as the read-join invariant checks).

## Open questions

- ds4, ik2, hy4 and glm take host ordering only (between calls). For these a read that is one large call (glm's
  prefill_chunk, hy4's Tc, ik2's g_hchunk) still cannot end mid-call, so a late prompt waits for that call. Giving
  those engines a Ling-style first-chunk guard (`blk > 0`) would let ReadCtx::yield end a call inside it - the
  engine's job, and the plan's "do not cut it smaller" puts it there.
- Whether to gate reads_yield behind an env switch for a card measurement: not done (bit-identical, Ling/QFN
  precedent). Flagged in case an off-until-measured gate is wanted.