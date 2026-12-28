# REPORT-mm3-stages-144 - MiniMax on the model host: a prompt read beside answers, several stages at once (unit 6)

State 2026-12-28, branch `saguaro/q1-mm3-stages-144`, base b3bd9858e0. Four commits plus this report. No card, no model
start: CPU build and tests, and the changed files compiled (RULES line 4). `ref/RULES.md` binds.

## What is done

**Unit 6, behind `SAGUARO_MM3_STAGES=1` (only 1; off until measured).** With the switch off every path is today's, bit for
bit: `lanes()` 1, no reads beside, `begin()` is `decode()`, `landed()` / `read_landed()` true, `finish()` / `read_finish()`
nothing, `prefill()`'s body and the draft-only `settle()` as they were, the drafter's gate null. On, `bind()` says one load
line ("the engine's N stages run as the host's lanes, a read beside the steps", or "the engine has no pipeline here (one
stage): every step runs alone, as before").

1. **Step 1 (5f93792ebc) - the drive, `models/mm3/mm3_stages.hpp`.** `StagesDrive` (:68): a lane per engine stage;
   `begin()` seats the step's rows into engine sequences (the seat's callback does `layer_caches` + `set_host_kv`) and
   feeds them to `pipe_tick` one group at a time (R rows, one token a row); each pump ticks the pipe once, `pipe_take`s
   the groups that reached the last stage and `store`s their `[rows][vocab]` logits into the lane's window; a failed tick
   or seat wrecks every lane under way (`pipe_drop` once, the reason said to each lane, the others' chats untouched). A
   step of width > 1 - a drafted step; the pipe carries one token a row - or a one-stage machine runs alone through
   `forward` with the pipe empty, as today's `decode()` did. A read takes a free sequence (`read_begin` / `read_landed` /
   `read_release`), the pipe drained first; `settle_conv` lands a conversation's lane. CPU-safe - no engine / CUDA /
   `Model` include, eleven `std::function` ops (:49) - so the fake-card test builds without a GPU. The shape follows
   qfn's `StepPipe` (`models/qfn/qfn_step.hpp:29`, its `begin` at `qfn_step.cpp:108`) and nemochonk's lanes
   (`models/nemochonk/model/nc_lanes.hpp:10`'s `LaneState`; a failure stays with the lane).
   `models/mm3/mm3_spec.hpp`: `stages_on()` (:192) and the pair refusal in `refusal_of` (:203): "mm3:
   SAGUARO_MM3_STAGES and SAGUARO_MM3_DEV_LOGITS are not combined yet (the pipeline's logits come back to the host)" -
   `pipe_tick`'s D2H means a device window cannot hold the pipeline's logits, so the pair is refused, not silently
   downgraded. The refusal keeps every stages run on host windows: `logits_dev` -1, `hc.head_dev` -1
   (`app/model_host/host_main.cpp:1275`), the loop's read and step windows `kHost` (`runtime/sched/src/host_loop.cpp:986`,
   `:1940`), so the store's memcpy is always into host memory.
   **Tests:** `models/mm3/tests/mm3_stages_test.cpp`, 12 cases / 73 checks over a fake pipe (deterministic logits
   `tag*1000 + row*10 + col`, a call log, every call's thread id): the wiring and lane count; begin / landed / finish with
   the slot given back; re-begin refused by name; two lanes in begin order; the drafted step's drain-then-alone; slot
   exhaustion refused by name; the read's slot, drained then run; a failing tick wrecking every lane with the pipe dropped
   once; a failing begin's tick wrecking the other lane and freeing the failing one; one stage - alone path only;
   `settle_conv`; every engine call on one thread. **Fail-before, both ways:** the test cannot build on the base (the
   drive is new: `git cat-file -e b3bd9858e0:models/mm3/mm3_stages.hpp` fails), and a stub forcing the alone path fails
   23 of its checks; restored, 0 fail.

2. **Step 2 (3986b86477) - the seat, `models/mm3/mm3_runtime.cpp`.** `bind()` wires the eleven ops (:190-220): the
   engine's `pipe_stages` / `seqs` / `vocab` / `pipe_busy` / `pipe_tick` / `pipe_take` / `pipe_drop`, and the family's own
   seat (`seat_cb` :556 over `seat_for` :544 - `seat()`'s shape for the drive's bool / bare-err contract), window store
   (`store_cb` :563), alone run (`run_alone_cb` :573 - today's `decode()` body, row by row with the drafter,
   `forward_rows` without) and read run (`run_read_cb` :611 - today's `prefill()` body, keeping the chunk's status). The
   overrides: `lanes()` :327, `reads_beside()` :329, `reserve()` (refuses rows past the engine's sequences by name),
   `begin()` :343 (validates as `decode()` did; the lane's window from the step's out), `landed()` :379, `finish()` :384,
   `read_begin()` :396 (seats the row's state and its pictures into the read's sequence), `read_landed()` :421 (drains,
   runs the chunk), `read_finish()` :426 (`set_images({})`, the sequence back, the chunk's status). `prefill()`'s stages
   branch (:240-247) is that read machinery run synchronously - nothing decodes during a lone prefill, so the pipe is
   empty. `settle()` (:464), `give_way()` (:435) and `take_back()` (:444) drain the pipe first: the sequences the groups
   hold are the engine's to move. `Mm3Drafter` grows a `gate_` (:103) the seat sets to drain - the pipe emptied before
   every `propose()`: `draftm` shares the head card's stream and the conversations' rings (it loads with the head stream
   and the head's weights, its context feed writing the ring), so the gate is the order that keeps drafts and groups off
   each other's feet on one stream; a no-op with the pipe empty, which it is whenever every step is drafted. The single
   engine thread holds (the plan's rule, mm3-joined-144): every engine call the drive makes happens inside the loop's own
   `begin()` / `landed()` / `finish()` / `read_landed()` calls, on the loop's thread - the loop's lane count and reserve
   (`host_loop.cpp:193`, `:196`, `:395`) all run after `host_main.cpp:1076`'s `bind()` and `:1309`'s `HostLoop`, so the
   drive is wired before the loop asks.

3. **Step 3 (b025912fac) - the state in `docs/design/MM3-ON-HOST.md`.** The new section "Several stages at once (unit 6,
   mm3-stages-144)" (switch, refusal, drive, seat, thread rule, gaps, tests); the units list's item 6 reads written; the
   logits bullet names the pair refusal; the card-test list gains step 5 (the commands below) and the whole join becomes
   step 6.

## Verification (no card)

- CPU (`scratch/build-cpu`, cmake Release): `mm3_stages_test` **0 failed** (rc 0); `mm3_spec_test` **251 checks, 0
  failed** (rc 0; the pair refusal pinned at `mm3_spec_test.cpp:216`).
- CUDA: the changed file compiled with the CUDA build's own `compile_commands.json` entry for
  `models/mm3/mm3_runtime.cpp` verbatim (`/usr/bin/c++ -DDS4_CUDA_PEER_AR=1 -DMAYA_KERNELS_CPU_IMPL=1
  -DMAYA_NATIVE_EXPERTS=1 -DSAGUARO_MM3_ENGINE=1 ... -O3 -DNDEBUG -std=c++20 -Wall -Wextra`; `scratch/build-cuda`
  configured with nvcc 13.1, arch 80): **rc 0, no warnings**.
- HIP: the same file with the ROCm toolchain's compiler
  (`/data/llm/toolchains/rocm-7.1-syntax/llvm/bin/clang++ -std=c++20 -fsyntax-only -DSAGUARO_MM3_ENGINE=1 -Wall -Wextra`):
  **rc 0, no warnings** - transitively covering `mm3_stages.hpp` and `mm3_spec.hpp` (no backend conditionals in any
  header they see; only `SAGUARO_MM3_ENGINE` gates the file). The 668-file `hip_syntax_check.py` sweep was **not** run
  (RULES line 4: the changed files only).
- The unchanged engine and the other targets were **not** rebuilt: `mm3_runtime.cpp` is compiled by the host's C++
  compiler even in the CUDA build (the database entry above is the proof), and `src/mm3` is untouched - RULES line 4
  (the targets the change touches, no full sweep).
- Env switches: `python3 tools/check_env_ban.py` - 3204 reads, all in the allowlist, rc 0;
  `python3 tools/gen_env_switch_table.py --check` rc 0. `SAGUARO_MM3_STAGES` needs no allow-list or
  `serve/env_switches.py` entry: both tools' trees (`src`, `engines`, `models/qfn`, `runtime/mem`) do not include
  `models/mm3`, and unit 8's `SAGUARO_MM3_DEV_LOGITS` is the precedent in the same directory (also no entry).

## What is not done (honest)

- **No card ran and no model started.** Everything above is CPU tests and compiles; the card's side is the list below and
  the design doc's step 5.
- A drafted step always runs alone (the pipe carries one token a row) and the gate drains before every propose: with
  `--draft`, the pipeline mostly serves the width-1 steps. A card measurement of stages + draft throughput is the
  manager's.
- A read's chunk runs inside one `read_landed()`, blocking the loop while it runs (qfn's reads run on their own thread;
  mm3's cannot without breaking the single-thread rule the engine and the drafter's taps rely on). The loop's lines show
  the read in bursts - the card step's pass criterion says so.
- `pipe_tick`'s enter passes `can_take = pipe_busy() == 0` (`src/mm3/mm3_model.cu`'s `ctx_ensure`), so a group admitted
  while another is in flight can fail under VRAM pressure by name ("elastic context: CUDA<id> needs its experts' VRAM
  with work in flight"); the drive turns that into a lane error (the wreck), not a hang - but a multi-lane card run under
  memory pressure should watch for those lines.
- The lanes carry no `bad` marking of their own (a non-finite logits row is stored as it comes; the alone path does not
  mark either, as before).
- The serve/ switch-over (unit 9) is untouched: `SAGUARO_MM3_STAGES` is environment-only, as unit 8's is.

## The card test (exact commands; mangonel, 4 x T4; hold the cards first - `tools/card_hold.py`)

`P=/opt/llm/models/MiniMax-M3.1-Flash-Maya-S/pack`, the profile at
`/opt/llm/saguaro/data/expert-profile-mm3.bin`. The engine is not bit-repeatable: where a step compares two runs, run the
reference twice and compare against that spread.

1. **Stages on, two chats** (the design doc's step 5):

       SAGUARO_MM3_STAGES=1 SAGUARO_MM3_PROFILE=/opt/llm/saguaro/data/expert-profile-mm3.bin \
         build-host/saguaro-model --family mm3 --pack $P \
         --devices 0,1 --parallel 2 --max-context 8192 --chunk 1024 --serve

   Pass: the load line "the stages switch is on (SAGUARO_MM3_STAGES=1): the engine's 2 stages run as the host's lanes, a
   read beside the steps"; both chats' answers read correctly and their greedy tokens match a stages-off run of the same
   flags within its spread; a long read going on beside them shows its lines interleaving with both chats' step lines - in
   bursts, the chunk running inside one `read_landed()`; no hang, no CUDA error on stderr.
2. **With drafts:** the same command with `--draft 6` added - the acceptance rate stands (the gate drains; a drafted step
   runs alone).
3. **The refusal:** `SAGUARO_MM3_STAGES=1 SAGUARO_MM3_DEV_LOGITS=1` with anything - the family refuses by name at
   startup ("SAGUARO_MM3_STAGES and SAGUARO_MM3_DEV_LOGITS are not combined yet") and the host does not start (pinned
   cardless by `mm3_spec_test`).
4. **Off is unchanged:** the same command without the switch, compared against the base build's output on the same
   machine within its spread.

## References

- `models/qfn/qfn_step.hpp:29` and `qfn_step.cpp:108` - qfn's `StepPipe`, the plan's reference shape (lanes over a pipe,
  begin / landed / finish).
- `models/nemochonk/model/nc_lanes.hpp:10` and `models/nemochonk/tests/lanes_test.cpp` - the second one: a failure stays
  with the lane; the CPU fake-launch test pattern `mm3_stages_test` follows.
- `runtime/sched/src/host_loop.cpp:193` / `:196` / `:395` (the ctor's lane clamp and reserve, `run()`'s
  `m_.lanes() > 1`), `:986` / `:1940` (the read's and the step's window `where`) - what the host may and may not do
  meanwhile, as the plan named it.
- `src/mm3/mm3_model.cu` - `pipe_tick` (its enter guard: R 0 is a pump-only tick), the `pout` push at the last stage,
  `pipe_take` (oldest first), `pipe_drop`, `forward_rows`' "groups in the pipeline" refusal, `ctx_ensure`'s `can_take`.

## Commits

- 5f93792ebc - step 1: the drive, the fake-card test, the switch and the refusal (`mm3_stages.hpp`,
  `tests/mm3_stages_test.cpp`, `mm3_spec.hpp`, `CMakeLists.txt`).
- ab53acccf0 - step 1 (completion): the pair-refusal checks in `mm3_spec_test.cpp` (step 1's message named them and the
  file was left unstaged; landed as its own honest commit, not an amend).
- 3986b86477 - step 2: the seat (`mm3_runtime.cpp`).
- b025912fac - step 3: the state in `docs/design/MM3-ON-HOST.md`.
- this report - committed with `git add -f`: `REPORT-*.md` matches this repo's local exclude (ref/RULES.md line 14), and
  the plan names this one as a deliverable (the repo's precedent: 6a54fd84ea's message, 4d8b2df43b).