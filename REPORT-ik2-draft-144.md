# REPORT-ik2-draft-144 - Inkling 2 drafting on the model host (unit 2 of docs/design/IK2-ON-HOST.md)

Base: saguaro/q1-int-144, branch saguaro/q1-ik2-draft-144. CPU build and tests, CUDA + HIP compile of the changed
files; NO card, no model start (ref/RULES.md binds). The old program (saguaro-ik2) is untouched and stays the default.

## Done

### Step 1 - decode at width > 1; the verify window's records and position as a state part (commit c00d894616)

The engine's block path already rolls a partly-accepted window's convs back (`block_rollback`, src/ik2/ik2_main.cu:8654)
and runs a window's logits (`fast_block(..., OutMode::kLogits)`, src/ik2/ik2_main.cu:8588). What the host lacked was
(a) the records and the window's position as state that follows a chat through park and save, and (b) a width > 1 call
that binds each row's conversation, points the block path's records at it, rolls back to the row's position, and returns
the window's logits. Both are added; the one-token path and the Store are unchanged.

What moved onto the shared code:

- `models/ik2/ik2_spec.hpp` - a member's state gains two parts: `draft_rec` (the block path's conv records, VRAM,
  `draft_rec_bytes(g, tp)`) and `draft_meta` (the window's position, `DraftMeta`, 16 bytes of host memory the family
  reads and writes). `kPartsPerMember` 3 -> 5. `describe()` declares both; the memory fit counts them.
- `models/ik2/ik2_state.cpp` - `visit_states` lays the four convs' `rec_old` / `rec_x` out of `draft_rec` into each
  `VisitState` (cc {KD, KD, C, C}), and validates `draft_rec`'s size.
- `src/ik2/ik2_host.hpp` - `VisitState` gains `rec_old[4]` / `rec_x[4]`; `Row` gains `win_base` / `win_n`;
  `kWindowMax = 8`; `window()` declared.
- `src/ik2/ik2_main.cu` - `ik2::host::window()` -> `hosted_window()`: per row it binds the conversation
  (`hosted_bind`), points the block path's conv records at it (`host_recs`), rolls the convs back when the row's pos
  falls inside its last window (`block_rollback`), and runs `fast_block(kLogits)` for the row's n tokens into
  `logits[rows][n][n_vocab]`. The block graph is forced off for the call (it bakes one conversation's addresses; the
  rows are several conversations). This is the only GPU code that changes.
- `models/ik2/ik2_model.cpp` / `.hpp` - `decode()` sends width == 1 to `run()` and width > 1 to `run_window()`, which
  reads each row's `DraftMeta`, calls `host::window()`, and writes the position back for the next window.

How a family does it (the plan's references, file:line): NemoChonk keeps its window the same way - `gdp_window` (VRAM
transient) + `nc_meta` (host fixed) in `models/nemochonk/model/nc_state.hpp`, and the rollback `j = sv.pos - m.win_base`
in `models/nemochonk/model/nc_model.cpp`. The records follow the chat through park and save exactly as NemoChonk's
window does (the Store moves the declared parts; `ik2_store_test`'s park / save / checkpoint checks cover `draft_meta`).

### Step 1 verification (CPU-only; no card, no model start)

- CPU tests, run one at a time: `ik2_host_test` 311 checks 0 failed, `ik2_store_test` 29 checks 0 failed,
  `ik2_hosted_call_test` 15 checks 0 failed.
- Fail-without-change (the plan's proof - take the change out, show the failure): with the rec-extraction removed from
  `models/ik2/ik2_state.cpp`, `ik2_host_test` reports "311 checks, 200 failed" (every "the verify window's records are
  laid out"); restored from the commit, "311 checks, 0 failed". The new part / record / position checks are not vacuous.
- Compile of the changed GPU block (`ik2_main.cu`'s `SAGUARO_IK2_HOSTED` section, the only part that changes): clean for
  gfx1201 (ROCm clang `-fsyntax-only`, tools/hip_syntax_check.py's configure plus `-DSAGUARO_HOST_IK2=ON`, as
  `ik2_engine`) and sm_75 (nvcc 13.1, `ik2_engine`). There is no HIP part outside that block; the rest of the diff is
  CPU C++ and is covered by the CPU build.

### Step 2 - prompt lookup (the host's own drafter) on that path (commit be0c63f79f)

The open decision settled first: `DraftKind` gains `lookup` (`include/saguaro/model/model.hpp`'s enum). The contract
names lookup / suffix as runtime-provided, never a family's declaration, so `Caps::drafts` stays free of it and nothing
switches on the kind's value.

- `models/ik2/ik2_lookup.hpp` (new) - `LookupDrafter` wraps the runtime's `maya::spec::SuffixDrafter` (CPU, no
  weights, no GPU) behind `spec::ModelDrafter`: one index per conversation, synced from `DraftReq.text` (the store's
  `fed`, which only grows), a 64-entry LRU over conversations, `max_drafts() = ::ik2::host::kWindowMax - 1 = 7` (the
  verify window's width; the host caps `max_draft` by it, `runtime/sched/src/host_loop.cpp:176`). q stays the host's
  1.0 - a point mass; the host samples and accepts.
- `models/ik2/ik2_model.cpp` / `.hpp` - `Ik2Model::drafter()` returns the lookup where `ModelConfig::drafter` is on
  (the host asks it only with `--draft` above 0; a refusal decodes without drafts, `host_loop.cpp:1906`).
- `models/ik2/tests/ik2_lookup_test.cpp` (new) - the plan's test that fails without the change: with `drafter()`
  stubbed to nullptr it reports "the family has a drafter" failed (116 checks, 1 failed); restored, 120 checks 0 failed.

### Step 3 - ik2_draft.cu as spec::ModelDrafter (commit ab82f2f6d4)

- `models/ik2/ik2_spark.hpp` (new) - `SparkDrafter` wraps the engine's DSpark drafter (`ik2::draft`) behind
  `spec::ModelDrafter` of `DraftKind::dspark`; `max_drafts() = kWindowMax - 1 = 7`. On the CPU build (no engine) its
  `propose()` fails by name ("no Inkling 2 kernels") - the host decodes without drafts, a drafter error never ends an
  answer.
- `src/ik2/ik2_host.hpp` - `Config::draft` (the drafter pack the engine's load takes), `Row.conv` (the row's
  conversation), `DraftRow` and `draft()` / `has_drafter()` (the hosted draft call).
- `src/ik2/ik2_main.cu` (the `SAGUARO_IK2_HOSTED` block) - the engine's own `--draft <path>` load takes the drafter
  (its fit, its head fold, its taps' rows); `hosted_taps()` writes the drafter's context from the passes that just ran
  (a read's chunks as they run, a window's rows whole; a pass at position 0 takes the context over), `hosted_draft()`
  answers `draft()` one row at a time - a row drafts only where the context and the engine's last taps-filling pass are
  its conversation's, else `n = 0` (the host verifies every token, so no drafts is always safe, only slower; the
  drafter's context is one cache - the engine's rule since the CLI, "a drafter's state is one conversation's"). The
  parallel step invalidates the taps (its rows leave none in `g_taps`).
- `models/ik2/ik2_model.cpp` - `bind()` names the pack (`c.draft = tp_ == 1 ? cfg_.mtp_pack : ""` - the engine's
  `--draft` is one GPU only, so a pair serves the prompt lookup); `drafter()` prefers the DSpark head where the
  engine's load took one, else the lookup; `run()` / `run_window()` carry each row's `conv`.
- `models/ik2/ik2_spec.hpp` - `describe()` declares `caps.drafts = {DraftKind::dspark}` where the config names a
  drafter pack (the engine's own fit is a second refusal: it leaves the drafter out where it does not fit, and says so
  in a NOTE line).
- `models/ik2/tests/ik2_lookup_test.cpp` extended - the wrapper's shape and its refusals without the engine (126
  checks, 0 failed; the lookup checks unchanged).

## Not done

Nothing on the code side. What remains is the card run itself (the commands below) and the DSpark pack's availability:
the engine's `--draft` needs a DSpark drafter GGUF (the tensors `ik2::draft::load` reads, `src/ik2/ik2_draft.cu:751`);
without one the family serves the prompt lookup, which needs no second file.

## New card memory (booked; lands when drafting is wired)

- `draft_rec`: the verify window's conv records, VRAM, about 14 MiB a chat at the real geometry
  (docs/design/IK2-ON-HOST.md unit 2); `draft_rec_bytes(g, tp)` per member. (The CPU tests use a small geometry -
  n_visit 6, KD 32, C 64 - about 50 KiB, which is why they fit on the CPU.)
- `draft_meta`: the window's position, 16 bytes a chat, host memory (`Tier::host`).

Both are declared in `models/ik2/ik2_spec.hpp`'s `describe()` and follow the chat through park and save. They are
counted by the memory fit already; no card has run, so the figures are the plan's, not measured.

## Card test commands (one T4 first)

Steps 2 / 3 landed (commits be0c63f79f, ab82f2f6d4), so the drafting path is live on the model host and these are
runnable. T4 (sm_75, Turing) first: the verify window has its kernels on Turing and newer (the sm_70-class refusal,
`src/ik2/ik2_main.cu:12680`, does not fire on T4). No card has run in this worktree; the manager runs these.

Build (one T4, sm_75; the host path, the old program and the family's card tests):

    cmake -S . -B build-t4 -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DSAGUARO_HOST_IK2=ON
    cmake --build build-t4 -j6 --target saguaro-model saguaro-ik2 ik2_card_test ik2_kernels_test

0. The family without the host (the greedy baseline; `ik2_card_test` prints "generated:" ids as saguaro-ik2 does, and
   `--chats 2` checks several conversations alone and in shared steps give the same ids):

    build-t4/ik2_card_test --pack models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf \
        --tokens @scratch/ik2-ids.txt --gen 64
    build-t4/ik2_card_test --pack models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf \
        --tokens @scratch/ik2-ids.txt --gen 64 --chats 2
    build-t4/ik2_card_test --pack models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf \
        --tokens @scratch/ik2-ids.txt --gen 64 --slots 4        (at most 4 expert cells in VRAM, the rest in RAM)

1. The engine side (the old program, untouched by this branch - its health on the card before the host's numbers):

    tools/ik2/t4_check.sh --gpus <T4 id> --build build-t4

2. The model host, prompt lookup drafting (commit be0c63f79f; the CPU drafter, no second pack). Two configs, the same
   greedy request against each, and the answers must be byte-identical - the host verifies every token, so drafting
   can only change speed; a flip is a finding, not noise:

    scratch/ik2-draft-off.json:  {"engine": "model-host", "exe": "build-t4/saguaro-model", "family": "ik2",
        "pack": "models/Inkling-2-Mini-UD-Q4_K_XL/Inkling-2-Mini-UD-Q4_K_XL.gguf", "devices": [<T4 id>], "draft": 0}
    scratch/ik2-draft-on.json:   the same with "draft": 7

    /opt/llm/saguaro/.venv/bin/python -m serve.server --config scratch/ik2-draft-on.json --port 18977
    # the same request against each run (temperature 0, max_tokens 64), as lost_read.sh's ask():
    curl -s localhost:18977/v1/chat/completions -H 'content-type: application/json' \
        -d '{"model":"ik2","messages":[{"role":"user","content":"Write a haiku about winter."}],"temperature":0,"max_tokens":64}'
    # two chats at once: the same request twice in parallel; both answers come out whole (the window path's records
    # are per conversation, step 1's draft_rec / draft_meta)
    # parked mid-answer: cancel one request mid-stream (kill the client), then ask the same chat again - the session
    # resumes from disk and the answer continues right (step 1's records follow the chat through park and save)

3. The model host, DSpark drafting (commit ab82f2f6d4; needs the DSpark drafter GGUF the engine's --draft reads).
   One more config key beside the lookup's:

    scratch/ik2-dspark.json:  the lookup's "on" config with "mtp_pack": "<dspark drafter gguf>" added

   The engine's load takes it with its own --draft (its fit, its head fold); where it does not fit the load leaves it
   out and says so in a NOTE line, and the answers are the same without drafting's speed.

What a card run must show (ref/RULES.md): the engine's INFO line - `dspark=1` with the DSpark config, `dspark=0`
with the lookup's (the lookup is the host's own; the engine does not know it), `drafting=on` with the DSpark config;
the per-request draft line the host prints for every finished request
(`runtime/sched/src/host_loop.cpp:2325`, "[host] slot N done (...): ... drafts X of Y accepted ... accepted by
position ...", which tools/card_tests/draft_measure.py reads); the booked buffers land as booked - `draft_rec` about
14 MiB a chat in VRAM, `draft_meta` 16 bytes a chat in host memory; and the plan's "Must hold": same tokens with
drafts on and off (greedy), two chats, a chat parked in mid-answer, experts in RAM.

## Known gaps

- Step 1's GPU window path (`hosted_window`, `host_recs`, the `block_rollback` + `fast_block` interaction, the
  `g_graph` off-for-the-call toggle, tp2) and step 3's GPU drafting path (`hosted_draft`, `hosted_taps`, the engine's
  `--draft` load under the host) are compile-verified only (sm_75 and gfx1201); neither has run on a card. The card
  commands above are the first exercise.
- The DSpark drafter's acceptance is unknown until the card run: the lookup's proposals are the host's own and need no
  second file, but the DSpark head needs its pack, and where the pack does not fit the engine leaves it out (a NOTE
  line) and the family serves the lookup.
- The drafter's context is one cache (the engine's rule since the CLI, "a drafter's state is one conversation's"):
  with several conversations at once the DSpark head drafts only the conversation whose rows the engine's last pass
  ran; the others get no drafts (safe - the host verifies every token - only slower). Per-conversation contexts
  (state parts, DRAFT-3) are a later unit; the prompt lookup has no such limit.