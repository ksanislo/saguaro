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

## Not done

### Step 2 - prompt lookup (the host's own drafter) on that path

Not implemented. What is in place and what is missing, found but not built:

- The host loop takes the drafter from `Model::drafter()` (`runtime/sched/src/host_loop.cpp:174`) and calls its
  `propose()` (`runtime/sched/src/host_loop.cpp:1883`); a refusal decodes without drafts
  (`runtime/sched/src/host_loop.cpp:1906`, "the drafter refused this step ... decoding without drafts" - the plan's "a
  drafter error never ends an answer"). The ik2 Model does NOT override `drafter()` (it inherits the nullptr default,
  `include/saguaro/model/model.hpp:621`), so today the host never asks ik2 for drafts, `max_draft` stays 0
  (`runtime/sched/src/host_loop.cpp:176`), and the width > 1 path step 1 added is inert.
- The host's own prompt-lookup drafter is `maya::spec::SuffixDrafter` (`include/saguaro/spec/suffix_drafter.hpp:26` -
  CPU, no weights, no GPU). It is not wired to any family on the model-host path today (only `engines/qfn` carries its
  own copy under `engines/qfn/include/saguaro_qfn/spec/`).
- A `ModelDrafter` (`include/saguaro/model/model.hpp:421`) needs `kind()` / `max_drafts()` / `propose(reqs, out)`;
  `DraftReq` carries the conversation's tokens before the anchor (`text`, `include/saguaro/model/model.hpp:403`) to sync
  the suffix index. `DraftKind` is {mtp, dspark, dflash} (`include/saguaro/model/model.hpp:58`); prompt lookup has no
  kind of its own yet, so the kind for a suffix drafter is an open decision.

### Step 3 - ik2_draft.cu as spec::ModelDrafter

Not implemented. `ik2::draft` (`src/ik2/ik2_draft.hpp:24`) is Inkling 2's DSpark draft model: `load()`
(`src/ik2/ik2_draft.hpp:38`), `tap_layers()`, and a propose that "Drafts 7 tokens ... after the anchor"
(`src/ik2/ik2_draft.hpp:54`). It takes a cublasHandle and a cudaStream, so it is GPU-bound and cannot be exercised by
the CPU fake-card tests as it stands. It would wrap as a `ModelDrafter` of `DraftKind::dspark`; widths, sampling and
acceptance are already the host's (DraftWidth at `runtime/sched/src/host_loop.cpp:186`, the verify / acceptance step
after it), so the wrapper only supplies proposals.

## New card memory (booked; lands when drafting is wired)

- `draft_rec`: the verify window's conv records, VRAM, about 14 MiB a chat at the real geometry
  (docs/design/IK2-ON-HOST.md unit 2); `draft_rec_bytes(g, tp)` per member. (The CPU tests use a small geometry -
  n_visit 6, KD 32, C 64 - about 50 KiB, which is why they fit on the CPU.)
- `draft_meta`: the window's position, 16 bytes a chat, host memory (`Tier::host`).

Both are declared in `models/ik2/ik2_spec.hpp`'s `describe()` and follow the chat through park and save. They are
counted by the memory fit already; no card has run, so the figures are the plan's, not measured.

## Card test commands (one T4 first) - blocked on steps 2 / 3

Step 1's width > 1 path is inert until a drafter is wired (steps 2 / 3): with no `drafter()`, the host loop sets
`max_draft = 0` (`runtime/sched/src/host_loop.cpp:176`) and never decodes at width > 1. There is therefore no card
command that exercises it yet, and none is invented here. When steps 2 / 3 land, the T4-first run is the model host on
one T4 with drafting on and against off, checking the plan's "Must hold": same tokens with drafts on and off (greedy),
two chats, a chat parked in mid-answer, experts in RAM. The engine-side card harness is `tools/ik2/t4_check.sh`
(wrapping `tools/ik2/t4_check.py`); the model-host drafting run needs the host path, which is exactly what steps 2 / 3
add, so its command is written with them.

## Known gaps

- Step 1's GPU window path (`hosted_window`, `host_recs`, the `block_rollback` + `fast_block` interaction, the
  `g_graph` off-for-the-call toggle, tp2) is compile-verified only; it has not run on a card.
- Steps 2 and 3 are not done, so drafting is not live on the host path for ik2; step 1 is infrastructure awaiting a
  drafter.
- The plan's "exact card test commands" cannot be given as runnable commands until a drafter exists; the requirements
  are listed above rather than guessed.
- `DraftKind` for a suffix / prompt-lookup drafter is undecided (the enum has no lookup member); step 2 must settle it.