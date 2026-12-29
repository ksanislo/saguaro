# REPORT-return-save-144 — a chat that comes back from its file saves only what is new, on the model host too, and when the thinking is gone

Plan: PLAN-return-save-144.md (base saguaro/q1-int-144). ref/RULES.md binds. CPU only; no GitHub posts; no GPU
run (no card test, no engine start, no nvidia-smi/rocm-smi load). Two commits, one per plan item.

## What changed

### Step 1 (commit f352499b99) — QFN: a partly taken file is followed, the delta starts at the common length

PR #58's commit (73a17226bb, StrikeDeader — kept as it is) made the first save after a return a delta, but only
for a place that took the WHOLE conversation of the file. The P40's 59K chat came back after a restart with the
client leaving the last answer's thinking out — 59084 of the file's 59387 tokens taken — so the admission's
condition refused and the first save was whole again (the plan's 686 ms with the commit, 709 ms without: no
effect, because the commit never fired for this chat).

**Why a partly taken file was refused.** Not the session log — `follow()` itself (session_dir.cpp:987) takes any
token count and records `saved_tokens = tokens`. The refusal was the admission's guard in generate.cpp:
`src_file` was set only when `saved.tokens == saved.image->live.ids.size()` (the slot took all of it). A chat
whose request diverges from the file before the file's end — the tail-gone chat — never set `src_file`, so its
slot restarted with no track and captured whole.

**Can the delta start at the common length?** Yes, and it is the ordinary next-turn-after-a-step-back path. The
session log never overwrites a commit-named chunk; a rewound conversation simply stops naming the chunks past its
divergence (session_log.hpp:6-7). `save_core` (session_log.cpp:558) reuses the file's own chunks below the
capture's `from` (place(), :697-708, refusing "the file lacks a chunk this turn left out" when one is missing) and
writes the changed/new chunks past it as a new commit. A step back (restore_checkpoint → a shorter `fed` → a
capture whose keep mask stops at the rollback point) already lands exactly this way; `follow()` just did not admit
a partly taken file to it.

**The change** (generate.cpp:10787 region): `src_file`/`src_commit` are now set whenever the conversation was read
from a file (`saved.image->file` non-empty, `file_commit != 0`), whole or partly. The file's part past the common
length is replaced by the place's way on. `follow()` and the session log needed no change. session_dir.hpp's
`follow()` doc and the `turn_restart` comment now say so.

**The trade, as the plan frames it.** A chat that only starts like the file's writes there too. In the case the
change is for, the file's tail is the chat's own stale part (the dropped thinking). A truly other conversation
sharing the file's prefix would take the file over — every commit stays self-consistent, the replaced tail is left
as unnamed garbage (dropped at the next compaction), and another save that moves the file first still breaks the
track (the next capture is whole, session_dir.cpp:807-817). The engine has no signal for the client's intent
(tail dropped vs. a different chat), so this is the plan's accepted trade, flagged below.

**Test** (turn_save_test.cpp, new "follow-partial" case): a file whose deepest checkpoint is its first 2800 tokens,
fetched with a 2900-token prompt that diverges at 2800 and goes on. The read names its file and commit; `follow()`
takes the 2800 taken; the first save is a delta; it lands on the file with [2800, 3300) replaced and reads back
whole. With SAGUARO_TURN_SAVE_VERIFY's claim (capture `verify=true`): a right claim across the replaced tail is
silent ("compared, 0 differ"), and a stale claim reaching into bytes the file no longer holds is reported (the
whole capture after it is then the file's). The contributor's whole-conversation follow case is untouched.

### Step 2 (commit d51ad9aa23) — the model host: the tail-gone return goes on with what is new (test; no code owed)

**What happens at a return, and what runs on the step's thread** (the host loop's one thread; the store is
one-owner, no locks — store.hpp:42-44, QuietMemory has no locks):

| part | where | thread | cost |
|---|---|---|---|
| `match` (find_state) | host_loop.cpp:647, store.cpp:318 | step | pure, cheap |
| `fetch` — file → host | host_loop.cpp:663, store.cpp:1835, reader thread session_io.cpp:491 | **reader thread** | the whole state, disk-bound; the loop returns false and other rows go on ("the others go on while its file is read", host_loop.cpp:662) |
| `service()` handover | host_loop.cpp:377, store.cpp:2087 (`r->parked = move(...)`) | step | a move, cheap |
| `settle()` — room first | host_loop.cpp:681, store.cpp:2548, park store.cpp:1710 | step | device→host copies of the idle chats past `resident` |
| `make_resident` → `fill_views` | host_loop.cpp:682, store.cpp:1748/1299 | step | **host→device copy of the whole state** (+ a RAM→RAM copy of a windowed part's host tier) — this is the plan's 1.44 s pause |
| `restore_checkpoint` / `unslide` | host_loop.cpp:712-720, store.cpp:1615/1642 | step | fixed parts + window cells, small |
| first save: `begin_save`/`plan_log` | host_loop.cpp:2321, store.cpp:1953/1200 | step | CPU only (head, table, piece list) — small; the delta skip is `same` at store.cpp:1219/1242 |
| first save: the write | SessionIo writer thread, session_io.cpp:293 (`grown`) | **writer thread** | only the new/changed chunks |
| first save: the card→host feed | `service` → `io_->feed`, session_io.cpp:130 | step | budgeted 16 MiB a loop turn while rows run (host_loop.cpp:377) |
| growth | as the first save, a delta each turn | — | — |

**The copy is already a delta.** The host's first save after a return leaves out the cells the file already holds:
`Record::same` carries the file's commit and the tokens it holds through fetch → service → make_resident
(store.cpp:2379-2382, 2113-2117), and `plan_log` skips the cells before it (store.cpp:1219, 1242). Pinned by
store_test's "a chat read back goes on with what is new" (store_test.cpp:431).

**The tail-gone case** — the client left the last answer's thinking out, so the chat's way on diverges from the
file at the reply start — goes through the reply-start checkpoint, exactly as QFN's step back does: `match()`
falls back to `ckpt_tokens` (store.cpp:339), `restore_checkpoint` rolls `fed` and `same` back to the checkpoint
(store.cpp:1636-1637), and the next save is a delta from the common length — the file's cells past it simply stop
being named. **No store.cpp change is owed**; the new test pins it end to end (below).

**"Move what can go off the step."** What can go, already has: the file read (reader thread) and the file write
(writer thread), and the save's card→host feed is budgeted across loop turns. What stays is device-bound under the
store's one-owner rule: `fill_views`' host→device copy, `settle`'s parks and the feed's card reads touch device
regions and QuietMemory-managed host memory, which only the step thread may touch (store.hpp:42-44; quiet_memory.hpp
has no locks). Moving the restore's copies off the step thread needs an async-restore design with ownership rules —
a design decision and a card measurement, not this unit (open question below). The proactive `settle()` in `open()`
also parks more than `make_resident`'s on-demand `dev_alloc` would need; trimming it is a behaviour change I did not
make unattended (open question below).

**Test** (store_test.cpp, new case in growing_files, append_verify on): a 630-token chat (history 600 + answer 30,
checkpoint at the reply start) is saved; a new store reads it back and makes it resident; the prompt diverges at
the checkpoint; the match goes back to it (reuse 600, from_ckpt); the chat goes on 25 tokens; the save writes
0.9 of the 6.5 MB (under a third) with "compared, 0 differ" (what the save left out is as in the file), and the
file reads back as the 625-token chat with its old tail replaced.

## Files

- Step 1: `engines/qfn/src/program/generate.cpp`, `engines/qfn/include/saguaro_qfn/core/session_dir.hpp`,
  `engines/qfn/src/core/turn_save_test.cpp`
- Step 2: `runtime/conv/tests/store_test.cpp`

No new `SAGUARO_*` read; no generated file touched (serve/env_switches.py, docs/SETTINGS.md,
config/env_reads_allow.txt unchanged). The contributor's commit 73a17226bb and its authorship are untouched.

## Tests run (CPU only, one at a time; TMPDIR inside the worktree)

- `turn_save_test` (built g++ -std=c++20 from session_dir.cpp session_log.cpp conversation_file.cpp):
  **294 checks, 0 failed** — the new follow-partial case among them.
- `store_test` (built g++ -std=c++20 from store.cpp session_io.cpp session_log.cpp): **ok, 0 failed**, three runs
  (the new tail-gone case among it).
- `python3 tools/check_env_ban.py`: **rc 0** — 3204 reads, all allowlisted (2350 pairs), unchanged from the base
  (no new switch).
- `python3 tools/gen_env_switch_table.py --check`: **rc 0** — the generated table is what the scan gives (no
  change). serve.test_legacy_env_warn / tools.test_settings_doc are owed only for a new setting; none was added.

## Build / syntax checks (no GPU ran)

- **generate.cpp over the CUDA 13.1 headers** (g++ -fsyntax-only, the include set the qfn target carries): rc 0.
- **HIP**: `tools/hip_syntax_check.py`'s own configure run once (--rocm /data/llm/toolchains/rocm-7.1-syntax,
  --ggml /data/llm/toolchains/llama.cpp-3cf03257, --arch gfx1201; the database, 757 entries), then
  `-fsyntax-only` over only the changed file that has a HIP compile entry — `engines/qfn/src/program/generate.cpp`:
  **rc 0**. The full 757-file sweep is stopped (the integration runs it once). No HIP part, said:
  `session_dir.hpp` is a header (comment-only change; covered through generate.cpp, which includes it, and
  session_dir.cpp, which this branch did not change); `turn_save_test.cpp` and `store_test.cpp` are CPU-only tests
  with no compile entry in the HIP database.
- **CUDA**: engines/qfn configured standalone with `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc`,
  sm_75, `SAGUARO_ENABLE_CUDA=ON`, `SAGUARO_GGML_DIR` at the pin — configure rc 0 (28.4 s). The changed file's
  object, `CMakeFiles/strata.dir/src/program/generate.cpp.o`, built with the build's own flags
  (g++ -O3 -std=c++20 -Wall -Wextra + the CUDA target's includes/defines), `-j6 nice -n 10`: **rc 0, 0 warnings**.
  The change is one host .cpp file (a condition and comments — no device code, no new symbol, nothing link-affecting);
  the 96 `.cu` kernel objects of `strata` are unchanged and independent of generate.cpp (no .cu includes it), so
  they were not recompiled here. The full `strata`/saguaro-qfn rebuild and the card soak are the manager's (no GPU
  on this host) — the CUDA compile of the change itself is done here, not deferred.

## Card tests for the manager (ordered; none run here)

1. **QFN, the plan's case**: a ~59K chat returns after a restart with the client leaving the last answer's
   thinking out (the file holds more than the request takes). Confirm the first turn save after the return is a
   delta — the `turn save (slot N)` line shows most MiB "already in its file" and few "written" — the file reads
   back as the continued chat, and `SAGUARO_TURN_SAVE_VERIFY=1` reports no differing chunk. Time the first save
   against the plan's 686/709 ms baseline.
2. **QFN, the trade**: a truly other conversation that only shares the file's prefix (an agent helper) — confirm it
   still works (the file is taken over, each commit self-consistent) and weigh the trade below.
3. **Model host, the tail-gone return**: a chat returns, rolls back to its reply-start checkpoint and goes on —
   confirm the first save is a delta (`[host] conv: ... saved: X of Y MB` with X small) and, with
   SAGUARO_TURN_SAVE_VERIFY, reports no differing piece.
4. **The builds**: the full saguaro-qfn CUDA rebuild (sm_75 and the card's arch) and the integration's one
   668/757-file HIP sweep, then the 1.4.0 card soak.

## Open questions (for the manager)

- **Step 1's trade has no guard the engine can make.** A chat that only starts like the file's now writes there;
  in the case the plan is for the file's tail is the chat's own stale part, but a different conversation sharing a
  long prefix would take the file over (self-consistent, the old tail left as garbage). A guard would need the
  client's intent, which the engine does not have. Left as the plan frames it ("If safe, do it").
- **No dedicated switch for step 1.** ref/RULES.md line 7 wants every change behind its own switch, OFF until
  measured; the plan says "do it", PR #58's `follow()` shipped without one, and the c648f3bfb1 precedent (the
  review's N5) follows the plan's "do it" over the switch line, routing the tension here. The change sits under the
  existing SAGUARO_TURN_SAVE gate and SAGUARO_TURN_SAVE_VERIFY is the measurement knob. Say the word and I will
  put it behind its own OFF-until-measured switch with a load line.
- **Step 2's "move what can go off the step" stops at the one-owner rule.** The restore's card-bound copies cannot
  leave the step thread without an async-restore design (ownership rules for QuietMemory and the device regions);
  that is a design decision and a card measurement, not this unit. The proactive `settle()` in `open()` (which
  parks more than `make_resident` needs) is likewise a behaviour change I did not make unattended.
- The contributor's `follow()` whole-conversation test and this branch's partial case both pass; the contributor's
  commit and authorship are unchanged.