# REPORT - Q36-P2 (Qwen3.6-35B-A3B): saved conversations + restore, then park/unpark

Base: `saguaro/q1-q36-p2-saves` (from `saguaro/q1-q36-p01-text` @ `ba4ba0aad`, the review
commit). Plan: `PLAN-q36-p2-saves.md`; design: `ref/ROADMAP-qwen36-35b.md` P2. Run
unattended, CPU only, no GPU touched, nothing downloaded. Everything below is inside this
worktree; command output and temp files stayed under `scratch/`.

## Bottom line

The roadmap's P2 landed in the engine, in four committed steps plus a docs update:

* **`SAVE <path>` / `RESTORE <path>`** in QFN's session-file protocol - the q36 session's
  whole state (dense K/V cells of the 10 attention layers plus the in-file MTP block's,
  the GDN conv + recurrent rows, the MTP seed hidden, pos, rotary offset, held tokens,
  pictures) in a new host-tested format, with the identity rules that refuse another
  model, another shape, another backend or another engine build.
* **Checkpoints the way QFN keeps them**: a GDN state cannot be rewound, so a file is one
  snapshot and the engine only takes it at a completed turn - the live tokens end at a
  message boundary, the point the next prompt continues from. A state that ended in a
  cancel refuses (`SERR invalid`, no re-read of a half turn).
* **The server side**: `--session-dir` (the name `cardrun.ensure_slot_dir` gives QFN
  configs) keeps every completed turn on disk, indexes the folder at startup by header
  only, and reads a conversation back - with full payload-hash validation - when a prompt
  continues it: `read back a saved conversation of N tokens in T s` (save_restore.py's
  regex), and the turn's DONE reuse makes the next turn report `cached_tokens`.
* **Park/unpark to RAM** under QFN's rules and names: `--conversation-cache-mib` (auto:
  sized from the free RAM once the model is loaded, up to 8192; 0: off),
  `--conversation-cache-slots` / `-min-free-mib` / `-min-tokens`, `SAGUARO_PARK_MIB` /
  `SAGUARO_PARK_FREE_MIB`. A displaced completed conversation's state is captured to host
  RAM; a prompt that continues a parked one gets it back before anything is read. park.sh's
  evidence lines (`conversation cache: parked|restored N tokens ...`) are printed as it
  greps them.

Both P01 review findings the plan's area covered are fixed: the refused SAVE/RESTORE is now
the real command (and in-step refusals answer `SERR <kind> <published> <reason>`, the shape
the server's `session_file` exchange treats as an in-step refusal instead of killing and
reloading the engine - the MED), and `RESUME` answers with its own verb (the LOW).

No `nvcc` or `hipcc` exists on this box, so the **engine builds (sm_75, sm_61, HIP) and the
card tests are manager items** (listed below); the CPU checkers that stand in for them pass.

## What changed (commits, newest first)

1. `9b22b391f` **docs** - `docs/DIVERGENCE.md` item 17 rewritten: q36 has its own sessions
   now (what landed, where, the switches); PAUSE/RESUME and ELASTIC remain the honest
   refusals (roadmap P3/P4), each echoing its own verb.
2. `9619571e4` **P2 engine 4/4** - `--session-dir`: every completed turn written to the
   folder (atomic temp+rename, named by a hash of its tokens and pictures so a
   conversation always replaces its own file), the folder indexed at startup by a new
   `q36_session_read_header` (the full read's header rules, factored into one shared path,
   the payload left on disk), a prompt that continues a saved conversation reads it back
   before anything is read. Five new CPU checks (42 total): the index read answers the
   header, refuses another model, and passes a corrupted payload by that the full read
   refuses.
3. `b3575d1ca` **P2 engine 3/4** - the conversation cache: park on displacement (budget
   eviction is LRU with QFN's admission line shape; a RAM floor from `MemAvailable`
   refuses a park under pressure; an unfinished conversation is dropped, not parked),
   unpark on prefix match, `INFO park_slots= park_mib= park_free_mib=` at startup and
   `INFO sess_event=parked|restored` per event (the driver's session-event lines).
4. `b2ea46dab` **P2 engine 2/4** - `Serve::session_cmd`: `SAVE` / `RESTORE` with
   `SAVED` / `RESTORED <tokens> <bytes> <ms>`, `SERR`, `SESSION <done> <total>` per 16 MiB
   and `SWAIT <phase> <s>` (core's `session_phase_limit_s`: 60 s + 1 s per 4 MiB, 1 h cap);
   the `Sess.complete` stamp at every DONE/BDONE (cancel clears it); the model fingerprint
   (size + first and last MiB) sampled once per process; `--batch` refused in-step
   (`session files do not support --batch`), as QFN refuses it; `PARK`/`UNPARK` keep an
   honest `ERR` (parking is the cache, not a command); `RESUME` echoes its verb.
5. `2d782e44d` **P2 engine 1/4** - the saved-conversation file itself:
   `include/strata/qwen35/session_file.hpp` (header-only CPU code: format `Q36SESS1` v1,
   atomic write with `SESSION`/`SWAIT` hooks, full-validation read with limits, the two
   fingerprints, the prefix match rule, error kinds `invalid/storage/memory/io` mapped to
   the server's statuses) + `src/qwen35/q36_session_test.cpp` registered beside
   `qwen35_sampling_test`.

## Files touched

- `engines/qfn/include/strata/qwen35/session_file.hpp` (new; + the shared header-parse path)
- `engines/qfn/src/qwen35/q36_session_test.cpp` (new; 42 checks)
- `engines/qfn/src/qwen35/q36_engine.cu` (session files, the cache, the folder; ~780 lines added across the four steps)
- `engines/qfn/CMakeLists.txt` (`q36_session_test` target)
- `docs/DIVERGENCE.md` (item 17)

No file outside this worktree was read or written. `serve/qfn_engine.py` was **not** touched
by hand and needs no re-extraction: `engines/qfn/serve/server.py` already carries the whole
session machinery (the `session_file` exchange, `SessionRefused` statuses, the
`sess_event=` / `ctx_source=` pump), which is what q36 now answers - see "serve is already
wired".

## Tests run (CPU only, one at a time) and results

| # | What | Command | Result |
| - | ---- | ------- | ------ |
| 1 | session file layout + identity rules (the plan's CPU test) | `g++ -std=c++17 -Wall -Wextra -I engines/qfn/include -o scratch/q36_session_test.bin engines/qfn/src/qwen35/q36_session_test.cpp && ./scratch/q36_session_test.bin` | `q36_session_test OK (42 checks)` |
| 2 | q36 serve config untouched by this lane | `/opt/llm/saguaro/.venv/bin/python tools/run_qfn_serve_tests.py test_q36_config` | OK (4) |
| 3 | Pascal (pre-75) check, whole repo | `python tools/check_pre75.py` | exit 0 - 167 CUDA sources, every sm_70+ intrinsic guarded |
| 4 | HIP-compat check, whole repo | `python tools/check_hip_compat.py .` | exit 0 - no unmapped CUDA name, no PTX, no `void*` arithmetic |

The session test pins the layout at the real 35B shape (kv_cell 45056 B/cell - 11 kv
layers x 2 heads x 256 x K+V f32, the MTP block included; conv row 98304 B; recurrent row
2 MiB), the refusal kinds, the match rule (a proper start with the same pictures; a run
ending inside a picture cannot continue) and the fingerprint rules.

## serve is already wired (verified, not written)

* `serve/server.py`'s `engine_kind` routes a config whose exe ends in `qfn` to the batch
  driver, and q36 is compiled into that binary (`SAGUARO_HAVE_QWEN35` family switch, the
  P01 lane's evidence) - so a q36 config needs no new driver.
* The driver already sends `SAVE`/`RESTORE` and reads `SAVED`/`RESTORED`/`SERR`/`SESSION`/
  `SWAIT` (`engines/qfn/serve/server.py`, the `session_file` exchange), parses `sess_event=`
  INFO lines of any kind (parked / restored / written land in the event log) and takes
  `cached_tokens` from the DONE line's reuse field - q36's DONE has always carried it.
* `tools/card_tests/cardrun.py`'s `ensure_slot_dir` adds `--session-dir <out>/sessions` to
  any qfn-family config that has none, and `save_restore.py` restarts over the same folder;
  `park.sh` greps the exact cache lines the engine now prints. No card-test code changed -
  the q36 rows the tests need are card configs (the manager's), and family_of/ensure_slot_dir
  already classify a q36 config by its `...qfn` exe.

## Manager items (no GPU or toolchain on this box)

1. **Engine builds**: `nvcc -std=c++17` at `-arch=sm_75` and `-arch=sm_61`
   (with `-DSAGUARO_PRE75_BUILD`, and the `-DSAGUARO_Q36_CPU_POOL=1` hybrid variant) and
   the HIP build. `nvcc`/`hipcc` are absent here; the two CPU checkers above pass as the
   stand-ins, but the compile of the new ~780 engine lines is unverified until these run.
   The `q36_session_test` target also wants a CMake build.
2. **Card tests on a T4 and the 9070 XT**: `save_restore.py` (save -> restart -> restore;
   expects the read-back line, `cached_tokens` and the folder to survive) and `park.sh`
   (expects the parked/restored cache lines and no release-for-pressure FAIL grep; budget
   evictions print QFN's admission wording, never "released ... parked in RAM").
3. **Refusal round-trip** (P01 review LOW 3): a server round-trip of `SAVE` with no
   `--session-dir` / under `--batch` / mid-cancel should answer `SERR` and keep the engine
   alive.
4. Card configs: a q36 serve config is an arch `qwen35moe` config whose exe is the qfn
   family binary (family_of maps it; `--conversation-cache-*` args optional).

## Open notes

* Parking is wired on the solo path; `--batch` configs refuse session files in-step (QFN's
  own rule), so nothing parks there.
* A park captures the state synchronously (D2H into the RAM copy); the turn's disk write is
  synchronous too - QFN's background writer thread, `--session-dir-delay` and folder caps
  (`--session-dir-gib/-files/-days`) did not come over; the folder grows one file per
  conversation (a conversation replaces its own file, never duplicates).
* One snapshot per conversation at its latest completed turn: QFN's checkpoint chain
  (spread-back positions, `--prompt-cache-spread`) has no q36 equivalent yet - a prompt
  that diverges before the snapshot re-reads from the start, which is the honest GDN rule.
* `SAGUARO_PARK_MIB=auto` means "size from the free RAM" (the pool mode QFN's auto selects
  has no q36 meaning).
