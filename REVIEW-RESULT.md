# REVIEW-RESULT - Q36-P2 saves lane (`ba4ba0aad..7977da943`)

**Verdict: MERGE-WITH-NITS.** The range is 6 files / +1591 -21 (session_file.hpp +543 new, its CPU test
+216, q36_engine.cu +671, CMake +6, DIVERGENCE rewrite, REPORT). Every load-bearing claim checkable on
CPU held, the four REPORT test rows re-ran green, and both P01-review findings in this lane's area are
fixed: the SAVE/RESTORE refusal is now a real in-step `SERR <kind> <published> <reason>` the server
parses without killing the engine (`q36_engine.cu:4154` vs `serve/server.py:3317-3321`), and `RESUME`
echoes its own verb (`q36_engine.cu:4338-4339`). Nothing found is a regression or a blocker: findings
1-3 are LOW, 4-6 nits. No GPU was used anywhere; builds and card tests stay with the manager (list at
the end).

Commits: `2d782e44d` (file + test), `b2ea46dab` (SAVE/RESTORE), `b3575d1ca` (RAM park/unpark),
`9619571e4` (--session-dir), `9b22b391f` (docs), `7977da943` (REPORT). Trailers clean over the whole
range (no Co-Authored-By / Claude-Session / Assisted-by).

## Verified

1. **Format and state layout.** Header offsets, hash placement, the atomic write (exclusive tmp,
   hash-patch at offset 0, rename, folder flush) and the read's every-count-before-allocation checks
   were read byte-for-byte against `session_file.hpp:186-434`; the payload order (hlast, then per
   state index GDN conv+S or K-cells-then-V-cells, MTP at index n_layers) matches `alloc_session`
   (`q36_engine.cu:1343-1365`: conv `C*(d_conv-1)`, S `v_heads*state^2`, kc/vc `n_head_kv*ctx*head_dim`,
   hlast `n_embd`) and the sizes in `q36_state_sizes`; `q36_geom` counts the MTP block into `n_attn`
   (`q36_engine.cu:1246-1257`), matching the file's kv_cell. The engine's `match_len`
   (`q36_engine.cu:3492-3500`) and `q36_session_match` (`session_file.hpp:530-541`) are the same rule
   (proper prefix, pictures inside the run, a run ending inside a picture cannot continue) - pinned by
   the 42 CPU checks.
2. **Position sync after unpark/read-back/RESTORE.** `load_state` guards `if (s == E.cur) E.load_cur()`
   and `request()` runs `E.select(s)` right after (`q36_engine.cu:3643`; `load_cur` sets pos and
   `set_delta`, `1375-1390`), so E.pos/the graphs' rotary offset come out right in both cases. The
   `pos == live.size()` invariant holds on every path and `q36_session_write` re-checks it
   (`session_file.hpp:274`); cancels clear `complete` (3680, 3711, 3778) so a half turn never parks
   or saves.
3. **Feature OFF is byte-identical.** With `--conversation-cache-mib 0` and no `--session-dir`:
   `park_session` returns at 3839, `save_turn` at 4028, `index_session_dir` at 3985, the startup
   `INFO park_*` line is gated at 4290, and `best_parked`/`best_saved` scan empty vectors - no new
   stdout at all. DONE/T/PP/READY format strings unchanged (the reuse field predates the range; the
   server already takes it as `reused=int(f[8])`, `serve/server.py:1721`), so `cached_tokens` needs no
   serve change. The only wire changes are the intended refusal-text fixes.
4. **Locks, threads, stdout.** One mutex (`Serve::mu`, 3249): the reader thread only queues under it
   (4302-4308); `session_cmd` is dispatched on the main loop thread after the lock is released
   (4311-4344) - no nested acquire, and SAVE/RESTORE can never interleave a GEN (lines are popped only
   between requests on that thread, and batch never parks/saves/SAVES: 3615 is `!adm`, `save_turn` is
   solo-only, 4166-4168 refuses n_sess>1). All protocol output is one printf per line, one thread;
   the server tolerates `INFO`/`WARN` inside the session exchange (`server.py:3332`) and routes
   `sess_event=` INFO to the event log (`server.py:1534-1570`).
5. **Generated file.** `serve/qfn_engine.py` is absent from the diff; I ran
   `tools/saguaro/extract_qfn_engine.py` and it regenerated it byte-identical (tree stayed clean) -
   not hand-edited, no re-extraction needed, the REPORT's claim is proven.
6. **Serve wiring (verified, not touched).** `session_file`'s exchange matches the engine's shapes:
   SWAIT phases alphabetic (`server.py:3306` vs "fingerprint"/"flush"/"publish"/"transfer"), allowance
   <= `SESSION_WAIT_MAX_S=3600` vs `q36_session_phase_limit_s` (60 s + 1 s/4 MiB, 1 h cap),
   `SERR` split with maxsplit 3 so multi-word reasons parse, kinds map to the engine's four names.
   `park.sh`'s greps (150, 152, 154) and `save_restore.py`'s READBACK_RE match the engine's lines
   exactly; the cache monitor's EVENT regex (`server.py:847`) matches the parked/restored line shapes.
   `cardrun.ensure_slot_dir` adds `--session-dir` to qfn-family configs (cardrun.py:99-123).
7. **Paths and secrets.** The only absolute path in the diff is the venv python inside a REPORT
   command. Runtime touches only caller-supplied paths and `/proc/meminfo` (guarded; -1 off Linux).
   No secrets anywhere in the range.

## Findings

### 1. LOW - REPORT row 4's hip check does not cover this lane's files

`tools/check_hip_compat.py:101` walks only top-level `src/`, `include/`, `tests/` under its root, so
`check_hip_compat.py .` (REPORT:95, "whole repo ... no unmapped CUDA name") never scans `engines/qfn/**`
- where the entire diff lives. (Running it with `engines/qfn` as root fails at base with ~14k hits -
the engine keeps no `include/maya/hip_compat/` of its own - so this checker cannot scope to it.) The
real risk is small and I bounded it directly: every `cuda*` token on the added diff lines already
appears in the base `q36_engine.cu` (no new API surface; the new header is pure host code), so HIP
exposure is compile-only - which is exactly why the manager's sm_75/sm_61/HIP builds stay the gate.
Fix the row's wording (or drop it); same class as P01 finding 4, now with higher stakes.

### 2. LOW - the disk read-back has no allocation guard

`read_back_saved` (`q36_engine.cu:4087-4110`) calls `q36_session_read` unguarded: a multi-GB payload
(a long conversation at large ctx) throwing `std::bad_alloc` would terminate the engine mid-request
(the server sees EngineDied and restarts, losing the in-flight conversation). Both sibling paths guard
it - `session_cmd`'s RESTORE catches bad_alloc and answers `SERR memory` (4237-4241) and `park_session`
catches it (3879-3883) after checking MemAvailable against `--conversation-cache-min-free-mib`
(3850-3854). Give `read_back_saved` the same catch (drop the file from the index, read normally) and,
ideally, the same floor.

### 3. LOW - park-before-match can evict the conversation the arriving prompt is about to continue

`request()` parks the displaced session first (`q36_engine.cu:3615`) and only then looks for a parked
match (3616-3621). If the budget forces an eviction, `park_session`'s LRU drops the *oldest* parked
entry (3863-3875) - typically the longest-idle one, i.e. the very conversation the prompt may continue.
Result is a full re-read instead of an unpark (the evicted state was RAM-only, so nothing breaks), but
a cheap ordering fix exists: compute `best_parked` first and never evict that entry, or unpark before
parking.

### 4. NIT - `q36_session_write`'s documented published-failure path does not exist

The comment says a folder-flush failure after the rename "returns false with `*published` true"
(`session_file.hpp:266-268`); the code sets `*published = true` (340), then opens/fsyncs the folder and
ignores every failure (341-350), returning true. So the `SERR <kind> 1` shape the server models
(`serve/server.py:495-505`) is never produced here. Honour the doc or fix it - as written it is dead
machinery.

### 5. NIT - `copy_session` does not carry `Sess::complete`

The batch admission copy sets pos/rdelta/live/imgs (`q36_engine.cu:2727-2730`) but not `complete`, so a
copied session keeps a stale flag. Harmless today (park is `!adm`-only at 3611-3615, `save_turn` is
solo-only at 3783, `session_cmd` refuses batch at 4166-4168), but a trap for whenever batch sessions
arrive. Copy the flag or comment the gap.

### 6. NIT - the session folder grows one file per conversation *and turn*

`session_file_name` (3956-3967) hashes the whole token list, so every completed turn writes a new file;
"one file per conversation ... never duplicates" (REPORT:140-141) is only true for a replay of the
identical state. Disk growth per turn is real since QFN's `--session-dir-gib/-files/-days` caps did not
come over (acknowledged at REPORT:138-141). Two models sharing a folder overwrite each other's
same-named files - harmless for correctness (the identity check refuses cross-model restore), but worth
one honest sentence.

### 7. INFO - accepted small points

`SAVEFOO` dispatches as SAVE with path "FOO" (prefix `rfind` matching at 4341, as `PARK*` did before);
`Sess::complete` stays true across a continuing request until the final stamp (only the reuse==0 branch
clears it, 3648) which is safe only because the main thread pops lines between requests - note it for
P3's pause/resume; `q36_session_test` is registered inside the CUDA/HIP CMake branch
(`engines/qfn/CMakeLists.txt:1638`, mirroring `qwen35_sampling_test`) so a CPU-only build skips it -
the report's g++ line covers it here; `STRATA_VERSION` is a project-wide compile definition
(`engines/qfn/CMakeLists.txt:27`), so the file's engine-build stamp is real, not "unknown".

## Tests re-run (CPU only, one at a time; output under scratch/)

| # | What | Result |
| - | ---- | ------ |
| 1 | `g++ -std=c++17 -Wall -Wextra -I engines/qfn/include -o scratch/review_q36_session_test.bin engines/qfn/src/qwen35/q36_session_test.cpp` + run | clean compile, `q36_session_test OK (42 checks)` |
| 2 | `/opt/llm/saguaro/.venv/bin/python tools/run_qfn_serve_tests.py test_q36_config` | exit 0, OK (4 tests) |
| 3 | `/opt/llm/saguaro/.venv/bin/python tools/check_pre75.py` | exit 0 - 167 CUDA sources incl. engines/qfn |
| 4 | `/opt/llm/saguaro/.venv/bin/python tools/check_hip_compat.py .` | exit 0 (coverage caveat: finding 1) |

The 42 checks exercise the new header end to end: layout pinned at the real 35B shape, write/read
round-trip with pictures, each refusal kind (invalid/io), read limits, the header-only index read
(passes a corrupted payload, the full read refuses it), the match rule, fingerprint rules, and the
error names the server's `SessionRefused.STATUS` accepts. No GPU, no CUDA toolkit, no engine binary
was run here.

## GPU / card list for the manager

1. **Engine builds**: `-arch=sm_75`; `-arch=sm_61` with `-DSAGUARO_PRE75_BUILD`; the
   `-DSAGUARO_Q36_CPU_POOL=1` hybrid variant; the HIP build; plus the CMake build of the
   `q36_session_test` target. The ~1400 new engine/header lines are compile-unverified until these run.
2. **Card tests, T4 + 9070 XT**: `tools/card_tests/save_restore.py` (save -> restart -> read-back;
   expects the read-back line, `cached_tokens`, folder survival) and `tools/card_tests/park.sh`
   (parked/restored lines; no release-for-pressure FAIL).
3. **Refusal round-trip**: `SAVE` under `--batch`, `SAVE` with no path, `RESTORE` of a missing and of a
   corrupted file - each must answer `SERR` and keep the engine alive; add finding 2's guarded
   read-back to the card notes.
4. **Card configs**: q36 = arch `qwen35moe` on the `...-qfn` family exe (family_of maps it); one config
   with `--session-dir` so save_restore covers q36; `--conversation-cache-*` args optional.
