# REPORT-session-cap-words-141 - the saved chats' clean-up names the limit that was hit

Base: saguaro/q1-int-141i. No card run, no GPU test, no engine started.

## What changed (step 2, commit 1611685bb6)

Every clean-up line now names the limit that was hit, with the limit's value and the present
figure. No change to what is deleted or when.

The old bug: when QFN's folder hit the FILE COUNT the line said `over the folder's cap ... under
68.7 GB`, naming the size cap for a count drop. Now the count drop says, e.g.
`64 files at most, 71 found: the 7 oldest go`, and the size drops name the size cap with the
folder's present use.

Two shared wording helpers in `include/saguaro/program/session_cap.hpp`, used by every engine:

- `size_limit_line(plan, dropped)` - "... over the folder's size cap (X GB at most, Y GB in the
  folder[, Z GB to write]): the N oldest go"
- `count_limit_line(limit, found, dropped, noun)` - "N at most, M found: the K oldest go"

Places fixed, by file (limits: size cap / file count / age):

- `engines/qfn/src/core/session_dir.cpp` - all three. `make_room_locked`'s refusal and drop line
  now say "size cap" (the count and age lines in `enforce_caps_locked` were the mislabelled ones);
  `drop_entry_locked`'s event keys are unchanged (the why-strings keep their `"age"`,
  `"least recently"`, `"superseded"`, `"unreadable"` markers).
- `src/program/generate.cpp` (GLM), `src/ds4/ds4_main.cpp` (DeepSeek), `src/mm3/mm3_main.cpp`,
  `src/hy4/hy4_main.cpp`, `src/ik2/ik2_convs.hpp` - size-cap evictions go through
  `size_limit_line`; the start-of-run scans split `aged` (with the days figure: `7.0 days at most,
  8.2 days since last use`) from foreign/incomplete files, previously counted together. MM3 and HY4
  now also log their `room()` drops (they were silent).
- `src/ling/ling_restore.hpp` - `enforce_restore_dir_cap` had no log seam at all; now prints
  `ling restore: ... size cap ...` via a new `RestoreCapSeams::log` (stderr when unset).
- `runtime/conv/src/store.cpp` - `settle()`'s three limits were silent; each now prints
  `[host] conv: ...` naming the resident-device count limit, the keep count / keep_bytes limit and
  the saved-file count limit (`4 x keep`) with the present figures.
- `serve/qfn_engine.py` - `clean_stale_session_tmp`: the line now says `cleaned 2 of 3 .tmp files
  older than this server's start (started ...) (x GB freed)`, where it only said the cleaned count.

Inventoried and left alone on purpose:

- `src/metal/slot_index.hpp` - its private `mkdtemp` slot dir has no cap and no log seam (removed
  at exit; no limit is ever hit there).
- QFN `SessionDir::open()`'s .tmp/foreign/unreadable sweeps and the per-engine start scans'
  "incomplete file" removals - not cap limits.

## Tests (step 3, commit d88e664986) - one CPU case per limit, all green

| Test | Cases | Result |
| --- | --- | --- |
| `tests/session_cap_test.cpp` | `size_limit_line` (cap + present use, "GB to write" only when needed), `count_limit_line` (64 at most, 71 found) | 108/108 checks |
| `engines/qfn/src/core/session_dir_test.cpp` | size-cap drop says "size cap (... GB at most)"; count drop wraps "file limit (1 removed: 2 files at most, 3 found: the 1 oldest go)"; age drop says "age limit (7.0 days at most, 8.x days since last use)" | 235 checks |
| `tests/ik2_convs_test.cpp` | size-cap wording ("size cap", "GB at most"); new case 11: file aged past `o.days = 7.0` is removed and the age line is named | ok |
| `tests/ling_unit_test.cpp` | `test_restore_dir_cap_eviction`: the eviction line names the size cap with value and present figure (via the new `RestoreCapSeams::log`) | ALL PASSED |
| `runtime/conv/tests/store_test.cpp` (new, registered in CMake) | settle(): resident limit 1 (3 device conversations), keep limit 2 (3 in memory), keep_bytes 1, saved-file limit 4 (5 saved files) | ok |
| `serve/test_qfn_session_tmp_clean.py` | the line says cleaned-of-found ("cleaned 2 of 3"); existing one-line case updated | 9 tests OK |

How they were run (CPU only, artifacts under `scratch/`, `TMPDIR=scratch`):

- `g++ -std=c++20 ... -o scratch/<name>` then `TMPDIR=scratch scratch/<name>` for each C++ test.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_qfn_session_tmp_clean` - 9 tests OK.
- HIP syntax check (never deferred): `tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch
  gfx1201 -j 16` - "HIP compiles clean for gfx1201" (1108 translation units).

Left to the manager (no card here): the full GPU/serve runs that exercise these paths live, the
tmpfs/ZFS `TMPDIR` variants of the folder tests, and any real-disk session sweep.

## Open questions

None. The `session_dir_test`/`ling_unit_test` binaries touch the OS temp dir internally (their own
pre-existing code); runs above kept it inside the worktree via `TMPDIR=scratch`.
