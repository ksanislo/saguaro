# hunt-restart-143 - stop, restart and crash

Base: saguaro/q1-merge-142d. CPU only, stand-in engines only, no GPU touched, no engine run with a real model.
One story followed: a user works in two chats; the server is stopped, killed, updated or runs out of disk;
it comes back. Chats must be there or be read again, never mixed, never half.

## Findings, worst first

### 1. FIXED - a torn or bit-rotted saved conversation restored silently (runtime/conv)

`runtime/conv/src/session_io.cpp:162` (before) wrote the `.part` file and renamed it with no `fsync` of the
file or the folder, so a power loss could publish a short file or lose the rename. `runtime/conv/src/store.cpp:1264`
(`read_file`, before) checked only sizes and counts, so a same-size torn or bit-rotted payload passed and the
chat came back with garbage K/V state - wrong answers, no error, and the user never knows the chat is not the
one they left. QFN already does this right (`engines/qfn/src/core/conversation_file.cpp:562-574` flushes before
the rename, `:494-513` flushes the folder after, `:1541-1545` verifies a trailer checksum); runtime/conv did not.

Fix (commit 023b16a878): the writer hashes every byte it hands to the file, appends an FNV-1a trailer, fsyncs
the file before the rename and the folder after it (Windows: `FlushFileBuffers`, no folder flush, as QFN);
the reader refuses a cut trailer, a checksum mismatch, and a picture-key count it cannot read in full. New
`Store::file_whole` gates `load_dir` / `adopt`: trailer hash first, full parse only for pre-trailer files or
torn ones. A pre-trailer file still loads.

How to show it (was failing, now passes): `runtime/conv/tests/store_test.cpp` durability block - flip one
payload byte in a saved file, cut the tail by 4 bytes, cut the trailer plus half a picture key; all three
were indexed before, all refused now, and a pre-trailer file still loads.

New in 1.4.3 or older: older - runtime/conv predates 1.4.3; the 1.4.3 stop/restart work did not touch it.

### 2. FIXED (same commit) - a cut picture-key tail silently mixed chats

`runtime/conv/src/store.cpp:1324` (before): if the trailing picture keys were truncated, `read_file` cleared
`img_keys` and accepted the file, so the token match alone could reuse one chat's state for a chat with
different pictures - exactly the "never mixed" failure. Now a count that is present must carry every key it
names, or the file is refused.

### 3. Checked, no fault - serve/ stop, restart, second start, full disk

- Stop during a read/answer/save, engine dying by itself, shutdown with a request in flight:
  `serve/test_stop`, `serve/test_exit_save`, `serve/test_shutdown_inflight`, `serve/test_engine_stopped`,
  `serve/test_load_crash`, `serve/test_restart_recovery`, `serve/test_engine_exit_save` - all pass (85 tests).
- Second start while the first still ends: the port is bound before the load and a taken port is refused
  with a plain line (`serve/server.py:13249`); the loading page keeps answering. `serve/httpserver.py:54`
  keeps `SO_REUSEADDR` off on Windows so a second server cannot steal a serving port.
- Full disk while a chat is saved: `Store::dir_room` refuses before writing, the record stays unmarked and
  no file appears (scratch probe `scratch/disk_full_probe.cpp`, CPU only, `disk_free() == 0` - refused with
  a clear line). `SessionIo::run` removes the `.part` file on any write failure.
- QFN's own session files: `fsync` + dir flush + trailer checksum, verified on every read
  (`engines/qfn/src/core/conversation_file.cpp:1541-1545, 1707`); `session_log` fsyncs when durable.
  No change needed.
- Conversation labels across starts: `conv_sessions_load` (`serve/server.py:6272`) refuses bad JSON/shapes
  and starts empty rather than crashing.

## Files changed

- `runtime/conv/src/session_io.cpp` - trailer hash, fsync file + folder, count only successful writes.
- `runtime/conv/src/store.cpp` - strict picture keys, trailer verification, `file_whole`.
- `runtime/conv/include/saguaro/conv/store.hpp` - `file_whole` declaration.
- `runtime/conv/tests/store_test.cpp` - durability tests (flipped byte, cut tail, cut keys, pre-trailer).

No CUDA or HIP code changed, and `runtime/conv` is host-side CPU code: no HIP/CUDA build applies, and no
card check is owed for this fix. The host integration (real model host saving/loading through `saguaro_host`)
is left to the manager's card run, as with all host work here.

## Tests run (all CPU only)

- `store_test` (built directly with g++ -std=c++20, same sources as CMakeLists.txt:1046): before the fix
  the 3 new durability checks failed; after, `store_test: ok`.
- `claims_test`: 3965462 checks OK.
- `serve.test_stop` + `serve.test_exit_save`: 45 tests OK (1 skipped).
- `serve.test_shutdown_inflight` + `serve.test_engine_stopped` + `serve.test_load_crash`: 28 tests OK.
- `serve.test_restart_recovery` + `serve.test_engine_exit_save`: 12 tests OK.
- `serve.test_conversations`: 40 tests OK.
- `scratch/disk_full_probe`: full-disk save refused, no file (rc 0 after correcting the probe's dirty-flag
  expectation - `dirty` is set by the host after turns, not by `create()`).

## Open questions

- `file_whole`'s full-parse fallback reads a whole file's parts into memory, but only for files without a
  valid trailer (pre-trailer files once, torn ones ever). If a session folder holds many pre-trailer files,
  first start after this change is slower than before; acceptable? The alternative (index on header only)
  is finding 1 again.
- A folder fsync that fails after a successful rename is now said and the save still stands (QFN's
  `published` flag does the same). Should a failed dir flush instead keep the record dirty for a retry?
- Python-side writes (`serve/server.py` config/label sidecars, `serve/savings.py`) use tmp + `os.replace`
  but no fsync. They are config/labels, not chat state, and recoverable, so left alone - should they get
  the same treatment?
- `SessionIo::stop` during an active write and `Store::save_all`'s timeout path are covered by code review
  and the serve shutdown tests, not by a dedicated runtime/conv test; a model-host card run should stop a
  save mid-write and confirm the `.part` file is gone and the chat retries cleanly.
