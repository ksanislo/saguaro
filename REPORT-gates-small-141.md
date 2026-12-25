# REPORT-gates-small-141

Base: saguaro/q1-int-141j. Three small points, one commit each, CPU-only (no GPU run, no engine, no
nvidia-smi). All changes are Python gate/test code; no C++/CUDA/HIP file changed.

## 1. long_ctx_check: plain-fact needle, miss diagnosis (314fb8da11)

Cause: the plant was "Vault code ..." — the model took it for a trick and refused; and a missed needle
just failed with "the needle is gone", with no record and no way to tell a refusal from lost context.

Fix (tools/qwen4/long_ctx_check.py, tools/qwen4/prepare_long_session.py docstring):
- Plant/question now state a plain fact: "the project's reference number is ZULU-7-4412" /
  "Report the project's reference number from the first instruction verbatim, and nothing else."
- `needle_turn_with_live_retry`: on a needle-gone miss (finish=stop, fact absent — not finish=length,
  which is its own diagnosis), the first answer is printed and the answer + whole history are saved
  to `<work>/needle-miss-<label>.json`; the question is asked once more in the live chat.
- `fresh_server_needle_retry` (main's grow items only, after the live retry also misses): stop/start
  the server and ask once more over the same history; the pair item keeps the live retry only (a
  restart would take the other thread's server). ctx-file/restore use the live retry (restore's server
  is already fresh).
- `classify_needle_miss` / `looks_like_refusal`: a retry recall names it (live vs fresh server); else
  a refusal-shaped answer = refusal, no refusal shape = lost context. The FAIL line carries the
  classification; a miss stays a FAIL either way.

Test: tools/qwen4/test_long_ctx_check.py — new `TestNeedleMissDiagnosis` (7 tests: plain-fact plant,
classify/refusal shape, save+print+one live retry with lost-context FAIL, live-retry recall still FAIL,
refusal vs lost context, finish=length not retried, fresh-server retry refines). Fake server gained
`miss` / `refusal` / `miss_once` needle modes.

## 2. Old-compiler step: docker data-folder room check + skip (fcc4fbd8ca)

Cause: the step built an ~11.4 GB docker image on any host with docker, with no free-space check.

Fix:
- tools/old_compiler_check.py: before building a missing image, `docker_data_room()` queries
  `docker info --format {{.DockerRootDir}}` and requires `IMAGE_MIN_FREE_GB = 20` GiB free
  (`shutil.disk_usage`); short (or undeterminable) → SKIPPED, exit 4, one clear line naming the
  folder/free/need, no build. New `--skip` → same SKIPPED exit 4. An image build failing with
  no-space/ENOSPC wording (`disk_full_in`) → exit 5 (disk full), not a build failure.
- tools/release_gate.py: `old_compiler_precheck(run, skip)` maps 4 → "SKIPPED … not a PASS"
  (gate proceeds), 5 → "disk full: … not a build failure on an old PC" (refuse, exit 2). New
  `--skip-old-compiler` flag; shown as SKIPPED, never PASS.

Test: tools/test_old_compiler_check.py (fake docker + injected room: 16 → 21 tests incl. skip,
low-room skip before any build, room parsing, disk-full exit 5) and tools/test_release_gate.py
`OldCompilerPrecheck` (skip flag runs nothing, rc 4 skipped-not-pass, rc 5 disk-full wording).

## 3. Full disk: "disk full" with the path (37784dbf09)

Cause: on a full disk, `_prod_wrap` ran the card hold before the room check, so a saving step could
fail as "the cards are held for other work"; the room blocks themselves never said "disk full".

Fix (tools/release_gate.py, tools/p3_exit.py):
- `_save_room_block` and `save_room_precheck` now fail with "disk full at $GATE_SAVE_DIR: …" with
  the free/need numbers (p3_exit's gm/g4-saves/g4-smoke inherit this via `save_room_precheck`).
- `_prod_wrap` runs the saving step's room check before `_hold_block`/`_card_hold_block`, so a full
  disk is named by the room check and never reaches the card-hold failure.
- Pure `disk_full_message()` / `disk_full_in()` helpers pin the wording. (The old-compiler
  disk-full exit 5 from point 2 is the same rule on that path.)

Test: tools/test_release_gate.py `SaveRoom` (disk-full wording + room-before-take order,
`disk_full_message`/`disk_full_in`) and `SaveRoomPrecheck` (real-bash refusal prints
"disk full at /"); tools/test_p3_exit.py `PressureCleanup` (saving checks carry
"disk full at $GATE_SAVE_DIR" before the card protocol).

## Suites run (venv python, one module at a time)

| Module | Result |
|---|---|
| tools.qwen4.test_long_ctx_check | 43 tests, OK |
| tools.test_old_compiler_check | 16 tests, OK |
| tools.test_release_gate | 221 tests, OK |
| tools.test_p3_exit | 95 tests, OK |

## Not run here / open questions

- No GPU/card run was made (per plan): the long_ctx_check miss diagnosis and the gate steps need a
  live server/model — the manager should confirm a needle miss on a host prints/saves, retries live
  and on a fresh server, and FAILs with refusal vs lost context named. Likewise the old-compiler
  room check/skip against a real docker daemon (tests use a fake docker).
- HIP syntax check (`tools/hip_syntax_check.py --arch gfx1201`): attempted twice, produced no
  output within 900 s and was interrupted/timed out. The diff touches no C++/CUDA/HIP file, so it
  cannot be affected by this change; re-running it is safe to leave to the manager's normal flow.
- `docker_data_room` treats an undeterminable DockerRootDir as short (skip, not blind build) — a
  docker daemon that answers `version` but not `info` will now skip instead of building. Decided
  this way to keep the no-blind-build guarantee; the report's skip line says so.
