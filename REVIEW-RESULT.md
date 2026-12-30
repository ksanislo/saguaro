# REVIEW-RESULT - card-copies-145

Verdict: MERGE-WITH-NITS

`git diff f15829ded96d215fa7d8bdb00d3832edd54a0120..HEAD` (3 commits, 18 files, +1085/-487) read against
PLAN-card-copies-145.md and REPORT-card-copies-145.md, every gate re-executed here CPU-only with no GPU of any
kind (no test binary, engine or nvidia-smi load). The port is faithful: `exec::CardCopy`
(runtime/exec/include/saguaro/exec/card_copy.hpp) was compared line by line against the deleted
src/mm3/mm3_link.cuh (kept for the review at scratch/mm3_link_old.cuh) - the IOMMU gate, the peer-enable
both-ways block with its half-enabled back-off, the 4 MiB test copy with its 20 s poll and pattern
read-back, the sticky-fault `device_sync` check, the three-pairs-of-chains arrival-time pick with the 5
percent median rule and the two-pinned-halves pipeline are one-for-one; the every-call site remap was checked
against the old member-index calls (ik2's two_send :4539, two_take :4598, two_send_win :8024, two_take_win
:8058 and mm3's copy_peer src/mm3/mm3_model.cu:4648 all move the same bytes on the same streams as before,
the direct-copy stream staying the caller's exactly as mm3_link.cuh's copy() took it). No correctness bug
found; feature-OFF behaviour unchanged (single GPU: `links.setup` is behind `D.size() > 1` and no copy site
runs; the new verbs on DeviceApi default-refuse so the other families' layers - nemochonk's, glimmer's, the
bench's fake, comm_test's - compile untouched and exec_comm_test passes unchanged); no new lock, thread or
stdout line (setup's one stderr INFO line is the old one); the generated file serve/qfn_engine.py is not in
the diff; no secrets; no paths outside the repo (the /sys/bus/pci probe is the inherited runtime read, as
mm3_link.cuh's was); D-069 clean - the pick keys on tested peers, the IOMMU's answer and arrival time only,
no product name decides anything, and the RTX figures in the docs are pre-existing measurements reworded, not
decisions.

## Findings

### Nits (non-blocking)

- **N1** runtime/exec/include/saguaro/exec/card_copy.hpp:358-359 - pick_by_time's `round_trip` now ends with
  `api_->stream_sync(...)` (void), dropping the old file's check `if (cudaStreamSynchronize(st[a]) !=
  cudaSuccess || ...) return fail("a sync", ...)` (scratch/mm3_link_old.cuh:323-324). A sync error on an
  otherwise-successful timed chain now passes unremarked and can only skew the driver-vs-host pick; both
  paths carry the same bytes (the fake test pins that), and a machine whose copies actually fail trips the
  copy calls' own `fail` first. The code comment at :358-359 discloses the drop.
- **N2** runtime/exec/tests/card_copy_device_test.cu:139 - no trailing newline at EOF (the old
  tests/mm3_link_test.cu had one). Cosmetic.

### Observations (not findings; identical in the base)

- CardCopy has no destructor: the pinned halves and events setup creates live for the process's lifetime, as
  the old `Links` did. The engines hold one for the process's lifetime (mm3's Model::Impl, ik2's TwoGpu);
  ik2's dual() / --tp locals (`src/ik2/ik2_main.cu:12714, 12750`) never reach a host-path allocation before
  their `die` (EP/TP refuses a Host pair, --tp requires all-peer), so nothing leaks there either.
- `copy()` leaves the current device unrestored on its failure returns (card_copy.hpp:416-426), exactly as
  the old copy() did; the engines re-set the device themselves around every call site.

## Plan conformance

| Item (PLAN-card-copies-145.md) | State |
|---|---|
| 1. runtime/exec gets the explicit copy (src device, buffer, stream -> dst device, buffer, stream): peer only where the tested peers and the IOMMU's answer allow, else two pinned streams through the host, chosen by arrival time as mm3_link.cuh does; device calls behind DeviceApi so a fake device tests it; same bytes on every path; other families unchanged | done (8fcf96e595) - card_copy.hpp + the DeviceApi verbs (default-refuse) + card_copy_test.cpp's fake, verified against the old file line by line; comm_test and the other families' layers untouched and passing |
| 2. src/mm3 and src/ik2 use it; mm3_link.cuh and the code around it DELETED in the same commit; tests/mm3_link_test and tests/ik2_p2p_stream move to the shared part | done (5f228b6452) - the file and its CMake block die in that commit, the tests move as git-tracked renames (76% / 88%), every copy site remapped (device ids, not member indices), the card runs owed listed in the report |
| 3. fake-device tests: peers yes / no, IOMMU on, one card, both directions at once, a failed peer copy falls back; ctest; CUDA build saguaro-model + saguaro-mm3 + saguaro-ik2 (arch 75); HIP syntax; tools/check_env_ban.py; tools/names_check.py --check; the settings that go: serve/server.py DELETED_ENV_NAMES + serve/test_legacy_env_warn.py's list | done (75dc6497f9 for the bookkeeping; the test file rode step 1 as the plan's step 1 asks) - all five fake-device shapes present in card_copy_test.cpp (77 checks, passes), every gate re-run green here (below), SAGUARO_LINK_PICK / SAGUARO_LINK_PICK_MARGIN pinned to their defaults in the copy and named once at load in DELETED_ENV_NAMES |
| REPORT: lines DELETED, lines MOVED, card runs owed; no card runs | done (REPORT-card-copies-145.md) - 389 + 2 lines deleted and the two test moves verified against the diff; no card run anywhere in the branch |
| src/mm3's promotions and lane split belong to mm3-promote-145: do not touch them | done - no hunk in the diff touches them (the split_order_lane / split_lane_* #177-D warnings are pre-existing: every warned symbol's occurrence count identical at the base) |
| One commit per step; nothing pushed (the manager's job) | done - 8fcf96e595 / 5f228b6452 / 75dc6497f9, one per step, no trailers; the branch is local, pushing is the manager's |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree, verified);
ref/RULES.md and the brief's D-069 checked instead.

## Gates re-executed here (CPU-only, no GPU load)

- Fresh CPU build (scratch/review-c145/cpu, Release + MAYA_BUILD_TESTS): rc 0. Full ctest: 297 tests, 285
  passed, 0 failed, 12 Not Run - all 12 pre-existing and unrelated to the branch (EXCLUDE_FROM_ALL targets
  such as env_switch_test / env_report_test / idle_gate_test / granule_arena_test, "Could not find
  executable", and the other trees' ds4 binaries; the same twelve the prior reviews recorded).
  card_copy_test Passed (77 checks, matching the report); exec_comm_test Passed (the Comms unchanged).
- Fresh CUDA build (scratch/review-c145/cuda, -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc,
  CMAKE_CUDA_ARCHITECTURES=75, -DSAGUARO_HOST_MM3=ON -DSAGUARO_HOST_IK2=ON, nice -n 10 -j 6): maya-mm3
  (saguaro-mm3), saguaro-ik2, saguaro-model, card_copy_test and card_copy_device_test (built, never run - a
  GPU test) all build and link; zero errors. The ik2_main.cu warnings (#177-D split_order_lane /
  split_lane_asked / split_lane_ok / Shards::num / g_apu / g_hosted_keep_now, #128-D at :14375) are
  pre-existing - each warned symbol's occurrence count is identical at the base f15829ded9 - and none is from
  card_copy.hpp, device_api.hpp, mm3_model.cu or the changed ik2 hunks.
- HIP -fsyntax-only (one configure of tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201; its 668-file sweep stopped after the
  configure - integration runs it once): src/ik2/ik2_main.cu (both database entries) and src/mm3/mm3_model.cu
  rc 0 through their own compile_commands.json commands; runtime/exec/tests/card_copy_device_test.cu and
  runtime/exec/tests/p2p_stream.cu rc 0 with the same flags and the source swapped (the database carries no
  entry for them - neither is a CMake target in the HIP configure). card_copy.hpp / device_api.hpp are read
  through the two engine TUs - covered; the only warnings that touch them are the pre-existing
  hipHostFree / hipStreamSynchronize nodiscard ones (base device_api.hpp:133-134, unchanged code, now
  :257-258). No other changed file has a HIP part: CMakeLists.txt, config/names.csv, serve/server.py,
  serve/test_legacy_env_warn.py, docs/*, tools/names_scan.py, tools/test_settings_doc.py are host-side, and
  card_copy_test.cpp is the CPU fake-device test with no toolkit.
- tools/check_env_ban.py: rc 0 (3173 reads, all allowlisted, 2330 pairs). tools/names_check.py --check: rc 0
  (2485 rows, no stale row, no stale ledger - the two deleted rows carry no stale reference).
- serve/test_legacy_env_warn.py: 18 tests OK (the table is the seventeen, matching server.py's
  DELETED_ENV_NAMES; the test grew with the table, no assertion weakened). tools/test_settings_doc.py: 5
  tests OK (ENGINE_CHECKED drops the two deleted names, as the deletion requires).

## Card runs owed (the manager's; none run here)

1. card_copy_device_test (ctest name `card_copy_device_test`, LABELS gpu, TIMEOUT 300): on a peer pair, on a
   pair without P2P (the host path and the timing pick), and once on a one-GPU box (it skips).
2. p2p_stream (runtime/exec/tests/p2p_stream.cu): `nvcc -O2 -arch=sm_75 -o p2p_stream
   runtime/exec/tests/p2p_stream.cu && ./p2p_stream [GPU_A GPU_B]` - which way a pair's peer copies behave
   (the ik2 EP / TP gate rests on it).
3. The engines' own two-GPU paths on the shared copy (mm3's layer split, ik2's two-GPU split / EP / TP): a
   card smoke test of each would confirm the device-side behaviour the fake device pins.
4. Integration's full HIP sweep (the 668 files, stopped here after the configure) and the full CUDA/HIP
   builds, per ref/RULES.md.

REVIEW-RESULT.md the only file written and committed (named path, past the shared git-dir exclude); no code
edited; scratch/review-c145/ for every build, log and temp; relative paths only, no cd out, no git stash, no
pkill -f / pgrep -f; no sub-agents; test modules one at a time; no GPU load of any kind; nothing pushed (the
manager's job).