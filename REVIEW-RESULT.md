# REVIEW-RESULT - X5 qfn work steal (local agent, read-only)

MERGE - the diff `c13dfb561..HEAD` is purely additive (5 files, 521 insertions, 0 deletions), nothing includes the
new header so the engine cannot change and the OFF path is byte-identical by construction, the test really
exercises the header, every number and code citation in the report re-reads true against the tree, and the
estimate's 0 % verdict is arithmetic I re-derived by hand. No code edited; CPU only; no GPU command run.

## Verified axes (each re-checked, not taken from the report)

- **Additive-only / no engine change**: `git diff --stat c13dfb561..HEAD` = REPORT-x5 (155), engines/qfn/CMakeLists.txt (+6),
  engines/qfn/include/strata/core/work_steal.hpp (194), engines/qfn/tests/core/work_steal_test.cpp (136),
  logs/strata/FUTURE-IMPROVEMENTS.md (30). serve/, engines/qfn/serve/server.py and metal/ untouched, so
  serve/qfn_engine.py owes no re-extraction and `extract_qfn_engine.py` correctly was not run.
- **Nothing includes the header**: grep over cpp/hpp/cu/h/py finds only work_steal_test.cpp:9 and the gitignored
  scratch/ws_self.cpp - the engine compiles exactly as before; no INFO counters owed (nothing can run), as the
  report says. `SAGUARO_DECODE_WORK_STEAL` is read nowhere else in the tree - "unset everywhere" holds.
- **Locks / threads / stdout**: work_steal.hpp:39-40 - pure functions, no globals, no env, no device; no lock, no
  thread, no I/O in the header. The test prints one stdout line on success (work_steal_test.cpp:134), FAIL lines
  to stderr (:14). No interleaving possible.
- **Arithmetic re-derived**: copy_ms(3 MiB, 11 GiB/s)=0.2663, compute_ms(3 MiB, 180)=0.0163, keep_cpu_ms(3 MiB,
  25)=0.1172, return_ms(2,2560,11)=0.00173, steal_cold=0.2843, break-even=29.22 GiB/s - matches the report table
  and the test tolerances (work_steal_test.cpp:68-70, 79-80). `steal_gain_pct` clamps per-miss saving at
  max(0, keep-steal) (work_steal.hpp:182-183), so keep<steal forces the 0 % fleet verdict at any cpu_row_share
  (test :104-114 pins both 1.0 and 0.3).
- **The share** (work_steal.hpp:86-92): deterministic (no RNG/clock), monotone in share (fixed `h % 10000` vs a
  growing threshold), clamped at 0/1; the 48x512 sweep within 3 % and the nesting check are real (test :50-63).
- **The gate chain** (work_steal.hpp:69-77) matches its comment and the test's reason-by-reason walk
  (work_steal_test.cpp:18-41), including the ordering (split before peer before RAM copy).
- **Citations all exist**: generate.cpp:5541 "A STAGE'S FILL DEPENDS ONLY ON ITS OWN RANGE AND ITS OWN FREE VRAM";
  expert_source.cpp:5195 `expert_pool_dispatch_multi` with kind -1/-2/-3 at :5261/:5275/:5328; the 59 ms vs 34 ms
  RX 6900 XT measurement at expert_source.cpp:5268 (the report's ~0.13 ms/blob = 25 ms / ~4 helpers x 48 layers -
  consistent); verify.cpp:2274 `copy_rows_from_mapped`; remote_experts.hpp:84-85 z_x_/z_out_ zero-copy mapped rows;
  peer_experts.hpp:12 the bit-identical rule; geometry.hpp:24/:55 n_embd 2560 / n_ff 640 (3x2560x640 at 3 MiB =
  5.12 bpw); generate.cpp:1173-1179 --expert-cache-device1..3 / --peer-device / --remote-expert-opt all shipped.
- **The capture's numbers** are in docs/media/monitor-4xT4.svg: 18.98, 96.0, 7.9, 75, 82, 60/225/48/451 MB/s,
  784 MB/s, 16,692 experts, 48.7 GB; README.md:56 is the 12-03 capture line.
- **CMake**: engines/qfn/CMakeLists.txt:66 sets CMAKE_CXX_STANDARD 20 (std::clamp fine); the work_steal_test target
  sits inside `if(SAGUARO_BUILD_TESTS)` right after share_rules_test with add_test registered (:403-408) - the
  same header-only no-GPU pattern.
- **HIP rules**: tools/check_hip_compat.py's own NAME/hip_lines/HEADER/PTX/VOID_ARITH regexes (:21/:70/:117/:122/:126)
  applied to both new files - clean (no CUDA names, no CUDA headers, no PTX, no void* walks).
- **My runs (CPU only, one at a time, scratch under ./scratch)**: `g++ -std=c++17 -Wall -Wextra -O1
  -Iengines/qfn/include engines/qfn/tests/core/work_steal_test.cpp` -> zero warnings, `work_steal_test: ok`, rc 0;
  header self-contained (`#include` alone + one call, -Wpedantic) -> rc 0.
- **Hygiene**: no Co-Authored-By / Claude-Session / Assisted-by trailers across the whole range; no secrets and no
  outside-repo paths in the diff; REPORT-x5 and logs/strata/FUTURE-IMPROVEMENTS.md are tracked (force-added past
  the .gitignore:16 `logs/` exclude); scratch/ ignored (.gitignore:22); merge-base HEAD saguaro/dev = c13dfb561,
  the claimed base. The FUTURE-IMPROVEMENTS entry satisfies the plan's P40 rule ("may win on other cards" plus
  concrete reopen terms: link >= ~29 GiB/s AND a CPU-row-waiting stage AND a warm/shadow tier).

## Findings (all INFO - none blocks merge)

1. INFO - work_steal.hpp:84 cites "prefill_help.hpp's expert_takes" but that file is not on this branch (X4
   9c95d9cac is unmerged; its path is engines/qfn/include/strata/prefill/prefill_help.hpp). The salts really do
   differ (X4: 0x9E3779B97F4A7C15/0xC2B2AE3D27D4EB4F/0xBF58476D1CE4E5B9 vs work_steal.hpp:89-90:
   0xD6E8FEB86659FD93/0xA0761D6478BD642F/0xE7037ED1A0B428DB), so the "different salt" claim holds; the report
   owns the cross-branch reference (open question 4). No action.
2. INFO - the plan's three reference docs (SURVEY-gpu-utilization-20261109, PERF-LEDGER, an existing
   FUTURE-IMPROVEMENTS) exist nowhere in the tree or history (`git log --all` for them is empty); the report
   discloses this and substitutes the monitor capture, whose numbers I re-read (above). If those docs live
   outside git their numbers could still move the estimate - the manager's call, already flagged as open
   question 1.
3. INFO - cpu_row_share (work_steal.hpp:166) is unmeasured (report open question 2); the 0 % verdict is robust to
   it (the max(0, keep-steal) clamp), but any future repricing needs the SAGUARO_DECODE_TIMING=1 split the
   report's manager list asks for.
4. INFO - work_steal_test.cpp:83 is a weak boundary check (an OR of two negations; either disjunct passes). The
   strict pins at :84 (be+1.0 pays) and :86 (pool 200 -> 0.0) carry the real assertion; acceptable as written.
5. INFO - break_even_link_gibs (work_steal.hpp:134-140) returns 0.0 for pool_gibs=0.0 through IEEE inf
   (keep=inf -> left=inf -> 0.0), pinned at work_steal_test.cpp:87; no UB, but the "0: no link can win" comment
   at :133 covers two different paths (card-too-slow :137 and a degenerate pool). Cosmetic.

## GPU tests left to the manager (per the report, unchanged by this review)

- engines/qfn CUDA + HIP builds with `work_steal_test` registered (plain ctest inside them) - expected unaffected.
- If the feature is ever reconsidered: per-stage SAGUARO_DECODE_TIMING=1 SAGUARO_VERIFY_PROFILE=1 runs on the
  4x T4 with 8 chats (the CPU-row share the capture lacks), then reprice with steal_gain_pct /
  break_even_link_gibs before building.
- P40: nothing to run this round (no data path); the Gen3 verdict stands per the FUTURE-IMPROVEMENTS terms.
