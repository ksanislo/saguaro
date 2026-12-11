# REVIEW-RESULT for context-panel-idle - MERGE-WITH-NITS

Reviewed `git diff 303dcafa5e208d6cf1a644cdff69da60a19af966..HEAD` (three commits: 594895de26 the engine's
parked-token figure, b9d5a6e97d the server's holds-now panel, a925bab4c3 the report) against
PLAN-context-panel-idle.md incl. its ADDENDUM and REPORT-context-panel-idle.md. Linear history on the claimed
base, branch `saguaro/q1-context-panel-idle`. No correctness bug found; the nits below are cosmetic or disclosed
design points. No GPU of any kind was run for this review; all tests CPU-only, one at a time.

## Verified

- **The engine counter is complete.** `tokens_live_` (engines/qfn/include/strata/core/conversation_cache.hpp) is
  moved beside every `bytes_` site and every `entries_` removal adjusts both: put +:674, drop -:455, take -:496,
  evict_oldest -:593, drop_superseded -:636, clear =0 :611. No other site erases an entry (`erase` is only called
  from those). The retained K/V (`reuse_`) is in neither figure, the same exclusion as `parked_bytes_live()`
  (:352 vs :356). Atomic, cross-thread read from the beat thread exactly like `bytes_` (:711-714) - no lock added,
  no nested acquire anywhere.
- **The printf changes agree.** Both VRAM lines (generate.cpp:15384-15392 start-up, :15710-15718 beat) and the
  fingerprint snprintf (:15678-15683) have matching format/argument counts and types (`%zu` for the two `size_t`
  positions). The fingerprint buffer `char b[192]` holds the worst case (11 + 7x20 + 20 digits + 8 colons = 179 +
  NUL). generate.cpp itself cannot be compiled in this worktree (cuda_runtime.h absent - checked), so the two
  changed sites plus the snprintf were extracted into a stub TU and compiled `-Wall -Wextra -fsyntax-only`:
  clean (scratch/printf_check.cpp). The real engine build stays on the manager's card list, as the report says.
- **The server takes the engine's figure only.** `parked_tok` is parsed generically (serve/gpu_map.py:26-34),
  joins ENGINE_WIDE (:17, merge keeps the max, never sums, :62-64), and `_engine_context` (serve/server.py:6328)
  claims it only when a line carries it; the bytes-over-kv_bytes_token derivation is gone from the tree (no
  remaining `/ kbt` on parked anywhere; the JS side derives nothing for the panel - monitor.js:453 is the legacy
  per-request headline path, untouched). `free` counts off `(parked_tok or 0)` (:6375). The driver replaces a
  card's line on re-print (server.py:2017-2021), so the beat's new field lands.
- **The holds-now rule.** `_engine_context` skips idle rows (:6348) and `_convs_list` gives idle rows no
  cache_vram_bytes/cache_ram_bytes (:6233); `_conv_summary` overwrites vram/ram only on non-None (:6031-6034), so
  the session summary keeps its last confirmed figures exactly as claimed. monitor.js (unchanged) renders a
  missing cache as "-" (serve/web/monitor.js:1162,1175) and a missing parked token count as "-" with a stand-in
  bar width (:374, :423-424) - the report's claim that no JS change was needed checks out.
- **The cap.** used*kbt trimmed to the lines' `kv` sum + `kv_ram` max (:6360-6364) fires only on a genuine
  over-claim; QFN's `kv` is the session carve (generate.cpp:15411-15418), so it is loose by design as disclosed
  (REPORT open question 4). `kbt` absent -> cap skipped, no division.
- **Generated file.** serve/qfn_engine.py untouched (empty diff); no generator pair needed.
- **Tests really exercise the change.** The plan's five cases (mortar exact figures 690,000 / 10,658,239,596 /
  758,306 / 2x1M, 2 slots busy, parked only, nothing loaded, no RAM streaming) plus the no-parked_tok fallback and
  the held-cap trim are all in serve/test_context_panel.py `IdleRows`; the C++ counter is pinned through put /
  eviction / drop / take / drop_superseded / clear (conversation_cache_test.cpp:793-810); the idle-row cache
  claim and the summary-ride rewrite are in test_conversations.py.
- **Re-run, CPU-only, one at a time** (`CUDA_VISIBLE_DEVICES=` hidden): serve.test_context_panel 22 OK,
  serve.test_park_budget 18 OK, serve.test_conversations 37 OK, serve.test_right_now 7 OK, serve.test_priority
  101 OK, serve.test_read_rate 35 OK, serve.test_conv_titles_ui 7 OK, serve.test_dashboard 102 OK - every count
  matches the report. conversation_cache_test built standalone (`g++ -std=c++20 -Wall -Wextra -I
  engines/qfn/include`, no warnings): 4864 checks, rc 0 - matches the report.
- **Hygiene.** No secrets, no outside-repo paths, no attribution lines in the commit messages; the worktree is
  clean; PLAN stays uncommitted (shared exclude) and the REPORT is committed past it by force-add, disclosed in
  the report per the int-136c/d precedent.

## Findings

None at MEDIUM or above. Nits, all cosmetic or disclosed:

- **NIT-1 (serve/server.py:6233, :6348)** - `"on_disk"` is a state value no code path can produce today
  (RequestStat.view returns only writing/reading/waiting, serve/server.py:4034; _convs_list sets only "idle"),
  and the skip list is written twice. Harmless forward-compat placeholder; a shared constant would keep the two
  lists in sync if a state is ever added.
- **NIT-2 (serve/server.py:6360-6361)** - the cap sums `kv` over the MERGED lines but takes `kv_ram` as the max
  over the raw lines. Equivalent for QFN (kv_ram rides the primary card only, generate.cpp:15411-15418:
  kv_host_solo on the primary, 0 elsewhere); on a hypothetical engine streaming host K/V on several cards the
  max would understate `held` and the cap could trim a legitimate live row. Unreachable with the engines in this
  tree; consistent with the disclosed looseness.
- **NIT-3 (serve/server.py:6362-6364)** - the proportional trim floors `vram_pos` and `ram_pos` independently, so
  after a trim vram+ram can differ from `used` by one token. Display only.
- **INFO-1** - there is no kill switch: the change is unconditional (the plan names no flag). For an engine that
  does not report `parked_tok=`, the Parked tokens cell changes from the derived estimate to "-" and FREE stops
  counting it off - that is the ADDENDUM's intent ("never bytes / kv_bytes_token"), disclosed in REPORT section
  4 (the other engines show "-" until they publish the field).
- **INFO-2 (process)** - REPORT-context-panel-idle.md is committed past the shared exclude that names
  REPORT-*.md, disclosed in the report (the house way per int-136c/d), leaving tools.test_repo_tidy red on that
  file alone until the next merge drops it. Not re-run here: the plan names serve + web tests only.

## GPU work left to the manager (re-confirmed against the report)

1. The engine build: generate.cpp changed (two printf sites + the beat fingerprint + the parked_tokens_live()
   calls) and was never compiled on this box (the sm_75 gate build and the HIP/CUDA builds); conversation_cache_test
   rides the CI cpu-ctest recipe.
2. The on-card mortar reproduction: one running conversation + idle rows + one parked conversation should read
   Used 690K, Parked 758,306 tokens / the engine's parked bytes, idle rows' Cache "-", and a park re-printing its
   card's line.
3. The other engines' VRAM lines (GLM / MiniMax / DeepSeek): no `parked_tok=`, so Parked shows bytes and "-"
   positions; DeepSeek's `set_parked_bytes` path could publish the same field later (out of scope).

REVIEW-RESULT.md is the only file written and committed by this review (force-add past the shared
info/exclude:42 that names it); nothing else edited or committed; no attribution lines; no sub-agents; no GPU,
no engine, no nvidia-smi; nothing outside the worktree read, listed or written (scratch/ artifacts are
gitignored).