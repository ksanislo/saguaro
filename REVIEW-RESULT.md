# REVIEW-RESULT - nc-n1-8-harness (re-review after the FIX-FIRST pass)

Verdict: **MERGE**

Re-review of `git diff c6823bbd2..HEAD` (the six step commits + REPORT fab729be8 + the seven fix commits
45cbb00a8..7628c8012 + FIX-REPORT.md) against PLAN-nc-n1-8-harness.md and REPORT-nc-n1-8-harness.md. The
prior review (d0d7b95f9) gave FIX-FIRST on F1/F2; every one of the seven findings is now fixed, committed
one-per-finding, pinned by tests, and nothing is deferred.

## The seven findings, verified first-hand

- **F1 (FIX-FIRST, was: nc_g2's final KL verdict ignored --bar-ratio)** - FIXED (45cbb00a8).
  tools/nemochonk/nc_g2.py:170 now passes `a.bar_ratio` into `NC.kl_verdict`; the signature
  (nc_cards.py:543, `bar_ratio: float = G2MOD.BAR_RATIO_DEFAULT`) accepts it. The false-PASS path (FAIL
  rows printed, exit 0 at the default 1.5x) is closed; the default path is unchanged (same default in both
  places). Pinned by `test_verdict_respects_the_bar_ratio` (the same row PASSes at 1.5x, FAILs at 1.0x) -
  ran OK.
- **F2 (FIX-FIRST, was: --g3-layouts alone let g4/gm/parity fall back to the beta's most-recently-used
  config)** - FIXED (c291372ca). tools/nemochonk/nc_cards.py:727-736: no `--config` and anything beyond
  `--only g3` -> `ap.error` with the reason named. Re-ran the four CLI paths myself: config-less rc 2,
  layouts-alone rc 2, `--only g3 --g3-layouts ...` rc 0, `--config ...` rc 0 (logs scratch/review-dryrun-*.log).
  Pinned by `ConfigEnforcement` (four cases) - ran OK. No other behaviour moved: `--dry-run --config`
  still generates the scripts with the CLAIM line (`CLAIM nc-cards-mangonel`), protocol blocks and exact
  commands.
- **F3 (minor, was: nc_parity double-sliced the engine log)** - FIXED (5a0a98eb2). nc_parity.py: `decode_one`
  and `read_under_load` now read `read_engine_log()` whole (cardrun.read_engine_log already starts at
  engine_mark, tools/card_tests/cardrun.py:483); the redundant `mark` parameter and per-iteration mark are
  gone. Fresh-out runs (engine_mark == 0) byte-identical; reused --out no longer loses read lines.
- **F4 (minor, was: parse_read's last-line rule could attribute a decoder's line to the 64K read arm)** -
  FIXED (1e3ee17ab). New `pick_read(log, want_tokens)` (nc_parity.py:87-105) takes the READ_LINE match
  closest to the read's own prompt size; `read_under_load` calls it with `--read-tokens` (nc_parity.py:191).
  Verified ds4_w4a8_kl.READ_LINE (tools/card_tests/ds4_w4a8_kl.py:51-53) has exactly the five groups
  pick_read reads (tokens, reused, read, ms, tok/s) - present and matching. Pinned by `PickRead` (four
  cases incl. a late 250K decoder line and the no-line -> {} fail path) - ran OK.
- **F5 (nit, dead ternary in nc_g2's parts)** - FIXED (dc5271feb). nc_g2.py:176 is one append; `ok_nd`
  still drives the exit code (nc_g2.py:178).
- **F6 (nit, busy_sample's AMD regex caught the GPU index)** - FIXED (166f241af). nc_parity.py:77-85 anchors
  AMD on `use \(%\):\s*(\d{1,3})`; nvidia's csv-noheader path unchanged; tool failure / no match still
  None (the fail-safe). Pinned by `BusySample` (four cases, subprocess mocked - no GPU touched) - ran OK.
- **F7 (nit, report's port table)** - FIXED (2a25a9c90). REPORT-nc-n1-8-harness.md:119 now reads
  "8096 (parity), 8097 (gm)", matching the code (nc_cards.py:264 parity = port_base+5, :247 gm = port_base+6).

## Re-run first-hand (CPU-only, as the plan and brief demand)

- `tools/nemochonk/test_nc_cards.py` (the plan's named test module, run alone): **51/51 OK**
  (scratch/review-test-run.log). Pure addition over the prior 38 - no assertion weakened, no test turned
  from answered to refused/failing; 13 new pins for F1/F2/F4/F6.
- HIP syntax check, the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
  -j 16`): **rc 0 - "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201"**
  (scratch/review-hip-check.log). Run, never deferred.
- CUDA build: not named by the plan and no CUDA/engine source changed (the whole diff adds Python tools
  and docs); none run - the HIP check above is the plan-reachable compile gate.
- `tools/review_lint.py` on this file's predecessor: OK.

## Correctness / brief checklist

- **Feature OFF unchanged**: the diff touches no existing file - `git diff c6823bbd2..HEAD` outside
  tools/nemochonk/ and the three .md reports is empty; all six tools are new files nothing else imports
  except each other and the test. serve/qfn_engine.py untouched (no engine source edited anywhere in the
  diff). No generated-file rule applies.
- **Locks/threads/stdout**: no locks acquired in the new code; nc_parity's decode threads join before the
  log is read and each figure is emitted on its own `print(..., flush=True)` line; nothing else prints
  concurrently on a run.
- **Paths/secrets**: no path outside the repo in the tools (the generated scripts write only under
  $GATE_OUT on the host and /tmp/gpu-status per release_gate's own protocol); no secrets; the fix pass's
  scratch logs are under scratch/.
- **Tests exercise the change**: yes - every fix is pinned (F1 rule, F2's four CLI paths, F4's attribution,
  F6's parse), and the module needs no card, ssh, server or GPU. F3's slice fix is inside the server-backed
  workload and is reasoned-not-tested (FIX-REPORT says so; direction is fail-safe either way) - acceptable
  for a written-not-run harness, noted, not a finding.

## Plan conformance (PLAN-nc-n1-8-harness.md - binding items)

| plan item | status |
|---|---|
| Write (do not run) the card scripts: G2 KL vs the CPU reference | done - tools/nemochonk/nc_g2.py (563ece89b, c7531868c) |
| G3 PERF-3 row per candidate layout (4x T4 split, 2x T4, card+RAM, P40) | done - nc_g3.py + nc_cards.py's per-host layout tables (2cc90dfef) |
| G4 1M smoke + pictures + drafting | done - nc_g4.py (8297527fb) |
| GM | done - nc_cards.py's _gm_script (release_gate's long-ctx step) |
| Load-based parity test (checklist section 1) | done - nc_parity.py (18e18cad1) |
| Reuse p3_exit.py / release_gate.py rows | done - release_gate's protocol blocks composed, p3_exit's timing guard, called not copied |
| Each script prints PASS/FAIL lines and the exact command | done - verified in the dry-run output |
| Unit-test the parsing on canned outputs | done - test_nc_cards.py, 51/51 (4e6487e29 + the fix pins) |
| Commits on the local branch | done - 7628c8012 is local HEAD; pushing is the manager's |

No required item missing or deferred. The report's open questions 1-3 are manager / N1.1 decisions (the
engine's dump interface does not exist in this tree yet), not coder defects.

## GPU work owed to the manager (never runnable here - listed per the brief)

1. The CPU reference: `tools/nemochonk/goldens.py run` at 2048 / 32768 / 120000 on mangonel's CPU, the
   engine's dump arms per layout, then the G2 runs (`nc_cards.py <host> --config <cfg> --g2-golden <dir>`).
2. The past-128K needle runs at 250K / 1M (G2's `--needles` mode).
3. The G3 PERF-3 rows per candidate layout per host under the timing guard.
4. G4 (1M smoke + pictures + drafting), GM and the parity pair (production Qwen4 rows first) per host.

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; the diff adds
tools and docs only - no engine, protocol or serving behaviour).