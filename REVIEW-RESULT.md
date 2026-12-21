VERDICT: FIX-FIRST

# REVIEW-RESULT - nc-n1-8-harness (NemoChonk N1.8, the card harness rows), at fab729be8

Read-only review of `git diff c6823bbd27fa29cb0ed486c56b12f25f3c08cc26..HEAD` (seven commits: the six steps
563ece89b / c7531868c / 2cc90dfef / 8297527fb / 18e18cad1 / 4e6487e29 plus the report fab729be8) against
PLAN-nc-n1-8-harness.md (ref/PLAN-nemochonk.md row N1.8) and REPORT-nc-n1-8-harness.md. Seven files,
+2068/-0, all new: tools/nemochonk/{nc_cards,nc_g2,nc_g3,nc_g4,nc_parity,test_nc_cards}.py + the report.
No existing file moves - feature-OFF behaviour is byte-identical by construction; serve/qfn_engine.py
(generated) untouched; no test changed from answered to refused, no assertion weakened (the test module is
pure addition).

## What I ran here (CPU-only, as the plan asks - write, do not run the card work)

- `/opt/llm/saguaro/.venv/bin/python tools/nemochonk/test_nc_cards.py` - **38/38 OK** (re-run first-hand).
- `python3 tools/nemochonk/nc_cards.py mangonel --dry-run --config dummy.json` - rc 0: the generated scripts
  print with the claim line, the protocol blocks and the exact commands; NOT-RUN entries name their missing
  input (scratch/dryrun.log).
- HIP syntax check, the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`)
  - re-run first-hand here: **"src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201"**
  (scratch/hip-check.log; ~11 min, output is the tool's pass criterion, matches the report's rc-0 claim).
  Not deferred. No CUDA code changed and the plan names no CUDA build (no `-DCMAKE_CUDA_COMPILER` step exists
  in PLAN-nc-n1-8-harness.md), so none was run; no GPU test, engine or nvidia-smi load was run.
- Every called API verified present with the used signature: release_gate's `_config_pick/_restore_block/
  _hold_block/_stop_block/_paul_recheck/_vram_block/ssh_run/AWAY_RC/STATUS_FILE/PAUL_HOLD/now/HOSTS/
  remote_shell`, gate/run.py's `HOST_VENDORS/HOST_CARDS/clocks_state/clock_pin/CLOCK_CMD_DEFAULT`,
  gate/g2.py's `pass_rule(kl_mean, floor_mean, bar_ratio)`, gate/g3.py's `pass_rule(rows, tolerance)`,
  gate/g4.py's `pass_rule(steps)/SKIP_RC`, cardrun's `verdict/ask/tokenize_count/write_test_config/
  CardServer(.start/.read_engine_log/.restart/.wait_ready/.stop)/AnswerError`, park_build's
  `build/make_body`, ds4_w4a8_kl's `parse_read`, maya_golden's `bench_command`, maya_bench's
  `parse_record`, card_tests/p100_kl.py's `load/compare`, nemochonk/ncg.py's `read`, and the four delegated
  tools' CLIs (long_ctx_check `--pair-tokens/--long-tokens/--root/--out`, served_smoke, vision_smoke
  `--saves`). All match.

## Findings

### F1 (correctness, gate verdict - FIX-FIRST) - nc_g2.py's final KL verdict ignores --bar-ratio

tools/nemochonk/nc_g2.py:170 `ok_kl, kl_detail = NC.kl_verdict(kl_rows)` - no bar_ratio passed, so
nc_cards.kl_verdict (tools/nemochonk/nc_cards.py:543) re-judges every row at the default 1.5x. But each
row's own PASS/FAIL was computed at the user's bar (nc_g2.py:77 passes `bar_ratio` into kl_length's
kl_verdict call) and is what the printed `G2 <len> ... PASS|FAIL` lines carry (nc_g2.py:149-151). With a
tightened bar the two disagree in the dangerous direction: `--bar-ratio 1.0`, kl=0.0012, floor=0.0010 ->
the row prints FAIL (bar max(1.0*0.001, 1e-3)=0.001) yet the whole exits 0 PASS at 1.5x (bar 0.0015). A KL
gate that can print FAIL rows and exit 0 is a false-PASS path in the very tool whose job is the gate.
Fix: pass `a.bar_ratio` at nc_g2.py:170 (one line). Default-path behaviour is unchanged either way.

### F2 (correctness, wrong-config hazard - FIX-FIRST) - --config is not enforced when only --g3-layouts is given

tools/nemochonk/nc_cards.py:727 `if not a.config and not a.g3_layouts: ap.error(...)` - a run with only
`--g3-layouts` proceeds with `a.config = None`, and then the g4/gm/parity scripts' `_config_pick`
(tools/release_gate.py:1014) falls back to the beta install's MOST RECENTLY USED config - which the flag's
own help (nc_cards.py:667-669) says "could name another family's". The gate would then run G4/GM/parity
against another family's config and record its verdicts under nemochonk. Fix: require --config whenever any
of g4/gm/parity will run (i.e. drop the `and not a.g3_layouts` escape, or refuse when a.config is None and
--only names a config-using check).

### F3 (minor, measurement slice) - nc_parity double-slices the engine log

tools/nemochonk/nc_parity.py:120-121 and :163-164: `self.server.read_engine_log()[mark:]` with
`mark = self.server.engine_mark or 0` - but `read_engine_log` (tools/card_tests/cardrun.py:483) already
returns the log from `engine_mark` on. Slicing `[engine_mark:]` of that drops a further engine_mark bytes
of THIS run's log whenever `--out` is reused over an existing engine.log (engine_mark > 0), so the read
lines can be cut away. Fresh-out runs (engine_mark == 0) are unaffected; the failure direction is a missing
read arm -> FAIL (fail-safe), but the measurement is wrong on re-runs. Fix: slice the raw log from `mark`
(e.g. cardrun.read_log(server.engine_log, mark)), or drop the second slice.

### F4 (minor, attribution) - read_under_load's parse_read can catch a decoder's line, not the 65K read

tools/nemochonk/nc_parity.py:154-166: the mark taken after `sleep(2.0)` is `engine_mark`, which never
advances, so it excludes nothing; the log is read AFTER the decoder threads join (:161-162), and
ds4_w4a8_kl.parse_read takes the LAST matching line (tools/card_tests/ds4_w4a8_kl.py:156-166). A decoder
continuation request completing after the 65K read prints its own "prompt N tokens = ..." line and becomes
the `read-<tokens//1000>k` figure. The checklist's arm is the 64K+ read's own tok/s. Fix: filter the
parsed line by `read["tokens"] >= read_tokens` (or parse before the join), or label the arm from the
request actually measured.

### F5 (nit) - dead ternary in nc_g2's parts

tools/nemochonk/nc_g2.py:176: `("needles: " + nd_detail) if ok_nd else ("needles: " + nd_detail)` - both
branches identical; the FAIL case loses no information (nd_detail names the misses) but the ternary reads
as if it meant to differ.

### F6 (nit) - busy_sample's AMD parse picks up non-utilisation figures

tools/nemochonk/nc_parity.py:77-78: `re.findall(r"\b(\d{1,3})\b", ln)` over `rocm-smi --showuse` output
also matches the GPU index (the "0" in "GPU[0] use (%): 42"), biasing the recorded busy-pct downward.
busy-pct is recorded and never compared (nc_cards.py:491), and a stray 0 cannot fake a stall (a stall needs
EVERY value 0), so no verdict effect - but the recorded figure is wrong on mortar. Fix: anchor on the
"use (%)" figure.

### F7 (nit, report only) - the report's port table misnames parity's port

REPORT-nc-n1-8-harness.md:118-119 says "8097 (parity), 8097 (gm)"; the code gives parity port_base+5 =
8096 (nc_cards.py:264) and gm port_base+6 = 8097 (nc_cards.py:247). No collision either way; the report
line should read 8096/8097.

### Checked and clean

- Claim/protocol: one claim per g3 loop (nc_cards.py:202-204, pinned by the test at
  test_nc_cards.py:329), the always-restore trap and the agents' hold compose from release_gate's own
  blocks; the production-refusal guard (nc_cards.py:721-725) blocks both PRODUCTION and a beta named
  "saguaro".
- Timing guard (nc_cards.py:322-357) reproduces p3_exit's rules on gate/run.py's own tables; unreadable
  facts refuse, never pass (collect_facts, :360-379); the tests pin all three refusals and the silences.
- Verdicts call the gates' own rules (g2/g3/g4 pass_rule) - stated once, not copied; nothing-measured,
  zero-figure, missing-arm, no-baseline and never-run-needle all FAIL (nc_cards.py:401-561, tests).
- Threads/stdout: nc_parity emits only from the main thread; the sampler's list is read after join
  (nc_parity.py:256-262) - no interleaved lines, no nested lock.
- No paths outside the repo in the code beyond the card hosts' own /tmp and beta-install paths (the
  release_gate convention - those run on the manager's hosts, not here); no secrets.

## Plan conformance

| # | PLAN item (PLAN-nc-n1-8-harness.md / ref/PLAN-nemochonk.md N1.8) | status |
|---|---|---|
| 1 | G2 KL vs the CPU reference (tools/nemochonk goldens) | done - c7531868c (nc_g2.py) + g2 check in 563ece89b |
| 2 | G3 PERF-3 row per candidate layout (4x T4 split, 2x T4, one card + RAM, P40) | done - 2cc90dfef (nc_g3.py); LAYOUTS at nc_cards.py:76-78 match the plan's four |
| 3 | G4 1M smoke + pictures + drafting | done - 8297527fb (nc_g4.py: smoke/pictures/pictures-saves/1m steps) |
| 4 | GM | done - 563ece89b (nc_cards.py:241-257, release_gate's long-ctx step on the family config) |
| 5 | Load-based parity test (NEW-MODEL-CHECKLIST section 1: real 100K-250K agent contexts under load) | done - 18e18cad1 (nc_parity.py; sizes 30000/100000/250000, stall hunt, baseline-is-the-gate) |
| 6 | Reuse tools/p3_exit.py / release_gate.py rows | done - 563ece89b (the protocol blocks and the timing guard compose from RG/GATERUN, called not copied) |
| 7 | Each script prints its PASS/FAIL lines and the exact command to run it | done - every generated script echoes "the command:" and ends in the house PASS:/FAIL: line (nc_cards.py:147-152; dry-run verified here) |
| 8 | Unit-test the parsing on canned outputs | done - 4e6487e29 (test_nc_cards.py); 38/38 re-run first-hand here |
| 9 | Commits on the local branch (write, do not run - no card) | done - six step commits + the report; nothing GPU was run here; the owed card list is the report's, and stands |

No required item is outstanding; F1/F2 are correctness fixes inside delivered items, not skipped items.
The report's open questions 1-3 (the engine's dump interface, the floor's reading, the family's
registration) are decisions/inputs for the manager and N1.1, correctly left open - not defects of this run.

## Rules checked

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent from this worktree; the change adds
tools only - no runtime, engine, config or spec surface moves; the E1 / PERF-1 / PERF-3 / PERF-6 / D-011
ids the code names are the gates' existing rules, called unchanged).

## GPU work owed to the manager (left unrun here, per the plan's "write, do not run")

The report's owed list stands and is the manager's: (1) the CPU golden reference (`goldens.py run` at
2048/32768/120000) + the engine's two dump arms, then the g2 runs; (2) the G3 rows per candidate layout per
host under the timing guard; (3) G4 / GM / the parity pair (production Qwen4 baseline first); (4) the
250K/1M needle runs. No CUDA/HIP test binary, engine or nvidia-smi load was run in this review.

REVIEW-RESULT.md the only file written and committed; no code edited; relative paths only (the HIP
check's two toolchain arguments are the brief's own command); no cd, no git stash, no pkill -f / pgrep -f;
scratch files under scratch/ only; no sub-agents; no questions asked; no Co-Authored-By / Claude-Session /
Assisted-by lines; no push (the manager's job).