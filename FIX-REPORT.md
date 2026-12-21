# FIX-REPORT - nc-n1-8-harness: the review's findings, fixed

Task: REVIEW-RESULT.md (verdict FIX-FIRST, at fab729be8) against PLAN-nc-n1-8-harness.md. Every finding is
fixed and committed on the local branch, one commit per finding; nothing is deferred. CPU-only throughout -
no GPU test binary, no engine, no nvidia-smi/rocm-smi load was run here (the owed card work is the
manager's, listed at the foot). Relative paths only; scratch/ holds the run's logs.

Seven findings, seven commits (oldest first):

| finding | grade | commit | what changed |
|---|---|---|---|
| F1 | FIX-FIRST | 45cbb00a8 | nc_g2's final KL verdict now judges at the bar the run was given |
| F2 | FIX-FIRST | c291372ca | --config enforced whenever a config-using check is in scope |
| F5 | nit | dc5271feb | the dead ternary in nc_g2's parts list collapsed |
| F3 | minor | 5a0a98eb2 | nc_parity no longer double-slices the engine log |
| F4 | minor | 1e3ee17ab | the 64K read arm is the read's OWN log line, not a decoder's |
| F6 | nit | 166f241af | busy_sample's AMD parse anchored on the use (%) figure |
| F7 | nit (report) | 2a25a9c90 | the report's port table parity entry corrected 8097 -> 8096 |

## F1 (FIX-FIRST, correctness - gate verdict): nc_g2's final KL verdict ignored --bar-ratio

**Changed.** tools/nemochonk/nc_g2.py:170 - `NC.kl_verdict(kl_rows)` -> `NC.kl_verdict(kl_rows, a.bar_ratio)`.
The per-length G2 rows are each judged at the user's bar (kl_length passes bar_ratio into the row's own
pass_rule), but the whole's verdict re-judged every row at nc_cards.kl_verdict's default 1.5x. With a
tightened bar the two disagreed in the dangerous direction: `--bar-ratio 1.0`, kl=0.0012, floor=0.0010 -
the row printed FAIL (bar max(1.0*0.001, 1e-3)=0.001) yet the whole exited 0 PASS at 1.5x (bar 0.0015). A
KL gate that prints FAIL rows and exits 0 is a false-PASS path in the very tool whose job is the gate. Now
the verdict uses the bar the run was given, so the printed rows and the exit code agree. The default path
(1.5x) is byte-identical. **Pinned** by test_nc_cards.py's `test_verdict_respects_the_bar_ratio`: the same
row (kl=0.0012, floor=0.0010) PASSes at 1.5x (bar 0.0015) and FAILs at 1.0x (bar 0.001).

## F2 (FIX-FIRST, correctness - wrong-config hazard): --config not enforced with --g3-layouts only

**Changed.** tools/nemochonk/nc_cards.py:727 - the old guard `if not a.config and not a.g3_layouts:
ap.error(...)` let a run proceed on `--g3-layouts` alone with `a.config = None`. The g4/gm/parity scripts
then compose release_gate's `_config_pick` (tools/release_gate.py:1014), which - with no config named -
falls back to the beta install's MOST RECENTLY USED config, which the flag's own help warns "could name
another family's". The gate would run G4/GM/parity against another family's config and record its verdicts
under nemochonk. Now: no `--config` and anything beyond `--only g3` -> `ap.error` (g3's `--g3-layouts`
name their own configs; g2/g4/gm/parity all run against `--config`). Only `--only g3` may run config-less.
**Pinned** by test_nc_cards.py's `ConfigEnforcement` (four paths): config-less refused (exit 2),
layouts-alone refused (exit 2), `--only g3` runs config-less (rc 0), `--config` satisfies (rc 0). Confirmed
first-hand on the CLI: `nc_cards.py mangonel --dry-run` and `... --g3-layouts split4=/h/cfg4.json --dry-run`
both exit 2 with the new message; `... --only g3 --g3-layouts ... --dry-run` exits 0.

## F5 (nit): dead ternary in nc_g2's parts

**Changed.** tools/nemochonk/nc_g2.py:176 - `("needles: " + nd_detail) if ok_nd else ("needles: " +
nd_detail)` (both branches identical) -> one append `"needles: " + nd_detail`. The FAIL case loses no
information: needle_verdict's nd_detail already names the misses ("needle(s) not recalled: <size>: <why>"),
so one line serves both outcomes and no longer reads as if it meant to differ. `ok_nd` still drives the exit
code (nc_g2.py:177). No test needed (cosmetic; the verdict rule is already pinned by `Needle`).

## F3 (minor, measurement slice): nc_parity double-sliced the engine log

**Changed.** tools/nemochonk/nc_parity.py - cardrun's `read_engine_log` (tools/card_tests/cardrun.py:483)
already returns the log from `engine_mark` on, so the extra `[mark:]` with `mark = engine_mark` dropped a
further `engine_mark` bytes of THIS run's log whenever `--out` was reused over an existing engine.log
(engine_mark > 0); the read lines could be cut away. Both sites fixed: `decode_one` now reads the log whole
(`read_engine_log()`, its redundant `mark` parameter removed; `decode_phase`'s per-iteration mark dropped)
and `read_under_load` reads it whole too. Fresh-out runs (engine_mark == 0) are byte-identical. The failure
direction was fail-safe (a missing read arm -> FAIL), but the measurement was wrong on re-runs; now it is
right. No unit test (the slice is inside the server-backed workload; the plan's test module pins parsing
and verdicts, not the live server read - noted under "owed" below).

## F4 (minor, attribution): read_under_load's parse_read could catch a decoder's line

**Changed.** tools/nemochonk/nc_parity.py - the log was read AFTER the decoder threads join and
ds4_w4a8_kl.parse_read takes the LAST matching "prompt N tokens = ... (Y tok/s)" line, so a decoder
continuation completing after the 65K read (its own line, at the body's 30K/100K/250K size) became the
`read-<tokens//1000>k` figure - the checklist's arm is the 64K+ read's own tok/s. New module-level
`pick_read(log, want_tokens)` takes the READ_LINE match whose prompt token count is CLOSEST to want_tokens
(the read's own prompt size; the decoders sit at other sizes, so the read's line wins and a late decoder
cannot). `read_under_load` calls it with `--read-tokens`. **Pinned** by test_nc_cards.py's `PickRead`
(four cases): a late 250K decoder line no longer wins over the 65536 read; a 30000/100000 pair does not;
the read's re-state (same token count) is the same arm; no read line -> {} (the arm missing, which the
verdict reads as a fail).

## F6 (nit): busy_sample's AMD parse picked up non-utilisation figures

**Changed.** tools/nemochonk/nc_parity.py:77 - `re.findall(r"\b(\d{1,3})\b", ln)` over `rocm-smi --showuse`
output also matched the GPU index (the "0" in "GPU[0] use (%): 42"), biasing the recorded busy-pct downward.
AMD lines now anchor on `use \(%\):\s*(\d{1,3})` (the utilisation figure and nothing else); nvidia's
csv-noheader path (one figure per line) is unchanged. busy-pct is recorded and never compared (no verdict
effect, and a stray 0 cannot fake a stall - a stall needs EVERY value 0), but the recorded figure was wrong
on mortar; now it is right. A tool failure or an unmatched output still returns None -> the busy-pct arm is
missing -> the verdict reads it (fail-safe). **Pinned** by test_nc_cards.py's `BusySample` (four cases, the
card tool mocked - no GPU): "GPU[0] use (%): 42 / GPU[1] ... 0 / GPU[2] ... 55" reads [42, 0, 55] (the old
generic scan also caught the 0/1/2 indices); nvidia reads one figure per line; a failed tool and an
unmatched output are None.

## F7 (nit, report only): the report's port table misnamed parity's port

**Changed.** REPORT-nc-n1-8-harness.md:118-119 - the port band line said "8097 (parity), 8097 (gm)". The
code gives parity `port_base+5` = 8096 (nc_cards.py's `_parity_script`, :264) and gm `port_base+6` = 8097
(`_gm_script`, :247); no collision either way. The line now reads "8096 (parity), 8097 (gm)". No code moved.
(Verified against the source: g2 = port_base 8091, g3 = port_base+i, g4 = port_base+1 stepped per step,
gm = +6, parity = +5.)

## Verification run here (CPU-only)

- `tools/nemochonk/test_nc_cards.py` (the plan's named test module, run alone): **51/51 OK** - the original
  38 plus the 13 new pins above (F1 bar-ratio rule, F2's four config paths, F4's four pick_read cases, F6's
  four busy_sample cases). No assertion weakened; the test module is pure addition. Log: scratch/test-run.log.
- HIP syntax check, the brief's exact command (`python3 tools/hip_syntax_check.py --rocm
  /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`):
  **rc 0 - "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201"** (scratch/hip-check.log).
  Run, never deferred. No GPU code changed in this fix pass (Python tools only), so the result matches the
  base's record; no CUDA build is named by the plan and no CUDA code changed, so none was run.
- `nc_cards.py` dry-run sanity (nothing run, nothing ssh'd): `mangonel --dry-run --config dummy.json` rc 0
  (the generated scripts print with the claim line, the protocol blocks and the exact commands); the F2
  refusals and the `--only g3` config-less path confirmed at the CLI (above). Logs: scratch/dryrun*.log.

No GPU test binary, engine, or nvidia-smi/rocm-smi load was run here; no path outside the worktree was
touched (the HIP check's two toolchain folders are the brief's own command's arguments).

## GPU / card work owed to the manager (left unrun here, per the plan's "write, do not run")

These are the card runs that need a GPU and are the manager's - none is runnable on this box:

1. **The CPU golden reference + the engine's two dump arms**, then the G2 runs: `tools/nemochonk/goldens.py
   run` on mangonel's CPU at 2048 / 32768 / 120000 (the NCG1 goldens), the engine's `--dump-logits` test and
   floor arms per layout, then `nc_cards.py <host> --config <cfg> --g2-golden <dir>` (the KL gate).
2. **The past-128K needle runs** at 250K and 1M (the G2 check's `--needles` mode, delegated to
   tools/qwen4/long_ctx_check.py) - hours on mangonel's 4x T4.
3. **The G3 PERF-3 rows** per candidate layout per host under the timing guard (mangonel split4/split2 with
   the clocks locked, mortar card1-ram, paul p40-ram with GPU 1 idle) - the family's first floors (D-011) and
   the host-default pick (Ken Q2) read off them.
4. **G4** (1M smoke + pictures + drafting), **GM** (the long-ctx step on the family's config) and the
   **parity pair** (production Qwen4's rows first, then the family's - the comparison against production IS
   the gate) per host.

The original REPORT-nc-n1-8-harness.md's owed list stands; this fix pass changed no card-run behaviour beyond
the seven findings above, so the owed list is unchanged.

## Rules checked

Stayed inside the worktree (relative paths only; the HIP check's two toolchain arguments are the brief's own
command); no cd, no git stash, no pkill -f / pgrep -f; scratch files under scratch/ only; no sub-agents; no
questions asked; serve/qfn_engine.py untouched (no engine source edited); git add of named files only, never
`git add -A`; one commit per finding; no Co-Authored-By / Claude-Session / Assisted-by lines; no push (the
manager's job).