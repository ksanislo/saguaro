# REPORT-nc-n1-8-harness - NemoChonk N1.8: the card harness rows (written, not run - no card)

Task: PLAN-nc-n1-8-harness.md (ref/PLAN-nemochonk.md row N1.8). Base: saguaro/q1-int-nc0 (c6823bbd2).
Branch: saguaro/q1-nc-n1-8-harness (local; six commits, one per step below).

## What changed

The manager's card scripts for NemoChonk, written and unit-tested but never run (this box has no card;
the run's GPU work is the manager's - the owed list below). Five files under tools/nemochonk/, all built
from what exists, called and never copied:

- **nc_cards.py** - the entry (p3_exit.py's shape): per host (mangonel / mortar / paul) five checks -
  g2, g3, g4, gm, parity - generated as bash scripts over ssh that reuse release_gate's card protocol
  (claim line in the host's /tmp/gpu-status under this run's tag `nc-cards-<host>`, the always-restore
  trap, the agents' hold, production stopped once its own /metrics says nothing is in flight, Paul's
  GPU-1 recheck, the VRAM check) and the timing guard (p3_exit's: a foreign CLAIM line, the clock lock on
  mangonel's 4x T4, Paul's GPU 1 idle - gate/run.py's own host tables). Every generated script echoes its
  exact command and ends in the house PASS:/FAIL: line. One results file per host
  (scratch/nc-cards/nc-cards-<host>.json) with PASS / FAIL / REFUSED / NOT-RUN per check; --table,
  --dry-run, --only; exit 0/1/2 as p3_exit's. The pure verdicts live here and are the gates' own rules:
  KL via gate/g2.py's pass_rule (1.5x the same session's floor, the 1e-3-nat floor included), PERF-3 via
  gate/g3.py's pass_rule (PERF-1's tolerance), G4 steps via gate/g4.py's pass_rule (a step's exit code,
  77 SKIP).
- **nc_g2.py** - the G2 KL check: per prompt length (2048/32768/120000) reads the manager's llama.cpp
  3ea58b12 CPU golden (NCG1, tools/nemochonk/goldens.py run's output) and the engine's two dump arms
  (test = load 1, floor = the same bodies from a second load - ds4_w4a8_kl's rule), compares with
  p100_kl.py's own KL, judges with g2's pass_rule. Past 128K (the reference is verified nowhere -
  llama.cpp to 128K, #35028) --needles delegates 250K/1M to tools/qwen4/long_ctx_check.py: the planted
  vault-code recall IS the needle (Basalt's method, Ken Q9). Missing inputs refuse AWAY (254) naming
  every missing file.
- **nc_g3.py** - the PERF-3 row per candidate layout (the only speed measure, Ken Q1; the plan's layouts:
  mangonel split4 / split2, mortar card1-ram, paul p40-ram): drives the install's own bench
  (maya_golden.bench_command - the nightly's builder), parses the result line's decode median, the
  several-at-once section and the 8K reads into canonical PERF3 rows, prints PERF3-NOTMEASURED for the
  arms today's tools cannot measure (gate/g3.py's COVERAGE: read32k, ttft-load, decode-during-65k-read,
  resume, edits) - reported, never passed silently. The first rows become the family's floors (D-011);
  against --baseline the verdict is PERF-1's rule - that is how the candidate layouts are read against
  each other for the host-default pick (Ken Q2; the pick stays the manager's).
- **nc_g4.py** - the feature gate on the tools that already do the plan's three: smoke (served_smoke.py:
  answer/stream/thinking/tool/parallel/drafting - the MTP chain's acceptance line rides there), pictures
  and pictures-saves (vision_smoke.py, --saves; the Pixtral tower through the external vision process,
  D-012), 1m (long_ctx_check.py --long-tokens 1048576, the trained length). Each step's exit code is its
  verdict; the whole is judged by g4's own rule.
- **nc_parity.py** - the load-based parity test (docs/NEW-MODEL-CHECKLIST.md section 1) on a test copy of
  the config (cardrun's rule: its own port/log/sessions, nothing written into the install): 4 conversations
  at ~30K/100K/250K decoding (bodies sized by the server's own /tokenize through park_build.py), a 64K+
  read arriving under 3 decoding, a displaced conversation brought back, the engine restarted with all
  saved, 10 minutes of tokens a minute and per-card busy % sampled every second (nvidia-smi / rocm-smi),
  with PARITY-STALL for every all-zero stretch. The verdict FAILs on a stall, on a missing arm and on no
  baseline (the comparison against production Qwen4 on QFN IS the gate); with one, every shared arm must
  match or beat within the tolerance (seconds arms lower-better, busy-pct recorded, never compared).
- **test_nc_cards.py** - the parsing unit tests (below).

Commits (one per step, local branch):
1. 563ece89b the harness core (nc_cards.py)
2. c7531868c the G2 helper (nc_g2.py)
3. 2cc90dfef the G3 helper (nc_g3.py)
4. 8297527fb the G4 helper (nc_g4.py)
5. 18e18cad1 the parity helper (nc_parity.py)
6. 4e6487e29 the tests (test_nc_cards.py) + the two script fixes they found

## Tests run and results

- `/opt/llm/saguaro/.venv/bin/python tools/nemochonk/test_nc_cards.py` - **38/38 OK** (the plan's
  "unit-test the parsing on canned outputs": the PERF3 / PARITY / NEEDLE / G2 grammars and rules,
  nc_g3.parse_bench_output on the bench's own result line, the timing guard's refusals on canned host
  facts, the generated scripts' claim/command/protocol/NOT-RUN shape, the record's verdicts). The tests
  found two script bugs, both fixed in commit 6 (the g2 script's echoed command referenced a removed
  variable; the g3 loop claimed the cards once per layout instead of once around the loop).
- `nc_cards.py mangonel --dry-run` - rc 0: the generated scripts print with the claim line, the protocol
  blocks and the exact commands (nothing run, nothing ssh'd).
- HIP syntax check, the brief's exact command
  (`python3 tools/hip_syntax_check.py --rocm /data/llm/toolchains/rocm-7.1-syntax
  --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201 -j 16`): **rc 0 - "src/ 101 of 101,
  engines/qfn 82 of 82 HIP compiles clean for gfx1201"** (no GPU code changed in this task; the check was
  run anyway, never deferred - the result matches the base's record at c6823bbd2).

No GPU, no engine, no nvidia-smi load was run here; no path outside the worktree was touched (the HIP
check's two toolchain folders are the brief's own command's arguments).

## Owed to the manager (GPU / card work - none of it runnable here)

1. The CPU reference itself: `tools/nemochonk/goldens.py run` on mangonel's CPU for the full model at
   2048 / 32768 / 120000 tokens (the plan's ~3-6 h of host CPU, at an idle time), the NCG1 goldens +
   the engine's two dump arms per layout into the manager's golden folder; then
   `python3 tools/nemochonk/nc_cards.py <host> --config <cfg> --g2-golden <dir>` on each host.
2. G3 per candidate layout per host (mangonel split4/split2, mortar card1-ram, paul p40-ram under his
   idle rules): `nc_cards.py <host> --g3-layouts name=cfg,... --config <cfg>` - timing-guarded (clocks
   locked on mangonel's 4x T4, GPU 1 idle on Paul's box); the rows become the family's floors (D-011)
   and the host-default pick (Ken Q2) reads off them.
3. G4 (1M smoke + pictures + drafting), GM (the long-ctx step on the family's config) and the parity
   pair (production Qwen4's rows first, then the family's - the comparison is the gate) per host.
4. The needle runs at 250K / 1M (the G2 check's --needles mode) - the past-128K check.

## Open questions (decisions or inputs only the manager / N1.1 can settle)

1. **The engine's logits dump interface** (N1.1's): nc_g2.py's KL mode reads p100_kl.py's dump format
   (int32 vocab, int32 rows, FP32 rows; an NCG1 with a `logits` record reads too) and prints the command
   template it expects (`<engine> --model ... --dump-logits ... --tokens-file ...`). The family's engine
   does not exist in this tree yet; when N1.1 lands, its dump flag must produce one of those formats (or
   nc_g2.load_logits grows a third reader).
2. **The G2 floor's reading**: "1.5 x the base-vs-base floor" (PLAN-nemochonk section 7) is implemented
   as the house rule - the same bodies answered a second time from a second load of OUR engine (the
   session's run-to-run floor, ds4_w4a8_kl's "the only thing a KL means anything against"), because the
   CPU reference's logits are saved once and cannot be re-run per session. If the manager meant two
   llama.cpp CPU runs as the floor, the floor arm's file is simply swapped in (floor-<len>.bin).
3. **The family's registration** (N1.1 / N1.5): serve/models.py, tools/config_names.py's engine plan and
   long_ctx_check.py's engine list do not know nemochonk yet; the gm / needle / parity steps delegate to
   tools that read the engine from the config, so they need the family registered before they accept a
   nemochonk config.
4. **The needle mode's cost**: long_ctx_check.py has no item-skip flag, so each needle size also runs
   grow-ctx (to the config's max-context) and the pair item at the same size - on mangonel's 4x T4 a 1M
   needle run is hours. If that is too heavy, the sizes can be run per host as the manager sees fit
   (--needles names them).
5. **The parity bus figure**: the checklist's stall hunt names "every card and the bus"; the tool samples
   the cards' busy % (nvidia-smi / rocm-smi) and flags all-zero stretches - the bus's own figure is left
   to the manager to read off the box during the run.
6. The 8091-8099 band: the harness takes --port-base 8091 (g2), 8092-8095 (g3's layouts), 8092-8095
   (g4's steps), 8097 (parity), 8097 (gm) - within win4.sh's test-server band; a host whose production
   sits inside it needs the bases moved (--port-base).

## Rules checked

Stayed inside the worktree (relative paths only; the HIP check's toolchain arguments are the brief's own
command); no cd, no git stash, no pkill -f / pgrep -f; scratch files none needed (the tests write
nothing outside scratch/ - they do not write at all); no sub-agents; no questions asked; serve/qfn_engine.py
untouched; no GPU / engine / nvidia-smi load; commits per step, git add of named files only, no
Co-Authored-By / Claude-Session / Assisted-by lines; the report force-added past the shared clone's
info/exclude per the house pattern (int-14o's open question 5, int-nc0's I2).