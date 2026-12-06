# REPORT-rp1-repeatability-p40 - rp1 prepared and handed to the card: what changed, the tests, and the GPU batch left to the manager

Base: saguaro/q1-rp1-repeatability-p40 (787351163). Plan: PLAN-rp1-repeatability-p40.md (Ken 12-05, "where do
run-to-run answer differences come from? A repeatability test on Paul's P40").

This run's owner rule forbids anything that uses a GPU (no engine, no CUDA/HIP binaries, no nvidia-smi load) and
stays inside the worktree, so the plan's card batch - the part that produces the per-arm answers - was NOT run
here. What the plan needs before that batch ("prepare everything first (configs, script), then ONE batch") is
done, committed in two steps, and the batch is one command for the manager under the plan's card protocol
(§5 below). Two commits:

- 99cf64358  rp1 step 1: tools/card_tests/p40_repeatability_report.py - the table's comparison logic, pure and
             CPU-only, and its 15-test module.
- 0561451b6  rp1 step 2: tools/card_tests/p40_repeatability.py - the batch itself, plus the report's
             vs-reference column fix.

No engine code changed; serve/qfn_engine.py and engines/qfn/serve/server.py are untouched (nothing owed to
tools/saguaro/extract_qfn_engine.py). No file outside the worktree was read, listed or written; the only remote
command was `ssh paulish 'echo OK; hostname'` (connectivity, nothing else). No GPU was touched.

## 1. What the investigation settled (the arms, on the engine's own switches)

The plan's arms map onto switches that exist in this tree, with two corrections the plan could not have known
from the command line alone:

- **A default** - the production config untouched. On the P40 that config carries (saguaro.py's
  write_config_qwen4, saguaro.py:10744): `--spec 3 --spec-min-p 0.7 --mtp <drafter>` (saguaro.py:10791-10793),
  the GENERIC_ENV keys (tools/qfn_fit.py:112: `SAGUARO_ELASTIC_SLOTS=1`, `SAGUARO_ELASTIC_SLOTS_GIVE=1`,
  `SAGUARO_ELASTIC_IDLE=1`, park/slot-grid keys) and the PASCAL_ENV keys (tools/qfn_fit.py:127-128:
  `SAGUARO_Q8_SM60=1`, `SAGUARO_MTP_Q8_SM60=1`).
- **B SAGUARO_ELASTIC_SLOTS_GIVE=0** - the engine reads the key once (generate.cpp:250-256: any value but "0"
  is on), so =0 turns the slot-give path off. CAVEAT the batch will measure: the give path serves the **--batch
  slot sessions** (generate.cpp:224-228; tools/qfn_fit.py:107-111: "Nothing of it does harm without --batch
  slots (the slot keys just do nothing)"), and a single-card Qwen4 config runs parallel 1 (saguaro.py:10822-10824)
  with no --batch - so on this layout B is expected to be a no-op against A. If it is, the plan's second
  candidate source is ruled out for this layout, which is a result, not a failure.
- **C drafting off** - the plan's literal `--spec 0` is NOT usable: a native (IQ) pack refuses `--spec < 2` at
  start (generate.cpp:4456-4460) and Qwen4's config always carries `--native` (saguaro.py:10789). The engine's
  own no-draft switch is `--mtp-max-t 1` - the setup turns drafting off exactly that way (saguaro.py:10135-10136,
  "drafting: off on this layout (--mtp-max-t 1)") - which makes the MTP window one token (generate.cpp:14083:
  S_mtp = min(mtp_max_t, spec)). `--suffix-draft 0` joins it because the prompt lookup drafts on its own (its
  default is 3, generate.cpp:926; the serial loop takes a lookup window at generate.cpp:24658-24666) even with
  the MTP window at one. C is therefore plain greedy: no speculation of any kind - the "plain" the plan's
  earlier finding compared against. `--spec 3` and `--mtp` stay (the native pack's floor; the setup's no-draft
  layout keeps the drafter loaded).
- **D** = B + C.
- **E drafting on, window fixed** - `--suffix-draft 0 --spec-min-p 0`. What varies run to run is the WINDOW
  CHOICE, and it has exactly two adaptive legs in the serial loop: DraftPolicy's per-round lookup pick
  (generate.cpp:24662; the policy "learns both sides online" from measured round times,
  include/strata/spec/draft_policy.hpp:1-15) and the `--spec-min-p` shrink (generate.cpp:24647-24649: the window
  grows while the draft probabilities stay >= 0.7, the config's value, saguaro.py:10791). `--lookup-chain` is 0
  by default and the config does not set it (generate.cpp:932), and SAGUARO_SPEC_COST is off by default
  (generate.cpp:14089), so with those two flags removed every window is the `--spec` window - 3 tokens - fixed,
  MTP on. The plan's `--adapt-every 0` is the adaptive EXPERT tier's swap interval (generate.cpp:826-832), not
  the drafting window; it does not fix the window, so E uses the two flags that do.

The five prompts are not in the tree (the 12-05 finding's originals were not committed), so the batch defines
its own deterministic set: three fixed short prompts and two fixed-seed word-fillers (~4 characters a token) of
~4K and ~8K tokens, each long one ending with one summarizing instruction so the answer is bounded and full of
the near-ties the plan is about (p40_repeatability.py's `prompts()`; the dry run prints every prompt's sha).

## 2. What changed (files)

- **tools/card_tests/p40_repeatability_report.py** (new, 99cf64358 + the column fix in 0561451b6): the plan's
  three figures per (arm, prompt) out of the batch's runs.jsonl - runs identical to each other yes/no (the
  cell's answer shas), the first differing position (first differing CHARACTER against the cell's majority
  answer: the server's API carries no token ids - serve/server.py's chat answer is content + finish_reason +
  usage - so a character position is the proxy, exact wherever the runs' token counts are equal, which the row
  prints per run), and the plain-vs-arm differences against the reference arm's (--ref, C by default) majority
  answer. Fail-closed on a half-written runs.jsonl line; tolerates a missing reference arm and a resumed
  batch's short cells. CLI: `--report-only`-style use as `p40_repeatability_report.py <runs.jsonl> [--ref C]`.
- **tools/card_tests/test_p40_repeatability_report.py** (new, 99cf64358): 15 tests for the above, CPU only.
- **tools/card_tests/p40_repeatability.py** (new, 0561451b6): the batch. Per (arm, run): a FRESH server
  (cardrun.CardServer on port 8096, the plan's port; its own session folder removed the moment that run's
  server stops - the 12-02 incident's lesson, as p40_sweep.sh), the 5 prompts in fixed order at temperature 0
  with max_tokens 256 (the plan's 64-256; an early stop is recorded with its finish_reason and token count),
  three p40_gpu_state samples per run, one runs.jsonl line carrying the arm's changes, the card state and every
  probe's text/sha/tokens/finish. The config's gpu is guarded to exactly the one card `--gpu` names (default 1:
  the plan's "GPU 1 ONLY - never GPU 0"), and a card nvidia-smi does not call a P40 is refused (ALLOW_OTHER_GPU=1).
  llama-swap's /running is checked before EVERY run and EVERY prompt (p40_sweep.sh's fail-closed busy_check,
  ported: an unknown row shape lands in the refuse arm) - the plan's "stop at once if Paul's own requests
  arrive at :8080 for his models". `--dry-run` prints the plan and touches nothing; `--report-only` prints the
  table; `--only`/`--runs` scope it; a re-run resumes around the (arm, run) pairs already in runs.jsonl; the
  out folder defaults OUTSIDE any install tree (an --out inside one is refused); SAGUARO_TEST_EXE names the
  beta's candidate engine the way the other card tools take it (cardrun.test_exe). Each run's engine log,
  serve log and test config stay under the out folder for forensics; a failed run stops the batch with the
  engine log's tail and still prints the table of what ran.

## 3. Tests run and their results

Only the plan's-named-modules rule and the owner rule were in play; the plan names no test module, so the only
module run is the one this task added (the house pattern for a new card tool - t1's report did the same):

- `python3 -m unittest tools.card_tests.test_p40_repeatability_report` - **15 tests, OK** (CPU only: no
  server, no card, no GPU; its temp files under the git-ignored scratch/). Covers first_difference's
  equal/mid/prefix/empty cases, cell_verdict's identical and differing cells with their positions, the majority
  tie-break (1-vs-1 to the first run, 1-vs-2 to the majority), vs_reference's count and first position,
  runs.jsonl parsing (blank lines skipped, a malformed line an error), and the rendered table carrying every
  arm, prompt and verdict. Two expectation bugs of mine were caught and fixed here (a 1-vs-2 count is not a
  tie; "OK"/"Ok" and "sat"/"sit" differ at character 1 and 9, not 0 and 11); the module's own unpack bug
  (majority returns 3 values) was caught and fixed the same way.
- Verification that is not a test module (all CPU-only, all against scratch/ fakes, nothing started):
  py_compile clean on both new modules; `--dry-run` against a fake config prints the five arms, the five
  prompt shas and the wall estimate (~3.5 h for 25 runs) and writes nothing; `apply_arm` replaces the config's
  `--spec-min-p` (E: 0.7 -> 0), appends the absent flags (C: `--mtp-max-t 1 --suffix-draft 0`) and leaves the
  source config untouched; `gpu_guard` refuses `gpu: [0]` and `[1, 2]` and accepts `[1]` and `"1"`;
  busy_check's inflight parser reads `active_requests`/nested descriptors and never reads a config limit like
  `max_queue_size` as work; a synthetic 15-line runs.jsonl renders the full table through `--report-only`
  (identical/distinct/first-diff/vs-C columns, per-arm summary); resume skips completed (arm, run) pairs
  (5 of 5 done for arm B -> "to run: 0").
- Not run: every other test module in the tree (the plan names none; the owner rule refuses the card side).

## 4. What the batch will answer (what to read in the table)

Per arm and prompt, the plan's three figures; per arm, the summary line "N/5 prompts identical across all
their runs". The readings the investigation suggests, to be confirmed or refuted by the batch:

- **B vs A** identical everywhere would rule out the slot-give path on this layout (no --batch at parallel 1,
  §1) - the plan's second candidate source dies here, and the runs.jsonl line records the change so the
  no-op is visible, not assumed.
- **C** is the plain-greedy reference: if C's runs are not all identical, fresh-start nondeterminism exists
  with no drafting at all, and every other arm's "vs-C" column is measured against a moving baseline (the
  table prints C's own identical column first, so that shows up directly).
- **E vs C** is the plan's first candidate source isolated: same prompts, same fresh starts, MTP on but the
  window fixed at 3 - any E-vs-C difference is the window WIDTH's effect on the greedy pick (the plan's
  "~1-4 tokens in 200 differ from plain greedy" on near-ties), and any run-to-run difference WITHIN E would
  mean something still varies with the window fixed (a DraftPolicy leg the two flags missed, or the engine).
- **A vs C** reproduces the 12-05 finding on this card: the default arm's answers against plain greedy.

## 5. The GPU batch - left to the manager (the plan's card protocol, one window)

On paulish, from the checkout the beta's engine belongs to (this tree or the beta's, same tools/):

1. Engine: build or reuse the beta's saguaro-qfn; for a candidate build set
   `SAGUARO_TEST_EXE=<binary or build folder>` (the batch prints the exe it started, so a PASS cannot be read
   as the install's engine passing).
2. Config: the plan's "own config copy on port 8096, own sessions/var" - the batch derives its own per-run
   test copy from `CFG` (port 8096, its own session folder per run, no api_key), so `CFG=` may name the
   production config directly (it is only read) or the manager's own copy of it; check the copy's `gpu`
   names exactly card 1 and note its `--spec`/`--spec-min-p`/`--batch` args (the batch records each arm's
   changes per run regardless). `--dry-run` first: it prints the plan and the prompt shas, touches nothing.
3. CLAIM line in Paul's /tmp/gpu-status.
4. Unload production: `curl -s -X POST http://127.0.0.1:8080/api/models/unload/qwen4-35b-a3b`.
   (Optionally pin the /running shape once with `CFG=... ./tools/card_tests/p40_sweep.sh --check-only`.)
5. Run the batch back to back (~3.5 h; resume-safe if interrupted):
   `CFG=<config> PYTHON=<beta venv python> ./tools/card_tests/p40_repeatability.py`
   It stops at once if llama-swap shows production serving or loaded again.
6. Reload production with one request (expect HTTP 200).
7. Remove the CLAIM.
8. The table: `./tools/card_tests/p40_repeatability.py --report-only --out <the batch's folder>` (or
   `tools/card_tests/p40_repeatability_report.py <folder>/runs.jsonl`); paste it and the per-arm readings into
   the plan's ./REPORT-rp1.md, with the prompt shas from the dry run so a later batch can tell whether it
   compared the same five prompts.

## 6. Open questions

1. **The 12-05 finding's own five prompts** are not in the tree; the batch uses its deterministic set (§1). If
   the comparison must be against those exact prompts, replace `prompts()` in p40_repeatability.py before the
   batch (the dry run prints every text's sha, so identity across batches stays checkable).
2. **Arm B's reach on this layout**: elastic slots serve the --batch slot sessions; a parallel-1 solo config
   may make GIVE=0 a no-op (§1). If the manager wants the give path exercised, that is a layout change
   (--batch/--parallel) outside the plan's scope - the batch measures the layout as it stands.
3. **DraftPolicy's claim vs the plan's finding**: the policy's header says "It only chooses which drafts to
   verify: the output is unchanged" (draft_policy.hpp:15), yet the 12-05 finding measured window-width-dependent
   differences on near-ties (~1-4 tokens in 200). The E-vs-C cells are the measurement that settles whether
   window WIDTH alone shifts the greedy pick on this card; if E is identical to C across runs and prompts, the
   differences come from the choice varying, not the width - which would point at the verify kernel's
   window-shape dependence instead.
4. **Token-exact positions**: the API carries no token ids, so the table's "first-diff" is a character
   position (exact where token counts match, which the row prints). Token-exact positions would need the
   engine to expose them - not in the plan's scope, noted for a follow-up if the character figures are ever
   ambiguous.
5. **The box's config args**: E fixes the window at whatever `--spec` the config carries (3 in this tree's
   installer); if Paul's live config differs, the batch still records what each arm changed per run, but the
   manager should eyeball `CFG`'s args before the window (§5 step 2).
6. **Wall time**: ~3.5 h is an estimate from p40_sweep's figures (load plus reads plus answers); the dry run
   prints it per batch, and --only/--runs scope it if the window is short.