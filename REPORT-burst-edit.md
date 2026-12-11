# REPORT-burst-edit.md — burst-edit (PLAN-burst-edit.md): the survey + design, the exactness bar and the card A/B tooling

Run: unattended, CPU-only, inside the worktree `saguaro/q1-burst-edit` (base `3e72339715`, Saguaro 1.3.6-rc5).
No GPU of any kind was touched — no CUDA/HIP test binary, no engine, no `nvidia-smi`, not even a query. The plan's
steps 2 and 3 are card measurements; under the run rules they are handed to the manager here (§5) with their
protocols and tooling committed. The plan names no test module, so none was committed or run (§4).

DankAttn (github.com/Dankpaws/DankAttn, MIT) is the idea's source per the plan's header; its numbers are theirs
(M5 Ultra, Qwen4 W4, greedy, n=5). No DankAttn code is ported here or anywhere in the burst line
(`engines/qfn/include/strata/spec/suffix_drafter.hpp:46-47` states it for burst-a), so the credit travels in the
commit bodies and the docs the way the burst-a/b2 merges did; `NOTICE.md` is untouched (it carries ported-code
credits, and nothing here is ported code).

## 1. What the plan asked, and what this run delivered

PLAN-burst-edit.md (Ken 12-06, for 1.3.5) has three numbered steps. The burst line they belong to already landed
in pieces before this plan file was picked up — burst-a (`SAGUARO_BURST_EDIT`, the streak trigger + the suffix
drafter's forward-cursor re-lock), burst-b/b1 (`SAGUARO_BURST_WIDE`, the solo verify window widened to
`kVerifyWideMaxT = 64`), burst-b2 (`SAGUARO_BURST_BET`, the AIMD bet over the width) — all merged into this
branch's base and all default off. What those pieces did NOT answer is the plan's step 1 third clause (the
*prefill path*) and its steps 2-3. This run is that remainder.

| plan step | deliverable | where |
| --- | --- | --- |
| 1 — survey + design (how lookup finds runs, the verify-window path, whether the prefill path can verify N draft rows against the live K/V; when to burst, row counts, the forward cursor, rollback cost, the MTP/batch-slot/read-beside interactions) | the survey + design document | `docs/design/burst-edit.md` (commit `02fcac3562`) |
| 2 — exactness bar (measure prefill-vs-decode token agreement on our kernels; if not bit-exact, burst only where it matches, or Ken decides the bar) | the measurement protocol (the measurement itself is a card run) + the decode-side greedy-match gate | `docs/design/burst-edit.md` §3; the gate in `tools/card_tests/burst_edit_ab.py` (commit `15c1fa1148`) |
| 3 — card A/B of the agent-style edit set, burst on/off (tok/s, tokens per round, greedy match; default off until it passes) | the A/B tool + the per-card protocol (the A/B run itself is a card run) | `tools/card_tests/burst_edit_ab.py` (commit `15c1fa1148`); `docs/design/burst-edit.md` §4 |

Step 2's measurement and step 3's A/B are both GPU runs; neither could be executed here, so both are protocols +
tooling for the manager (§5). Step 1 is complete: the survey is written from this tree's source and the design
answers every clause the plan names.

## 2. What changed (the three commits + this report)

- `02fcac3562` — **`docs/design/burst-edit.md`** (new, 356 lines). The plan's step 1: the survey (§1: how the
  suffix drafter finds runs, the verify window and its zero-cost rollback, the prefill path and the `draft_kv`
  precedent, and the qualified answer to "can the prefill path verify N draft rows against the live K/V" —
  the compute yes, the commit no, the exactness not for free, the loan/read contention) and the design (§2: the
  recommendation that the merged decode-side line already is DankAttn's burst shape inside the exactness
  contract, and that the prefill-path "burst-c" is designed but NOT built until §3's measurement passes; when to
  burst, row counts, the forward cursor, the three rollback options, the MTP / batch-slot / read-beside /
  K/V-shape / layer-split interactions, and a change list with effort per piece). It carries §3 (the exactness
  bar: what the tree already knows, what to measure, the decision rule) and §4 (the card A/B protocol) and §6
  (open questions).
- `15c1fa1148` — **`tools/card_tests/burst_edit_ab.py`** (new, 473 lines). The plan's step 3 A/B as a tool,
  built on the shared `cardrun` helper: four arms (off / burst-a / +wide / +bet), every switch set explicitly
  per arm, one engine start per arm per rep with the arm order rotating, the metrics read off the engine's own
  log lines (the solo serve line's decode tok/s + drafts accepted/offered, or the batch slot's), three gates
  (EXACTNESS / FIRED / ANSWERED), SPEED reported not required, a preflight that refuses before any engine
  starts, and a `--make-corpus` that writes the plan's six-kind starter edit set (deterministic filler). Its
  EXACTNESS gate is also step 2's decode-side "greedy match" criterion.
- `c3742ecb76` — **fixup to `docs/design/burst-edit.md`**: the kl.py rule citation corrected from `:24` to
  `:24-26` (the pass-rule comment is at `kl.py:24-25`, the RULE dict at `:26`, and the doc's parenthetical lists
  all of them). A named-path fixup, not an amend: the step-1 commit is no longer HEAD, and no landed commit gets
  rebased for a two-character citation range.
- **`REPORT-burst-edit.md`** — this file.

No engine source changed. `serve/qfn_engine.py` is untouched (the generated-file rule is moot: this is a design
doc and a new card tool, not an engine edit, and `tools/saguaro/extract_qfn_engine.py` is owed nothing).

## 3. Files

- `docs/design/burst-edit.md` (new) — the survey + design + the step-2/step-3 protocols.
- `tools/card_tests/burst_edit_ab.py` (new) — the step-3 A/B tool.
- `REPORT-burst-edit.md` (new, this file).
- `scratch/smoke_burst_edit_ab.py` (new, **gitignored**, not committed) — the inline CPU-only smoke of the
  tool's pure halves (§4). Scratch stays under `scratch/`.

## 4. Tests run, and their results

The plan names no test module, so per the run rules none was committed or run. What ran was CPU-only verification
of the new tool's pure halves (the parsers, the preflight, the corpus, the grader) and its CLI shapes, plus
`py_compile`. No GPU, no engine, no server was started for any of it (the preflight refusals fire before any
`CardServer.start()`, so no port was bound and nothing spawned). All under `nice`, one at a time.

- `py_compile tools/card_tests/burst_edit_ab.py` — clean.
- **Inline smoke** (`scratch/smoke_burst_edit_ab.py`, gitignored) — **SMOKE OK, every check passed**:
  - the serve-line parser against all four shapes the engine prints (`generate.cpp:28634-28639`): plain,
    `(cancelled)`, moved-to-a-slot, and the cancelled-mid-read `X of Y` form; a non-serve line returns None;
  - the batch-slot line parser (`generate.cpp:15971-15974`) at finish `stop` (not cancelled) and `length`
    (cancelled);
  - `parse_run` over a mixed log collects the three request lines; `sum_facts` totals generated/accepted/offered
    and marks a cancelled entry's run unanswered;
  - the preflight: a good solo QFN config passes; `--batch`, `--pipeline-windows`, a missing `--spec`,
    `--spec 1`, `--suffix-draft 0` and a non-QFN family are each refused with their message;
  - `arg_value` / `_max_context` (last-occurrence-wins, matching the engine's sequential parse);
  - the corpus: `write_corpus` writes the six starter entries and is deterministic across two writes; the six
    kinds are present (doc / YAML / prose redline / template fill / edit_file hunk / 32K-context); every entry
    has messages and a positive `max_new`; `filler_sentences` is seeded and differs by seed; `load_corpus`
    refuses a message-less entry and a non-JSON line;
  - `grade`'s four gates: PASS on identical answers + a fired burst; FAIL naming the entry when an answer
    differs; FAIL "never fired" when the widest arm did not beat off; FAIL "natural stop" when an answer did not
    finish; an arm subset (off + aw) grades.
  - One real bug the smoke caught and the fix verified: `arg_value` first read the FIRST occurrence of a flag,
    but the engine's sequential if/else parse makes a duplicate flag take its LAST value — corrected to
    last-occurrence-wins, after which the `--suffix-draft 0` refusal (tested with a duplicate flag) passes.
- **CLI shapes** — `--make-corpus scratch/cli_corpus.jsonl` wrote 6 entries (rc 0) and loaded back identically;
  `--help` rc 0; the missing-`--corpus`, bad-`--arms` (`off,zz`) and arms-without-off (`a,w`) shapes all rc 2;
  a non-QFN config and a `--batch` config were both refused by the preflight at rc 1 BEFORE any engine start.
  (The scratch corpus/config artifacts were removed after the checks.)

Not run, and owed to a card: everything in §5.

## 5. The manager's card list (GPU — none of it ran here)

### Step 2 — the exactness bar (`docs/design/burst-edit.md` §3)

Per quant class (UD-Q4_K_XL carries the KL bar, Q8_0 is exact-first), on one box:

1. **The split-read agreement** — the engine's own instrument: `--prefill-until P` batches positions [0, P) and
   runs the rest teacher-forced (`engines/qfn/src/program/generate.cpp:892-895`), so the logits at positions
   >= P score against the token-path oracle. Run P at a few depths (e.g. 1024 / 8192 / 32768) on the edit-set
   prompts' heads with `SAGUARO_LOGPOS` / `SAGUARO_LOGPOS_TOPK=64`; count flips vs the `--prefill 0` oracle arm.
2. **The end-to-end agreement** — the same prompts and continuations decoded greedily with the prefix read by the
   prefill path (`--prefill C`) vs the token path (`--prefill 0`): first-flip position, flip count, and
   `tools/qfn/kl.py compare` of the two arms against the rule at `kl.py:24-26` (mean KL 0.01, top-1 0.98,
   top-1-conf 0.995, conf gap 0.5, PPL 0.005, first-logits KL 0.01 — "a rounding change may only flip near-ties,
   never a confident top token").
3. **The burst identity** (owed since burst-b1/b2, and the A/B tool's gate) — `SAGUARO_BURST_EDIT` / `_WIDE` /
   `_BET` 0-vs-1 on the same greedy run: the committed token streams must be IDENTICAL (the switches change only
   which window verifies).

The decision rule (`burst-edit.md` §3): flips inside the KL bands → burst-c carries the same bar every rounding
switch does (default off, documented answer-changing, graded by kl.py per class); Q8_0 stays exact-first (any
flip there refuses burst-c until Ken decides otherwise). Flips outside the near-tie class → burst-c is not
buildable (the prefill GEMMs cannot be made bitwise the decode MMVQ's — the same fact that killed piece 8 in
`docs/design/burst-b2.md` §4), and the merged decode-side line is the answer.

### Step 3 — the card A/B (`docs/design/burst-edit.md` §4; tool `tools/card_tests/burst_edit_ab.py`)

The agent-style edit set, burst on/off, on each card class. The tool is class-agnostic; the build is the gate.

- **mangonel's 4×T4 split (sm_75)** — APPLIES in full (the CUDA build, the served class).
- **mortar's RX 9070 XT (gfx1201)** — APPLIES in full (the HIP build).
- **Paul's P40 (sm_61)** — APPLIES to a single-P40 **CUDA 12.x** build only (CUDA 13 dropped sm_60/61 — the
  burst-b2 re-probe; `tools/build.py` / the setup's `--nvcc` refuse sm_61 on CUDA 13).
- **Mac Metal** — NOT applicable (the burst switches arm in the CUDA/HIP serve loops; Metal keeps its own
  drafter — the call the mtp_head2 card script made).

Run shape: `--make-corpus` once per box (or copy one corpus across — it is deterministic), then
`burst_edit_ab.py CONFIG --port <p> --corpus <f> [--reps 2]` per class, `SAGUARO_TEST_EXE` naming the test
build. Grade the three gates (EXACTNESS / FIRED / ANSWERED) and read the SPEED table (decode tok/s per arm and
the per-arm delta against off). The default stays off until these pass — the switches already default off and
this run changed no default.

### Related card items already owed by the predecessor runs (not this run's, listed so they are not lost)

From `docs/design/burst-b2.md` §5 / REPORT-burst-b2: `resident_plan_parity` (n = 1..512) on a card;
`expert_multi_test` on an AVX-512 host (the 9..64-row rounds); the greedy identity
`SAGUARO_BURST_WIDE`/`_BET` 0-vs-1 (subsumed by step 3's EXACTNESS gate); the AIMD speed A/B; T=64 VRAM against
`batch_graph_bytes`. The burst-b2 four-arm script (`scratch/burst-b2/run.sh`) was never committed (scratch is
gitignored), so `burst_edit_ab.py` is the committed successor for the A/B half.

## 6. Open questions

1. **The plan's "To start" line could not be done from this worktree.** It says "move to plans/q1/ + add to
   sup/queue.txt". Neither `plans/q1/` nor `sup/queue.txt` exists in this worktree or anywhere in this
   repository's history (verified: `ls`, `git ls-files`, and `git log --all -- 'plans/q1/*' 'sup/queue.txt'` —
   all empty), and the paths other reports name for them (`/data/llm/logs/...`) are outside the worktree and
   off-limits under the run rules. The manager's queue is the hand-off; this run's deliverables are the three
   commits above plus this report.
2. **burst-c's fate rests on §3's measurement.** Until it runs, "the prefill path can verify N draft rows against
   the live K/V" stands as the design's qualified yes (`burst-edit.md` §1.4): the compute yes, the commit no (the
   recurrences walk the chunk inside one kernel and the state at the divergence row was never stored), the
   exactness not for free, the loan/read contention real. The design (§2) is written so the decision does not
   have to re-survey.
3. **The 32K-context edit entry's filler is synthetic** (a seeded shuffle of a fixed sentence pool). If Ken's
   real agent traffic shapes differently (tool-call wrappers around the file text), the corpus should be
   replaced with a redaction of it — the tool takes any JSONL, so that is a corpus edit, not a code edit.
4. **`kBurstPrefillMin = 32` is DankAttn's floor carried over, not our measurement.** The A/B's acceptance-rate
   column is where our number would come from.
5. **Whether burst-c's per-chunk fixed costs eat the width's gain** on the RAM-expert cards (the host routing
   plan per MoE layer, the expert staging for a sub-`stream_all_min` chunk) is exactly what §4's tok/s column
   will say; the design assumes nothing about it.
6. **Tokens-per-round is not in any engine log line.** The plan's step 3 names it as a metric; the reportable
   proxy here is the acceptance rate (accepted/offered), and the round-level width table is the bench loop's
   `SAGUARO_SPEC_TRACE` run (`generate.cpp:29723-29735`), not the A/B tool's. If the manager wants tokens-per-round
   from a serve-path A/B, that needs an engine-side counter the log does not carry today — a follow-up, not this run.

## 7. Boundary disclosures

- No GPU run, no engine run, no `nvidia-smi` (not even a query); no CUDA/HIP test binary built or run.
- Only relative paths were typed. The one absolute path is the sanctioned Python interpreter
  (`/opt/llm/saguaro/.venv/bin/python`) for `py_compile` and the smoke. Nothing under `/tmp`, `/opt/llm` (besides
  that interpreter), or another `/data/llm` folder was read, listed or written.
- The shared `info/exclude` (which names `REPORT-*.md` and, at its line 1099, `REPORT-burst-edit.md`) was
  queried only through `git check-ignore` — the gitdir is outside the worktree (this is a linked worktree) and
  its files were never read directly. This REPORT is committed with `git add -f` past that exclude, the house
  way (per the sibling burst/port reports); the `PLAN-burst-edit.md` file is left uncommitted, per the house rule.
- `scratch/` is gitignored; the smoke script and the corpus/config artifacts stayed under it (the artifacts
  removed after the checks). No `git add -A` — every commit named its path.
- No sub-agents, no `git stash`, no `pkill -f` / `pgrep -f`, no `cd` / `cd ..`. Every step was done in one
  session, one request at a time.
- `serve/qfn_engine.py` and everything under `serve/`, `engines/`, `tools/saguaro/` are untouched; the
  generated-file rule and the extractor are not engaged.
- Named-path commits, single author, no `Co-Authored-By` / `Claude-Session` / `Assisted-by` lines.
