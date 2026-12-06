# REPORT-minp-134 — is --spec-min-p 0.7 the right default on every backend?

Base: saguaro/dev (branch saguaro/q1-minp-134 at 0c4602e87). Plan: PLAN-minp-134.md. Role: coder. No GPU was run
here: the sweep tool is built and CPU-validated, and its card runs are the manager's (listed in §4).

## What the plan asked, and what was done

1. "Read plans/q1/sq4-strata-qwen4-compare/RESULT.md" — **the file is not in this worktree and not anywhere in
   the git history**: every one of the 1937 branches was checked (`git log --all --name-only` over the path, plus
   per-branch `git ls-tree` for `sq4-strata-qwen4-compare`; no `plans/` directory exists in any tree, and no
   commit message names it). The sweep was therefore built from the plan's own description, which is complete on
   the arms, the interleaving, the harness shape and the report. Open question 2 records this.
2. "Code first: where the setup writes --spec-min-p (qfn/qwen4 writers, every backend) and what the engine does
   with it (QFN mtp / verify window sizing)" — §1 below, with file:line citations.
3. "Then write tools/card_tests/minp_sweep.sh" — done and committed (d2a2919b4); §2 describes it, §3 the
   CPU-only validation run here.
4. "Do NOT run it on a GPU in this task; the manager runs it on mangonel, Paul, mortar and the Mac in card
   windows" — honoured: nothing here built or ran an engine, a CUDA/HIP test binary or nvidia-smi. §4 lists
   the card runs left to the manager.

## 1. Code-first findings

### 1.1 Where the setup writes --spec-min-p (every backend)

Three writers, all in saguaro.py, all writing the same pair `--spec 3 --spec-min-p 0.7`:

1. `write_config_qfn` (saguaro.py:10448, written at :10512) — Qwen3.8-Flash-Next and CYBER-FROST compiled
   configs (saguaro-qwen3.8-flash-next-<quant>[-hip].json). AMD gets the `-hip` config name; the args are the
   same. The 0.7 pair came in with the Flash-Next AMD bring-up (4307a88f5).
2. `write_config_qwen4` (saguaro.py:11137, written at :11184) — Qwen4-35B-A3B compiled configs; the comment at
   :11181-11183 gives the reason ("a native pack needs --spec T >= 2 and a prefill chunk, as Qwen3.8-Flash-Next's
   config"); added by 3a47a0d8f ("Path B"), which copied the QFN writer's pair.
3. `migrate_cyber_frost` (saguaro.py:13811, written at :13843) — the one-time migration that rewrites an
   old-engine CYBER-FROST config onto saguaro-qfn.

**The Mac's setup paths write NO --spec-min-p at all:**

- `set_up_qwen4_compiled_metal` (saguaro.py:11579, args at :11615-11617) — Qwen4 on a Mac: `--spec 2`, `--mtp`
  when drafting, no floor.
- `set_up_qfn_metal` (saguaro.py:11765, args at :11864-11871) — Flash-Next on a Mac: `--spec 2`,
  `--suffix-draft 0`, no `--mtp` ("No pictures and no MTP draft layer on the Mac yet"), no floor.

So sq4 on a Mac already runs on the engine's own default (0.0, the no-shrink window): the sweep's Mac run
measures whether ADDING the floor helps or hurts where the setup never wrote it — the plan's "every backend"
question is already half-answered by the setup itself: 0.7 is a CUDA/HIP writer's choice, not a universal one.

(Test-only writer, for completeness: serve/test_models.py:98 writes the pair in a fixture.)

### 1.2 What the QFN engine does with it

engines/qfn/src/program/generate.cpp — one program source for every backend (the Metal build compiles the same
file: engines/qfn/metal/CMakeLists.txt:131), so the window sizing below is what CUDA, HIP and Metal all run:

- The option default is 0.0 (:849), parsed at :3280. 0.0 is the no-shrink setting; the startup INFO line always
  prints the effective value (`spec_min_p=%.2f`, :13834-13851, stdout — the server reads it into its
  `engine.info`, serve/qfn_engine.py:1008).
- Window cap: `S_mtp = min(mtp_max_t, spec)` (:14200, :26844) — with the setup's `--spec 3`, three.
- Per request: `req_spec_min_p` starts at the startup value (:21346); a GEN/GENI line can override it per
  request (`spec_min_p=`, clamped to 0..1, :21382) — the server's `strata_tune` path (serve/server.py:2371),
  which is how tools/calibrate.py measures settings without a restart. The sweep arms the CONFIG arg instead,
  as the plan says.
- The solo window rule (:24853-24861): `T = use_mtp ? S_mtp : 1`; with a floor above 0, T starts at 1 and grows
  while the previous window's last draft probability `dprob[T-1]` clears the floor, capped at S_mtp. The floor
  shrinks the verify window when the drafter is unsure; 0.0 verifies the full fixed window every round. This is
  the knob the RX 9070 XT note measured: dropping it bought +10% decode, solo, because the full window verifies
  more tokens per round even when some drafts die.
- The batch slots' `t_rule` (:24301-24308) applies the same floor to the chain's outputs — the 2-at-once phase
  acts on this path.
- The drafter itself receives the cut: `mtp.draft(..., req_spec_min_p)` (:25194) and
  `mtp.draft_first(..., o.spec_min_p)` (:26830).
- `SAGUARO_SPEC_COST=1` (:26817-26821) replaces the min-p rule with the `DraftPolicy::keep_draft`
  expected-tokens-per-ms policy — an A/B arm, not part of this sweep.
- Where the figures surface (what the harness reads): the serve summary line on the engine's stderr (its log)
  prints `N generated in X ms (Y tok/s) ..., drafts accepted A of O` (:25784); the DONE line carries drafts
  accepted/offered to the server (:25531) and BDONE the batch slot's own (:802-803, parsed at
  serve/qfn_engine.py:1881-1893); the server exposes both shapes in each answer's `timings` —
  `predicted_per_second`, `draft_n`, `draft_n_accepted` (serve/server.py:7999-8019, attached at :7986 and
  :8435). The bench summary prints the window-size histogram and "(min draft probability %.2f)" only when the
  floor is above 0 (:27171-27174).
- The draft layer treats it as an MTP flag (engines/qfn/strata_control/draft_layer.py:26 — it goes out with
  `--mtp` when drafting is turned off), and the tuning knob list carries it as a per-request dimension with
  values (0.7, 0.5) on cuda/hip/sycl/metal, bounded 0.3..0.7 (engines/qfn/strata_control/tune_knobs.py:128,
  :139).

### 1.3 The other engines (context for "every backend"; not what the sweep measures)

- src/program/generate.cpp (the GLM/DS4-family engines): `--spec-min-p P` stops a draft at a selector
  confidence below P (:330); DFlash decode's own default cut is 0.9 when the flag is absent (:267-268,
  :2769-2772); per-request `spec_min_p=` via the GEN line (:5526).
- src/ds4/ds4_main.cpp:787, src/hy4/hy4_main.cpp:511, src/mm3/mm3_main.cpp:354: the server's `strata_tune` name
  `spec_min_p` feeds DSpark's `r.conf`.
- src/metal/serve.cpp:103,174: GLM Metal DFlash `p_min` defaults to 0.95, overridable per request.

### 1.4 Three "defaults" in the tree — the sweep's arms are exactly these

- the engine: 0.0, the no-shrink window (engines/qfn/src/program/generate.cpp:849);
- tools/calibrate.py:275: `DEFAULTS` carries `"--spec-min-p": "0.5"`, and apply()'s docstring (:280) claims
  "setup's --spec-min-p 0.5" — stale: setup writes 0.7 (since 4307a88f5 on the QFN writer, 3a47a0d8f on
  Qwen4). A calibration that does not tune the floor rewrites a config's 0.7 back to 0.5. Open question 1.
- the setup: 0.7 (the three writers above).

The sweep's three arms — off (the flag removed: the engine's 0.0), 0.5 (calibrate's number), 0.7 (setup's
number) — are exactly these three settings, so whichever box runs it, the tables span the whole disagreement.

## 2. The tool: tools/card_tests/minp_sweep.sh (commit d2a2919b4)

One host, the install's own config copied to a spare port (PORT=, default 8091; the port must be free before
every run), arms `--spec-min-p` off / 0.5 / 0.7:

- **Arms.** "off" REMOVES the flag and its value from the copied args — the engine's default 0.0 is the
  no-shrink window (the p40_sweep rule: every arm sets its value explicitly, and an arm whose value equals the
  default is refused; here the off arm IS the default's shape, so it removes rather than sets 0). 0.5/0.7
  replace or append the flag. A config with no `--mtp` is refused: with no drafter every window is one token and
  the floor is inert — both arms would measure the same code. A config whose engine is not saguaro-qfn* is
  refused too (the flag belongs to the QFN engine's window sizing).
- **Interleaved twice.** ROUNDS=2 (default): round 1 runs off → 0.5 → 0.7, round 2 the reverse 0.7 → 0.5 →
  off, so a box that drifts over the hour favours no arm. Per round, per arm: one solo run, then one 2-at-once
  run — 12 runs at the defaults. A fresh server per run (the config's own copy: spare port, its own engine log,
  its own sessions folder, no api_key, idle_unload_s 0), its own sessions folder removed the moment that run's
  server stops (the 12-02 189 GB lesson; the EXIT trap sweeps the rest).
- **The sq4 harness** (embedded, as p40_sweep.sh embeds its measure()): one user, `reasoning_effort: low` (the
  Qwen4 template's own level — serve/frontend.py's effort path, tools/qwen4/chat_template.jinja:99), 10 answers
  of 900 tokens each (ANSWERS= / MAXTOK= / EFFORT= reshape), in one accumulating conversation per user (the real
  user's shape, and the conversation cache's). The 2-at-once phase runs two such conversations together (the
  engine's batch window and the t_rule floor act on it); when the config's `parallel` is under 2 the phase
  prints a note and measures what the server SERIALIZES — PARALLEL=2 forces the batch slots.
- **The figures** are each answer's own `timings` from the server: `predicted_per_second` (the engine's decode
  clock — generated over decode ms, the same figure the engine's summary line prints), `draft_n_accepted` /
  `draft_n` (the MTP drafts for that request), `usage.completion_tokens`. These cover the solo request AND the
  batch slot (DONE and BDONE both feed them, serve/qfn_engine.py:1881-1893, serve/server.py:7999-8019), on
  every backend saguaro-qfn runs on. A run where no answer reported a decode figure fails: nothing was
  measured.
- **The arm gate.** Every run, after readiness, reads the engine log's own `engine started:` line — the full
  command line the server writes at the start (serve/qfn_engine.py:959-962) — and fails the run when it does
  not carry the armed value (the off arm's must not carry the flag at all). An arm that never took effect can
  never pose as a measured result.
- **The report** (also `--report-only`, and what a FAIL leaves behind): per phase (solo, 2 at once) and per
  arm: runs, decode MEDIAN, decode RANGE, acceptance (accepted/offered summed), the median's delta vs the off
  arm, and for the 2-at-once phase the total tok/s (generated over wall). Beside every arm: the per-round
  medians — the round-to-round spread IS the box's noise floor, and a delta under it is a tie, not a win. A
  per-run list closes it.
- **Resume.** runs.jsonl carries one line per run; a run already in it is skipped (FRESH=1 starts over), so an
  interrupted sweep in a card window resumes where it stopped.
- **Where it lives.** OUT defaults to ${XDG_CACHE_HOME:-$HOME/.cache}/saguaro-minp/<time> — OUTSIDE the tree the
  script runs from, with the p40_sweep install guard (an --out inside a tree with a saguaro-*.json beside
  saguaro.py is refused). The live box's config, log and sessions are only read. No card guard and no
  nvidia-smi: the sweep is backend-agnostic (the config's backend and gpu list pass through untouched) and never
  changes a clock, a switch or an env of the box's own. Portable to the Mac's bash (the `du -sb` GNU-ism has a
  BSD fallback; port_pids falls back to lsof where ss is absent).

## 3. Validation run here (CPU only — no engine, no GPU binary, no nvidia-smi)

All in scratch/minp/ (gitignored; the fakes below are test fixtures, not part of the tree):

- `bash -n` clean.
- `--dry-run` with a fake Qwen4 config (exe build-hip/qfn/saguaro-qfn, --mtp, --spec-min-p 0.7): the plan
  prints (arms, 12 runs, port, out, ~87 min wall estimate). The two refusals verified: a config with no --mtp is
  refused ("the floor is inert there"); a config whose engine is saguaro-ds4 is refused (not the QFN engine).
- write_cfg block (extracted from the script): off removes the flag AND its value; 0.5/0.7 replace the existing
  value (or append); --session-dir replaced; api_key dropped; idle_unload_s 0; port set; PARALLEL=2 override —
  all verified against the fake config.
- arm_gate block: passes on a matching `engine started:` line for 0.7 / 0.5 / off (off = the flag absent);
  fails with the named mismatch on 0.7-vs-off, 0.5-vs-0.7, absent-vs-0.5, and on a log with no start line.
- harness block, end to end against a fake OpenAI-compatible server on 127.0.0.1:18099 (scratch/minp):
  solo (1 user x 2 answers — the conversation accumulates; the request carries reasoning_effort low, max_tokens
  900, temperature 0 — the fake server asserts them) and 2-at-once (2 users x 2 answers, threaded) both read
  the timings and append correct runs.jsonl lines. The first run caught a real bug — `timeout` left a string
  from argv (TypeError in urlopen) — fixed in the script (`float(timeout)`) and re-run clean.
- report block: from a fabricated runs.jsonl (both phases, both rounds, all arms) the tables print — per-arm
  median/range/acceptance/vs-off in BOTH tables, per-round spreads, per-run list in arm order.
- No test module was run (the plan names none); the checks above are of the new tool itself. Nothing was read,
  written or run outside the worktree.

## 4. GPU runs left to the manager (none run here)

1. **The sweep, per box, in a card window** — `CFG=<the install's own saguaro-qwen4 config>
   ./tools/card_tests/minp_sweep.sh` (PORT= if 8091 is taken):
   - **mangonel / Paul / mortar** — the RX 9070 XT sq4 boxes the plan's note came from: the solo table's
     vs-off delta is the headline number (the note claims +10% decode for dropping the floor, solo).
   - **the Mac** — its config carries no --spec-min-p (set_up_qwen4_compiled_metal writes `--spec 2`, no
     floor), so the off arm is the config as-is and the 0.5/0.7 arms ADD the floor: this measures whether the
     floor helps or hurts where the setup never wrote it. Note the Mac's `--spec 2` caps S_mtp at 2 (open
     question 3).
2. **A confirmation run** on any box where a floor wins (or loses) past the noise floor: FRESH=1, the winning
   value armed the same way, on the install's own config shape.
3. **PARALLEL=2** on a box whose config has `parallel` under 2, if the 2-at-once table's serialization note
   makes that phase uninteresting there (the sweep prints the note when it happens).
4. **No engine rebuild is owed**: the sweep arms a config argument and reads response timings; no code under
   engines/ or serve/ changed.

## 5. Open questions

1. **calibrate's 0.5 vs setup's 0.7** (tools/calibrate.py:275, docstring :280): the docstring's "setup's
   --spec-min-p 0.5" is stale — setup writes 0.7 — and a calibration that does not tune the floor silently
   rewrites a config's 0.7 to 0.5. Whichever value the sweep crowns on the boxes, the calibrate DEFAULTS and
   its docstring should follow; left alone here (outside the plan's scope).
2. **plans/q1/sq4-strata-qwen4-compare/RESULT.md is unreadable** — absent from the worktree and from every
   branch's history (§item 1). If it carries measured sq4 numbers beyond the plan title's RX 9070 XT note, the
   sweep's tables should be read beside them; the sweep's design did not need it (the plan's own description is
   complete on arms, interleaving, harness and report).
3. **The Mac's `--spec 2`**: S_mtp = min(mtp_max_t, spec) caps the window at 2 there, so the floor's shrink has
   less room to act than on a `--spec 3` box. The Mac's table measures the floor against a smaller window —
   recorded so its numbers are not misread as the CUDA/HIP boxes' are not.
4. **The 2-at-once phase on a parallel-1 config** measures the server's queue, not concurrency (the sweep
   prints a note; PARALLEL=2 forces the batch slots). Whether every box should force PARALLEL=2 is the
   manager's call.
5. **The harness's answers may end short of 900 tokens** (the prompts ask for ~700-word essays; finish stop).
   The decode tok/s stays the engine's own per-answer figure and the median over 10 answers is the arm's number;
   if a box's answers all end far short, ANSWERS= / MAXTOK= reshape the run (the plan's x10 / 900 is the
   default).

## 6. Files changed

- tools/card_tests/minp_sweep.sh (new, 547 lines) — commit d2a2919b4, one commit, the plan's only code step.
- REPORT-minp-134.md (this file) — force-added past the shared info/exclude that names REPORT-*.md (its line
  585 names this exact file), the house way.

serve/qfn_engine.py untouched (no engine change is owed — §4.4). No attribution lines. Nothing was run on a GPU.