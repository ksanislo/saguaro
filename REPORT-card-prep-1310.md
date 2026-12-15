# REPORT-card-prep-1310.md - the 1.3.10 card batch tables

Task: `PLAN-card-prep-1310.md`.  Base: `saguaro/q1-int-1310b` (tag `v1.3.10-beta.2`), this worktree at
`482bf006e0`.  Result: `bench/card-1310/` - the card-138 batch carried to the 1.3.10 ports - committed, and
this report.  **No GPU of any kind was touched**: no CUDA/HIP test binary built or run, no engine started, no
`nvidia-smi` load (the cards serve other work); every check below is host-CPU (python3), and every GPU test is
left to the manager (the list at the bottom).  No sub-agents; no questions asked; relative paths only; no `cd`;
no `git stash`; no `git add -A`; scratch files and all command output under `scratch/` (gitignored).
`serve/qfn_engine.py` and `engines/qfn/serve/server.py` were not touched (the generated-file rule moot: no
branch touched the engine here).

## What this run did, and the one thing it could not

The plan: copy `bench/card-138/` to `bench/card-1310/` (keep card-138 as it is), change ONLY the data - the
`PORTS` table becomes the 1.3.10 ports, from the two owed lists - keep the runner, protocol, arms and table
logic unchanged unless a row needs a new arm kind, and add tests for any new arm kind.  Done, with two things
to flag up front:

1. **The engram-table row's external source is outside the worktree.**  The plan says the row's "files and
   PLAN are at `/data/llm/logs/opencode-dev/plans/later/engram-table-bf16/` (copy what you need into the
   worktree)".  That path is OUTSIDE this worktree, and this run's boundary refuses any path outside it, so it
   was **not** read.  What the row needed IS in the worktree and was used instead: the branch's REPORT
   (`git show saguaro/q1-engram-table-bf16:REPORT-engram-table-bf16.md` - it carries the whole A/B design: the
   three arms, the pinned Q8_0/BF16 companions with their sha256, the RAM rule, the engine's load line) and the
   in-tree checker `tools/qwen4/engram_check.py` (merged at int-1310a step 8).  The manager who can read the
   external folder can diff it against this row (open question 1).
2. **The runner/arms carry a cosmetic self-name change.**  The plan says keep the runner and arms unchanged.
   Their LOGIC is unchanged (the protocol, the guards, the loads, the arms' behaviour, the four-figure grade are
   byte-for-byte card-138's).  What changed is the batch's self-name - the `/tmp` claim label, the claim lock
   file, the `--out` default folder, the printed header and the dry-run table title - from `card-138` to
   `card-1310`, so the 1.3.10 batch does not claim to be the 1.3.8 one and does not write into card-138's
   out folder.  Those are labels, not logic; disclosed here and in the README (open question 6).

## The rows (the nine 1.3.10 ports, from the two owed lists)

Both owed lists were read in full from the git history, inside the worktree, as the plan names them:
`git show 58e98cd1a9:REPORT-int-1310a.md` (section "The card list owed") and `git show bfb82aab27:
REPORT-int-1310b.md` (section "The combined card test list owed").

| row | switch | hosts | arm kind | the bar (from the owed list) |
| --- | --- | --- | --- | --- |
| `q8-onecopy` | `SAGUARO_Q8_ONE_COPY` | mortar | speed + a **negative** cross arm | byte-equal; arm B's log "Q8 one-copy: 50 of 50 dense Q8_0 matrices kept as packed planes only ... 510.0 MiB of VRAM freed for the expert cache" + the expert-cache line ~3658 -> ~3922 slots; the **negative arm** (`SAGUARO_Q8_ONE_COPY=1` with `SAGUARO_DENSE_MMQ=1`, its own load) logs "asked for but no matrix took it" with the cache at arm A's count |
| `sfx-skip` | `SAGUARO_SFX_SKIP` | mangonel, mortar | **2x2 cross** with `SAGUARO_MTP_DRAFT_PASSES` | greedy tokens byte-identical across all FOUR arms (off/on x off/on), on the Qwen4 config with MTP (`--spec >= 2`, `--suffix-draft` default 3) at parallel 1; the skip-rate line "SAGUARO_SFX_SKIP: N of M drafter launches skipped" healthy on both switch-on arms; tok/s no slower than the off baseline |
| `grid-pad` | `SAGUARO_GRID_PAD` | mortar | **2x2 cross** with `SAGUARO_MTP_DRAFT_PASSES` | byte-identical arm for arm on chat + agent decode (32K context, int8 KV, `--spec 4`, ABBA order, greedy); prefill flat, decode up (upstream's reference +14.6-22 %); **the default moves on ONLY if exact AND faster** on our stack |
| `cache-root-run` | `SAGUARO_CACHE_ROOT_RUN` | mangonel, mortar | speed (default-on vs `=0`) | identical greedy answers (a pure checkpoint-placement change); the figure is the **re-read tokens on chat 2** (the BRA/RDONE lines) - lower on the default-on arm, the `=0` arm reproduces 1.3.9's re-read; the shape is two fresh chats with the same long system prompt (>= `--prompt-cache-root` tokens) |
| `ckpt-live-reuse` | `SAGUARO_CKPT_LIVE_REUSE` | mangonel | **tool** arm (separate long) | arm B's turn-save lines grow "already in its file" (ckpt_use counts takes-over, not save-side reuse - a 0 there is not evidence); the 2-arm A/B via `tools/qwen4/ckpt_reuse_bench.py`, both arms pinning `SAGUARO_TURN_SAVE_DELAY_S=0`, 6 convs x 4 turns, seeded 20-60 s gaps, every reply appended exactly as answered; **a separate long arm that yields to the timing loads**; settle the review's MEDIUM-1 first (the capture must carry a true stdout+stderr engine log) |
| `ernie-bench` | - | (none) | **not runnable** | NOT RUNNABLE on our hosts (no ERNIE model on mangonel/mortar/p40); the reporter of issue #9 is asked instead - the five shapes are in REPORT-int-1310b section 1 |
| `arena-prefault` | `SAGUARO_ARENA_PREFAULT` | mortar | speed (cold-start figure) | the `=1` arm's server-ready equal or better + the greedy 8/8 answers IDENTICAL; the `=1` arm's arena note carries "; prefaulted X.X GiB on N threads before the lock (SAGUARO_ARENA_PREFAULT)" and the `=0` arm nothing; the shared-arena exclusion (MEDIUM-1) + the feature-off no-op check |
| `cache-clear-api` | `SAGUARO_CACHE_CLEAR_API` | mangonel | **functional** | not a speed arm: off -> 501 naming the switch, no state touched; on -> 200 with `cleared.conversations`/`cleared.sessions` matching the Monitor, `engine_held` matching the Context panel, the Conversations card empty, the third turn CONTINUING; mid-answer clear -> `in_flight`=1 |
| `engram-table` | - (`--ple-gguf`) | mangonel | **config A/B** (three arms) | speed only: IQ4_NL (the shipped baseline) vs Q8_0 vs BF16 companions; per arm the 8K/32K/128K reads, the solo + 2-chat decode, the TTFT on a resume, the RAM/locked memory and the load time; route A's pinned companions (sha256-checked); the pack needs no rebuild |

### The arena-prefault host, chosen from the code's conditions (the plan asks for this)

The plan: "only on a host whose arena takes a serial lock ... pick the host from the code's conditions and say
why (likely mortar's UMA lock path)".  **Mortar**, and the code says so: `SAGUARO_ARENA_PREFAULT` is wired into
the expert arena's SERIAL-LOCK paths only and is a NO-OP where `cudaHostRegister` succeeds.  mangonel's T4 and
p40's P40 are discrete CUDA GPUs whose registration succeeds (`pinned.cu:564` "cudaHostRegister PORTABLE ok" -
no serial lock, so prefault never fires there).  mortar's RX 9070 XT (gfx1201, HIP) is the host whose arena
takes the serial-lock path - the UMA/working-set lock (`pinned.cu:535-551`, `arena_no_register`) or the
sliced/refused-registration fallback (`pinned.cu:599-607`) - so prefault fires there.  The owed REPORT
(int-1310b 3b) names two arm shapes: shape A (sliced tail, `SAGUARO_ARENA_PIN_GIB=4` on a host whose arena is
>= ~12 GiB) and shape B (whole-arena UMA lock, `SAGUARO_ARENA_PIN_GIB=none`); shape B is mortar's UMA lock path
the plan guesses.  The 8 GiB floor (`kPrefaultMinBytes`) + `SAGUARO_ARENA_PREFAULT_THREADS` (default 8, clamped
1..32) apply.

## The new arm kinds (what the plan means by "a row needs a new arm kind")

The runner, protocol, arms and four-figure grade are card-138's, unchanged.  Two new arm kinds were added,
because rows need them, and both are tested (`Arm1310Test`):

* **the cross load kind** (`ports.py`'s planner): a port crossed with a partner switch.  The planner emits the
  baseline (0,0), `on/<port>` (1,0), `pon/<port>` (the partner alone, 0,1) and `cross/<port>` (both on, 1,1)
  arms, so a 2x2 cross's four arms are all scheduled.  `sfx-skip` and `grid-pad` cross with
  `SAGUARO_MTP_DRAFT_PASSES` (`partner_arm` true).  `q8-onecopy`'s cross is its **negative** arm
  (`SAGUARO_DENSE_MMQ=1` with `SAGUARO_Q8_ONE_COPY=1`, `partner_arm` false - the `cross/` load IS the negative
  arm, no `pon/`).  The partner's off value is written into the baseline and every load, so the A/B stays
  clean.  Two crosses that share one partner-alone server state (sfx-skip's and grid-pad's `(0,1)` arm on
  mortar - both just `SAGUARO_MTP_DRAFT_PASSES=1`) **collapse into one load** carrying both ports, so the batch
  does not start the same server twice.
* **the four mode verdicts** (`table.py`): `mode` on a row picks the grading - `None` (the standard switch A/B,
  the four-figure grade), `"tool"` (an external tool measures it -> `TOOL-ARM`, no standard load),
  `"functional"` (a functional check -> `FUNCTIONAL`, no standard load), `"config_ab"` (a multi-arm run-config
  A/B -> `CONFIG-AB`, a config load), `"not_runnable"` (cannot run here -> `NOT-RUNNABLE`, no load).  A crossed
  port (`mode` None + a `cross` field) grades by the standard rule: its baseline-vs-on arm is the A/B, and the
  `pon/` and `cross/` arms' byte-equal compare is the manager's multi-arm gate the row's note names.

`ernie-bench` is `not_runnable` (the plan: "list as NOT RUNNABLE here ... the reporter of issue #9 is asked
instead"); `ckpt-live-reuse` is a `tool` arm and `separate_long` (the plan: "mark it a separate long arm (yields
to the timing loads)"); `cache-clear-api` is `functional` (the plan: "not a speed arm"); `engram-table` is
`config_ab` (three `--ple-gguf` arms, speed only).

## The per-host load schedule and the estimated card minutes

The batch's own estimate (`run_batch.py --dry-run`): the model load **assumed ~3 min** (the dominant term, the
only figure not measured from this repo's numbers) + the arms **~120 s** (from `docs/BENCHMARKS.md`'s own card
rows), so ~5 min a load.  These are the STANDARD loads; the planned arms (tool / functional / config-ab) are
the manager's separate runs, listed after.

### mangonel - 6 standard loads, ~30 min

| load | env | carries |
| --- | --- | --- |
| `baseline` | `SAGUARO_CACHE_ROOT_RUN=0 SAGUARO_MTP_DRAFT_PASSES=0 SAGUARO_SFX_SKIP=0` | sfx-skip, cache-root-run |
| `on/sfx-skip` | `+ SAGUARO_SFX_SKIP=1` | sfx-skip (1,0) |
| `on/cache-root-run` | `+ SAGUARO_CACHE_ROOT_RUN=1` | cache-root-run (the default-on arm) |
| `pon/sfx-skip` | `+ SAGUARO_MTP_DRAFT_PASSES=1` (SFX off) | sfx-skip (0,1) |
| `cross/sfx-skip` | `+ SAGUARO_SFX_SKIP=1 SAGUARO_MTP_DRAFT_PASSES=1` | sfx-skip (1,1) |
| `config/engram-table` | `--ple-gguf <companion>` (config) | engram-table |

Planned (no standard load): `ckpt-live-reuse` (the tool A/B, ~10 min - 2 arms x ~4-6 min), `cache-clear-api`
(the functional witness, ~10 min - 2 server starts).  `engram-table` is scheduled as ONE config load but is a
THREE-arm A/B (IQ4_NL/Q8_0/BF16), so the manager runs ~15 min of arms (2 beyond the scheduled load) plus the
route-A download (~63 GB of companions).  **mangonel total: ~30 min standard + ~35 min planned arms + the
engram download.**

### mortar - 10 standard loads, ~50 min

| load | env (the switched ones) | carries |
| --- | --- | --- |
| `baseline` | all seven off (`ARENA_PREFAULT CACHE_ROOT_RUN DENSE_MMQ GRID_PAD MTP_DRAFT_PASSES Q8_ONE_COPY SFX_SKIP`) | q8-onecopy, sfx-skip, grid-pad, cache-root-run, arena-prefault |
| `on/q8-onecopy` | `+ SAGUARO_Q8_ONE_COPY=1` | q8-onecopy (arm B) |
| `on/sfx-skip` | `+ SAGUARO_SFX_SKIP=1` | sfx-skip (1,0) |
| `on/grid-pad` | `+ SAGUARO_GRID_PAD=1` | grid-pad (1,0) |
| `on/cache-root-run` | `+ SAGUARO_CACHE_ROOT_RUN=1` | cache-root-run |
| `on/arena-prefault` | `+ SAGUARO_ARENA_PREFAULT=1` | arena-prefault |
| `cross/q8-onecopy` | `+ SAGUARO_Q8_ONE_COPY=1 SAGUARO_DENSE_MMQ=1` | q8-onecopy's NEGATIVE arm |
| `pon/sfx-skip` | `+ SAGUARO_MTP_DRAFT_PASSES=1` (the rest off) | sfx-skip (0,1) **and** grid-pad (0,1) - collapsed, one load serves both crosses |
| `cross/sfx-skip` | `+ SAGUARO_SFX_SKIP=1 SAGUARO_MTP_DRAFT_PASSES=1` | sfx-skip (1,1) |
| `cross/grid-pad` | `+ SAGUARO_GRID_PAD=1 SAGUARO_MTP_DRAFT_PASSES=1` | grid-pad (1,1) |

No planned arms on mortar.  **mortar total: ~50 min.**

### p40 - 1 load (the empty baseline), ~5 min - SKIP

The 1.3.10 owed lists name **no port for this box**.  Its card-138 role was issues #14 (`SAGUARO_DENSE_F32`)
and #15 (`SAGUARO_SM61_Q8IL`), both 1.3.8 ports graded in 1.3.9; the 1.3.10 ports are HIP/gfx12 (mortar) or
host-agnostic and were owed on mangonel/mortar.  The schedule is the empty baseline (no ports carried); the
manager should **skip p40 for this batch** (the HOSTS table and the README say so).

## Files changed (one commit, `bench/card-1310/` only)

| file | what changed |
| --- | --- |
| `bench/card-1310/ports.py` | REWRITTEN: the `HOSTS` table (the card-1310 claim strings + a `grade_1310` note per host, p40's saying it grades nothing), the nine `PORTS` rows (the new `mode` / `cross` / `separate_long` / `tool` / `figure_note` fields), and the planner (`loads`) extended for the cross load kind (the `pon/` + `cross/` arms, the partner's off value in the baseline, the collapse of identical loads) and the planned modes (no standard load).  `arms`/`companions`/`by_name`/`in_scope` unchanged |
| `bench/card-1310/table.py` | `verdict()` + `keep_drop_line()` extended with the four mode verdicts (`TOOL-ARM` / `FUNCTIONAL` / `CONFIG-AB` / `NOT-RUNNABLE`); the dead card-138 `PLACEHOLDER` case (the `engram-table-bf16` name) dropped; the demo re-pointed at 1.3.10 rows; the self-name reads card-1310.  The four-figure grade rule is unchanged |
| `bench/card-1310/run_batch.py` | LOGIC unchanged; the cosmetic self-name (claim label, lock file, `--out` default, printed header, dry-run title) reads card-1310 |
| `bench/card-1310/arms.py` | LOGIC unchanged; the prompt seeds read `card1310-*`; the docstring's plan reference reads PLAN-card-prep-1310.md |
| `bench/card-1310/test_card1310.py` | the card-138 module (36 checks) carried over - its port references re-pointed at 1.3.10 rows (`cache-root-run` for the exact-port cases, test-only rows for the exact=False / no-switch cases, p40's empty scope pinned) - plus 8 new checks (`Arm1310Test`) for the cross load kind and the four mode verdicts |
| `bench/card-1310/README.md` | REWRITTEN for the 1.3.10 batch: the nine rows, the new arm kinds, the hosts (p40 grades nothing), the schedule, the tests, the GPU list, the disclosures |

`bench/card-138/` is untouched (kept as it is).  Nothing outside `bench/card-1310/` was modified.  The
generated-file rule was moot (no engine edit).

## Tests run (CPU-only, one at a time; every output under `scratch/`)

The plan names exactly these, and only these were run:

| command | result |
| --- | --- |
| `python3 bench/card-1310/test_card1310.py -v` | **44 OK** (the card-138 module's 36 + the 8 new `Arm1310Test` checks), rc 0; every temp file under `scratch/`, every I/O stubbed - no server, no card, no GPU |
| `python3 bench/card-1310/run_batch.py --host mangonel --dry-run` | rc 0: the protocol step by step, the 6-load schedule, the ~30 min estimate, the planned table (the mode verdicts render), the keep/drop lines |
| `python3 bench/card-1310/run_batch.py --host mortar --dry-run` | rc 0: the 10-load schedule, the ~50 min estimate, the planned table |
| `python3 bench/card-1310/run_batch.py --host p40 --dry-run` | rc 0: the empty baseline, the ~5 min estimate, the empty planned table (no ports) |
| `python3 bench/card-1310/ports.py --host {mangonel,mortar,p40} --schedule` | rc 0 each: the load schedules above |
| `python3 bench/card-1310/table.py --host {mangonel,mortar,p40} --demo` | rc 0 each: the table's shape (KEEP-WIN / DROP-DIFFERS / TOOL-ARM / FUNCTIONAL / CONFIG-AB all render) |

`py_compile` clean on all five modules.  No full suite was run (the plan names none); nothing was built that
touches a GPU.

## The GPU list owed (left to the manager - NONE of it was run here)

**Ahead of all of them, the engine builds**: the merged `generate.cpp` (the `SAGUARO_SFX_SKIP` +
`SAGUARO_CACHE_ROOT_RUN` wiring) has never been compiled by anyone, and the two `.cu` edits (native_mmvq.cu,
native_bf16.cu) and `pinned.cu` are uncompiled here - so the first full CUDA (sm_75, and CUDA 12.x sm_61) and
HIP (gfx1201, `tools/qfn/build_hip.sh`, must print QFN HIP BUILD OK) builds head the list.  Then, per row:

1. **the two batches** (mangonel, mortar) inside each box's protocol; **p40 has no 1.3.10 ports - skip it**;
2. `q8-onecopy`: the first HIP build of the branch's native_mmvq.cu/native_dense.cpp, then the arm A/B + the
   negative arm's log lines; `q8_one_copy_rule_test` (the branch's 29 checks); optional q8_one_copy_parity for HIP;
3. `sfx-skip` / `grid-pad`: the four-arm byte-equal compares + their named ctest gates (suffix_drafter_test,
   window_plan_test, mtp_pass_rows_test; grid_pad_test, tools/check_hip_compat.py);
4. `cache-root-run`: the two-fresh-chats shape + the BRA/RDONE re-read figures; root_boundary_test (17),
   conv_cache_test;
5. `ckpt-live-reuse`: settle the review's MEDIUM-1 (the capture must carry a true stdout+stderr engine log, else
   reread_tokens / sess_event read 0), then the 2-arm A/B via `tools/qwen4/ckpt_reuse_bench.py` (a separate
   long arm); test_ckpt_reuse_bench (17) is the off-card gate;
6. `cache-clear-api`: the real-engine witness (off -> 501, on -> 200 + the clear behaves, the third turn
   continues, mid-answer clear -> in_flight); serve/test_cache_clear (5, mock) is the off-card gate;
7. `arena-prefault`: the cold-start A/B on mortar's serial-lock shape (shape A `SAGUARO_ARENA_PIN_GIB=4` /
   shape B `=none`) + the shared-arena exclusion + the feature-off no-op check; memory_test's prefault cases;
8. `engram-table`: the route-A download (the pinned Q8_0 + BF16 companions, sha256-checked), the three-arm
   speed A/B, and ple_reader_selftest / ple_reader_test --gguf (GPU-configured); engram_check.py --selftest (9)
   is the off-card gate;
9. `ernie-bench`: NOT RUNNABLE here - the reporter of issue #9 is asked to run the five shapes instead;
10. the nine ctest parity gates named per row in card-138's list that still stand (sampler_parity,
    mmq_qwen4_parity, iq_parity, iq_multi_parity, prefill_fused_moe_test, mmvq_il_parity, gemm_f32_parity,
    native_multi_parity, q8_gemv_bench), the KL gate for any port that does not claim exact, and the three
    engine builds (CUDA sm_75, CUDA 12.x sm_61, HIP gfx1201).

## Open questions

1. **The engram-table external source** (`/data/llm/logs/opencode-dev/plans/later/engram-table-bf16/`) is
   outside the worktree and was not read; the row is built from the branch's REPORT (git history) + the in-tree
   `engram_check.py`.  The manager who can read the folder should diff it against this row (the A/B design, the
   pinned companions, the RAM rule are all carried by the branch's REPORT).
2. **p40 grades no 1.3.10 port** - confirm the skip, or name any general port (sfx-skip, cache-root-run) the
   manager wants run on the P40 box too (the owed lists name neither for it).
3. **engram-table is scheduled as ONE config load but is a THREE-arm A/B** (IQ4_NL/Q8_0/BF16, each a different
   `--ple-gguf`).  Should the planner schedule three config loads instead of one, or is the manager running the
   three arms by hand (as the row's note says) fine?
4. **cache-root-run's shape** (two fresh chats with the same long system prompt) and **figure** (the re-read
   tokens on chat 2) are not one of the batch's standard arms; the row carries them as a `figure_note` + the
   gate, and the manager measures them.  Is a dedicated arm owed, or is the note enough?
5. **The mode verdicts** (TOOL-ARM / FUNCTIONAL / CONFIG-AB / NOT-RUNNABLE) are new words in the table; confirm
   they are the right handling (vs, e.g., running cache-clear-api as a speed arm, or ernie as a row on a host).
6. **The cosmetic self-name change** in run_batch.py / arms.py (card-138 -> card-1310): the plan says keep the
   runner/arms unchanged; their logic is unchanged, only the labels.  Confirm that is acceptable (the alternative
   is a 1.3.10 batch that claims to be card-138 and writes into card-138's out folder).
7. **The crosses' byte-equal compare** is the manager's multi-arm gate (the table grades each crossed port's
   baseline-vs-on arm with the standard rule; the `pon/` and `cross/` arms' four-arm compare is named in the
   row's note, not graded by the table).  Confirm that division is what the plan wants.

## Disclosed

* The engram-table external folder was not read (outside the worktree); the row is built from the in-repo
  sources above (open question 1).
* The runner/arms carry a cosmetic self-name change only; their logic is card-138's (open question 6).
* `p40` grades no 1.3.10 port; its schedule is the empty baseline and the REPORT says to skip it.
* No GPU touched (no CUDA/HIP build or test binary, no engine run, no `nvidia-smi`); no sub-agents; no
  questions asked; relative paths only in everything run here; no `cd`, no `git stash`, no `git add -A` (the six
  bench files were added by name); scratch under `scratch/`; `serve/qfn_engine.py` untouched; `bench/card-138/`
  untouched; this report is force-added past the shared `info/exclude` that names `REPORT-*.md`, the house way.