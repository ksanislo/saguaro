# save-tuning — REPORT

Base: `saguaro/q1-save-write-volume` (`d1fd5c3ef`, merged `--ff-only`). Commits on `saguaro/q1-save-tuning`:
`9cb2b3fd6` (step 1 — the replay harness), `2afa0122c` (step 2 — the switches, the re-base, the counters),
`fbdd3f31e` (step 3 — the docs), `66fc16b78` + `42e83afff` (step 4 — the card script, and its host-section
fix). PLAN-save-tuning.md stays uncommitted (house rule); this REPORT is force-added past the shared
info/exclude line that names REPORT-*.md, the house way, in its own commit.

The plan (Ken 12-07): write much less to Saguaro's conversation disk while keeping a good cache state to
reload from. Four steps: an offline replay harness, the policy switches, a recommended default policy + docs,
a card script for the manager. All four are done; every switch defaults to today's behaviour (off), so the
setup's defaults are unchanged until Ken picks.

## Evidence base

The plan's figures (mangonel production, 4x T4, 16 agent slots, Qwen4 UD-Q4_K_XL; NVMe Predator GM7000 2 TB,
~1400 TBW class, 44.4 TB written / 1%) and the save-write-volume REPORT's per-turn budget (state ~118 MB +
newest checkpoint ~118 MB + K/V delta + ~224 MiB/turn of garbage before `SAGUARO_CKPT_LIVE_REUSE`):

- turn saves **1.3-1.6 TiB/day** (12-05..12-07) — the volume this round cuts.

The production logs (`/opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log`, Paul's P40 log) live outside the
worktree and the run rules keep this run from reading them — verified absent from the worktree and from all of
git history. So the plan's "validate within ~10%" is done against the harness's **calibrated synthetic
stand-in** (every byte known; `--validate` checks the parser's counts against ground truth exactly and the
fitted byte model within 10%), and every measured column below is marked **(box)** — it awaits the manager's
run of `scratch/save-tuning/run.sh` (step 4) on the real logs and on mangonel/mortar.

## Step 1 — the replay harness (`9cb2b3fd6`)

`scratch/save-tuning/replay.py` (stdlib only, CPU only): reconstructs what the session-dir machinery did from
a server log — every turn save (place, tokens, written/reused MiB, whole vs delta), background writes and
compactions, direct writes, deletions by reason, restores (RAM vs disk), drops that left RAM unsaved, the
folder's `sess_json` snapshots — and simulates save policies over it: GiB/day by cause (turn/first/evict/
compact/exit), landed/skipped/stolen/budget-dropped turn saves, the log's own restore counts, and the two cost
figures the Pareto needs: the **crash window** (token-seconds past the last landed save, over PREFILL_TOK_S —
the re-read time a crash loses) and the **no-file** figure (the dropped-unsaved conversations' re-reads).

- **Conversation identity**: the log carries no conversation id, so a conversation is a run of turn saves at
  one place whose token counts grow — a drop within 10% inside 15 min is a rewind, a bigger drop is a new
  conversation taking the place. A heuristic, said on the harness's own output; exact on the counts that
  matter for a policy comparison (bytes by cause, save counts, restore counts).
- **Byte model**: state + ckpt*N + K/V delta per turn, fitted to a log's own delta turn-save lines (`--fit`,
  least squares); the defaults are the save-write-volume REPORT's Qwen4-35B-A3B figures (117.7 MB state,
  ~118 MB checkpoints, ~13.8 KB/token).
- **Synth** (`--synth`): the calibrated stand-in — mangonel-shaped (16 slots, 2-5 bursts of 1-6 turns,
  ~0.4 conv/hour/slot, ~6% one-shot compaction summaries, disk restores mostly "(live)" with the odd rewind),
  compactions emitted at the simulator's own garbage rule so generator and simulator agree by construction.
  1.47 TiB/day at seed 7 — inside the plan's 1.3-1.6.
- **Validation** (`--validate`, all OK): the parser's counts against the ground truth (exact), the fitted
  model's written bytes against the logged bytes (within 10%), the policy sanity (every switch cuts or keeps;
  min_tokens=1024 is equal on the agent-shaped stand-in since every synthetic conversation starts past 20K
  tokens — said on the output).
- **Selftest** (`--selftest`): 21 synthetic lines of every format the code prints (session_dir.cpp's
  turn-save/appended/wrote/deleted/read/exit lines, generate.cpp's conversation-cache restored print,
  serve/qfn_engine.py's session_event_text human lines — including the article ("a/an 120,000-token
  conversation") the first draft's regexes missed; fixed during the step).

## Step 2 — the switches (`2afa0122c`)

All in the Qwen engine's folder (`engines/qfn`), all **off by default = today's behaviour**:

| switch | what it does |
|---|---|
| `SAGUARO_TURN_SAVE_DELAY_S=D` | write-behind: a turn's save is written D s after the turn ended (`SessionTurnJob.due`; `writer_loop` waits on min(background due, turn due) instead of spinning). A save still queued when the conversation **goes on** (`TurnHold::begin`: a delta only — a whole capture lands, it births the file) or **away** (`TurnHold::reset`: every queued save — a parked conversation's file is written by its park, a one-shot's is skipped whole) is dropped via the new `SessionDir::cancel_turn`; a due or running save is never touched. |
| `SAGUARO_TURN_SAVE_MIN_TOKENS=N` | a conversation shorter than N tokens is not saved at its turns (`write_turn` refuses, `sess_why=min tokens`). The single-chat lever; `--conversation-cache-min-tokens` gates the RAM park, this gates the disk save. |
| `SAGUARO_WRITE_BUDGET_GIB=G` | the local day's landed writes (every kind, rolling at the first write after midnight — `note_rate_locked`) stop past G GiB: `writer_loop` drops the **oldest** queued turn save first (the conversation least likely to return), then `write_turn` refuses. Only turn saves are gated — a park's spill, a compaction and the exit save write as usual; `flushing_` (exit, destructor) writes everything, budget or not. |
| `SAGUARO_EXIT_SAVE=0` | the engine ends without writing the current conversation — what is on disk is what the last turn (or park) left; the stdin reader still lets go of the folder, the destructor still drains what is queued (session_dir.cpp:140), and the line says what is on disk. |

**The re-base** — the correctness core of the delay. A dropped save leaves the track `gapped` (new
`SessionTurnTrack` field): the file holds only what landed. The next capture (`generate.cpp`'s `turn_capture`)
caps its keep mask at the track's last landed save (`saved_tokens`) and recaptures the cells since — the save
lands as a **delta onto the file's current commit** instead of being skipped and the one after it whole (the
old skip-and-whole path). Nothing ever landed → a whole capture to a new file (where the old path led anyway).
The job carries `rebased`, and `turn_write` skips the `written_seq` check for it. Why that is safe: `save_core`
verifies the chunks a delta leaves out are in the file — chunk hashes are content-addressed per position
(session_log.cpp:326), and the K/V cells under the landed save are the same bytes in any later commit of the
same conversation; a landing clears `gapped`.

**The counters** — new `sess_event=ckpt_use` at the three places the engine knows which checkpoint kind a
restore actually used: `rewind` at the `own_rewind` detection site (the chat-UI regenerate/edit shape
`SAGUARO_CKPT_SPREAD` serves), `disk_live` at the restored print (the whole conversation came back from disk),
`disk_ckpt` / `slot_grid` at the checkpoint mount site. The point: the checkpoint-density default
(`SAGUARO_CKPT_SPREAD`, off since Ken 12-02) can now be set from real use instead of guesswork. And
`sess_event=turn_dropped` (why: went on / went away / min tokens / budget) so a policy's drops are visible.
`serve/qfn_engine.py`'s `session_event_text` prints both as plain lines ("dropped the turn save of ...; its
next save re-bases on the file", "restore used ...").

**Tests** (CPU-only, one at a time, `g++ -std=c++20 -Wall -Wextra -O1 -Iengines/qfn/include -pthread` + the
CMake source lists): turn_save_test **126** (+29: the delayed save not written then landed by flush, a delta
cancelled by go-on gapped with `sess_why=went on`, a rebased delta with `base_seq=2` — never landed — landing
onto the same file, go-on does NOT drop a whole capture, go-away drops a one-shot's whole capture with
`saved_tokens == -1`, min-tokens refusal then acceptance, the budget dropping the oldest then refusing, the
three env reads), session_dir_test **174**, session_log_test **85**, park_release_test **25**,
serve.test_park_budget **18** (+2: the turn_dropped and ckpt_use lines, unknown kinds fall through).

**generate.cpp is syntax-checked only**: `g++ -fsyntax-only -std=c++20 -DSTRATA_VERSION='"..."'
-Iengines/qfn/include -I/usr/local/cuda/include` → rc 0, zero diagnostics (CUDA 13.1 headers on this machine).
The file is 28k lines of CUDA; it cannot be built, linked or run here (no GPU) — the edits are minimal and
local (the `TurnHold::dir` member + the two cancels, the re-base in `turn_capture`, the exit-block split, the
three ckpt_use prints, the `sdir` wiring), and the engine-level verification is listed for the manager below.

## Step 3 — the docs (`fbdd3f31e`)

- `docs/SETTINGS.md`: the four switches as rows next to `SAGUARO_TURN_SAVE` / `SAGUARO_CKPT_LIVE_REUSE`, each
  with its cost said (the delay's drop-and-re-base, the min-tokens vs `--conversation-cache-min-tokens`
  distinction, the budget's turn-saves-only scope and day rollover, the exit-save's destructor caveat).
- `docs/USING.md` gains **"### Disk writes"** under Saved conversations (the anchor SETTINGS.md's rows link
  to): the baseline's volume (~1.3-1.6 TiB/day, the state/checkpoint/K-V breakdown), the policy table with
  the harness's synthetic estimates and what each costs, and the plan's per-workload recommendation:
  - **agent workloads like mangonel**: the delay (their bursts return within seconds-to-minutes; ~30% of
    today at 120 s) + `SAGUARO_CKPT_LIVE_REUSE=1` + `SAGUARO_WRITE_BUDGET_GIB` as the hard cap; checkpoints
    at the code default unless the new `ckpt_use` counts show the traffic needs `SAGUARO_CKPT_SPREAD`;
  - **a single chat user**: the delay + `SAGUARO_TURN_SAVE_MIN_TOKENS` + `SAGUARO_EXIT_SAVE=0` on a
    fast-restart box; the cost is the crash window (the turns since the last landed save re-read);
  - **a small PC**: `--session-saves evict` + a modest budget; keep the exit save on (it is the small box's
    durable write besides evictions).
  Explicitly a recommendation — the setup's defaults stay until Ken picks.
- **The plan's premise corrected**: the plan says the other engines "share the session-dir helpers". They do
  not — verified by grep: `src/{ds4,hy4,ik2,ling,mm3}` mention SessionDir only in comments crediting QFN's
  implementation; the machinery lives in `engines/qfn/src/core` (session_dir.cpp, session_log.cpp,
  conversation_file.cpp) and nothing else includes it. The other engines have their own save paths
  (`maya/program/restore.hpp`, `bg_writer.hpp`); the same switches there mean porting the policy layer, which
  is stated plainly in USING.md and here.
- Two stale defaults fixed on the way: the `SAGUARO_SLOT_GRID` row said `SAGUARO_CKPT_SPREAD` was "on by
  default" and the `--prompt-cache` row said "(32768 by default)" — the code says 0 = off
  (conversation_cache.hpp:63, "Ken 12-02: no grid by default"); both now say off.

## Step 4 — the card script (`66fc16b78`, fix `42e83afff`)

`scratch/save-tuning/run.sh` — four sections:

- **host** (verified green end-to-end here, rc 0): the four session-dir modules built and run one at a time,
  serve.test_park_budget, and the step-1 harness (`--selftest`, `--synth --validate`, then `--synth` writes
  synth.log and the Pareto sweep runs over it — the fix `42e83afff`: `--synth --policies` in one call never
  printed the table, `--synth` returns after writing the file).
- **replay** (box): `run.sh replay <log> ...` → `replay.py --fit --policies` over the real logs — the
  measured columns below.
- **card** (box, GPU): `SAGUARO_TEST_EXE=<candidate> run.sh card <config.json> [port]` → `card_run.py`: per
  policy (today, delay120, delay120reuse, evict, min1024, budget64, exitoff; `--policies` overrides) a fresh
  test copy of the config (cardrun: its own log + session folder, wiped per policy, `--session-dir` added when
  the config has none), the policy's env folded into the test config's `env` (the server merges it into the
  engine's environment — no os.environ leakage between policies in one process), then `agent_replay.py`:
  **12 conversations at once** (one thread each — the slots feel the pressure), **3 turns** each, a uniform
  **3-120 s pause** between turns drawn from the seed alone (same seed every policy: identical traffic),
  every request streamed for the **time-to-first-token** (cardrun's `stream_tokens` — the one HTTP
  implementation). The plan's two figures: the writes from the process tree's `/proc/<pid>/io` write_bytes
  (the serve launcher and its descendants via the ppid chain; a **floor** — the kernel's writeback of dirty
  pages lands on flusher threads and is not attributed to the writer) cross-checked against the session
  folder's own byte growth (exact, on disk), and the returning turns' TTFT (turn > 1 — the figure a dropped
  save costs). Plus the engine's own counts from the two logs (turn saves landed / dropped, ckpt_use). One row
  per policy, printed and written to `table.json`; one policy failing does not end the run.
- **all**: host then card.

Verified here, no GPU: `bash -n`, `py_compile`, `--help` (the cardrun import), the usage/error paths (rc 2),
the host section green end-to-end, and card_run's config plumbing up to the server start with a fake config
(ensure_slot_dir → write_test_config → env fold → CardServer.start → wait_ready's clean "the server died
while loading", FAILED rows, table.json written).

## The Pareto table (synthetic stand-in, seed 7, 24 h, 16 slots, agent shape)

| policy | GiB/day | vs today | landed | skipped | crash s/day |
|---|---|---|---|---|---|
| today (turn, delay=0, ckpt=2.6) | 1,573.6 (modelled) / 1,472.0 (logged) | — | 1,915 | 0 | 63 |
| delay=30 | 530.5 | 34% | 589 | 1,326 | 164 |
| delay=60 | 515.9 | 33% | 575 | 1,340 | 166 |
| delay=120 | 478.1 | **30%** | 528 | 1,387 | 209 |
| delay=300 | 371.4 | 24% | 398 | 1,517 | 260 |
| evict only (RAM park first) | 210.5 | **13%** | 0 | 0 | 1,679 |
| ckpt=1 (deepest alone) | 1,314.8 | 84% | 1,915 | 0 | 63 |
| ckpt=1 + delay=120 | 404.6 | 26% | 528 | 1,387 | 209 |
| min_tokens=1024 | 1,573.6 | 100% (agent shape: every conv starts past 20K) | 1,915 | 0 | 63 |
| budget=500 GiB/day | 569.4 | 36% (a cap, not a shape: past it the oldest goes) | 653 | 1,262 | 966 |
| exit save off | 1,573.6 | 100% on a 24 h stand-in with one exit line | 1,915 | 0 | 63 |
| rewrite whole every time | 3,301.9 | 210% (the cost of losing the append path) | 1,915 | 0 | 63 |

The modelled "today" (1,573.6) runs ~7% above the logged bytes (1,472.0) — inside the validate's 10%; the
table compares policies by ratio, which is what the choice turns on. The crash-window column is the Pareto's
other axis: the delay trades ~150-200 s/day of crash-window for ~70% of the writes; evict trades ~27 min/day
for ~87%. **(box)**: the same table over the real logs (`run.sh replay`) and the card table (writes MiB,
folder MiB, saved/dropped/ckpt_use, return-TTFT p50/p95/max per policy) on mangonel and mortar.

## For the manager (card scripts — the plan: the manager runs the box work)

1. **The measured columns** — on the box, read-only over the production logs:
   `./scratch/save-tuning/run.sh replay /opt/llm/saguaro/saguaro-qwen4-35b-a3b-ud-q4_k_xl.log` (and Paul's
   P40 log): `--fit` reports the box's own byte model, `--policies` the table above over real traffic.
2. **The card A/B** — mangonel (CUDA) and mortar (HIP), each with the candidate build:
   `SAGUARO_TEST_EXE=<build> ./scratch/save-tuning/run.sh card <config.json> [port]` — the seven-policy
   table; the `today` row is the install's behaviour, the rest the policies' cost and saving.
3. **The new paths, engine level** (GPU — none of this ran here):
   - `SAGUARO_TURN_SAVE_DELAY_S=120` + a chat-shaped regenerate: the `turn_dropped ... (went on)` line, the
     next save landing on the **same** file (its "already in its file" grows), `ckpt_use` lines on the disk
     restores;
   - `SAGUARO_EXIT_SAVE=0`: the "exit save off ... file(s), MiB on disk" line, no writes at shutdown;
   - `SAGUARO_WRITE_BUDGET_GIB` at a small value: the budget drop lines, the conversation's next save
     re-basing on its file;
   - **all switches off = today**: the host tests pin this (126+174+85+25+18 checks); the card `today` row
     confirms it engine-level.
4. Optional: `nvme smart-log` 24 h A/B (the save-write-volume round's suggestion, unchanged).

## Open items

- The measured columns above — they await the box runs (1) and (2).
- Whether the box sets `SAGUARO_CKPT_SPREAD` (decides the ckpt column's meaning; the `ckpt_use` counts now
  answer it from real use).
- Ken's policy choice — the recommendation is in USING.md "Disk writes"; the defaults stay until he picks.
- The other engines (GLM/DS4, Hy4, IK2, Ling, MM3): the switches are the Qwen engines'; giving them the same
  levers means porting the policy layer onto their save paths (not started — the plan's premise that they
  share the helpers does not hold).
- The budget's day semantics: the local day rolls at the first write after midnight — a run that writes
  nothing never needs the roll and owes no budget.

## Disclosures

1. **The stale extract rule**: the run rules (and older docs) say to edit `engines/qfn/serve/server.py` and
   re-run `tools/saguaro/extract_qfn_engine.py`. `serve/qfn_engine.py`'s own header says "This file is the
   source: edit it directly"; `engines/qfn/serve` was deleted by `3b064de7d`; the extractor does not exist.
   This round edited `serve/qfn_engine.py` directly, as the previous branch did — disclosed, same course.
2. **generate.cpp is syntax-checked only** (rc 0, zero diagnostics — see step 2): no compile, link or run
   here (no GPU). The engine-level verification is listed for the manager.
3. **The ckpt_use overlap**: a rewind that also mounts a disk checkpoint prints both `sess_why=rewind` and
   `sess_why=disk_ckpt`/`slot_grid` (two lines, one restore). Accepted: the counts are per-kind, which is
   what the density decision reads; a restore is never double-counted within one kind.
4. **Pre-existing warning**: `-Wmissing-field-initializers` at conversation_file.cpp:1395/:1540 (the variable
   named `error`) — not this change's; greps for "error" in the build output pick it up.
5. **The plan's premise** about the other engines sharing the session-dir helpers does not hold (verified by
   grep) — said in step 3's docs and commit, and repeated above.
6. **Conversation identity** is a heuristic (the log carries no conversation id) — said on the harness's own
   output; exact on the counts a policy comparison turns on.
7. **Run-rule compliance**: no GPU use (building/checking GPU code is fine — the syntax check used the CUDA
   headers; no nvidia-smi, no engine run, no card); nothing outside the worktree read, listed or written (the
   `/opt/llm/saguaro/.venv/bin/python` interpreter is the run rules' own exception, used for the serve tests);
   named-path commits only, never `-A`; no attribution lines; the PLAN stays uncommitted; this REPORT is
   force-added past the shared exclude in its own commit — the plan's exception.