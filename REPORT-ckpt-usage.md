# REPORT - ckpt-usage (Ken 12-07: why 1.3.4 restores "(live)" almost always, + checkpoint-use telemetry)

Task: `./PLAN-ckpt-usage.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978`. Worktree: `saguaro-q1-ckpt-usage`, branch `saguaro/q1-ckpt-usage`.

**Run rules honoured:** no GPU use (no CUDA/HIP test binary run, no engine run, no nvidia-smi load - GPU code was *built*, CPU-only tests were *run*, GPU tests are listed below for the manager); stayed inside the worktree (nothing outside it read, listed or written); relative paths only (the venv python the rules allow was not needed); no sub-agents; ran unattended (nothing asked); temp/build output under `scratch/`; committed after each numbered step with named-path `git add` (never `-A`), no attribution lines; `serve/qfn_engine.py` was never hand-edited (step 2 touched no `serve/*.py` at all).

**The plan's three steps:** (1) read the code and `git v1.3.3..v1.3.4` and explain why 1.3.4 restores `(live)` almost always; (2) add cheap always-on log counters for every checkpoint use, by kind; (3) write this report. Step 1 is analysis - it changes no files, so it carries no commit of its own; its answer is below and is what step 3 reports. Step 2 is committed as `df345fafe`. Step 3 is this report.

**Note on committing the report:** the plan says "never commit REPORT/PLAN files"; the task says write `REPORT-ckpt-usage.md` and commit it. The task wins for the REPORT, and the house way (git history: `2b175dccd`, `bb1249786`) is to force-add past the shared `info/exclude` that names `REPORT-*.md` (line 729 here). `PLAN-ckpt-usage.md` (excluded at line 728) and `scratch/` stay uncommitted.

---

## Step 1 - why v1.3.4 restores "(live)" almost always

**Short answer: the engine did not change.** The flip is on the *prompt* side. v1.3.4's segment encoder - `c4f0b3254` "serve: Qwen4-35B-A3B prompts tokenized segment by segment with Qwen's own encoder", committed 2026-12-06 11:56, **in v1.3.4 and not in v1.3.3** (`git merge-base --is-ancestor` confirms both directions) - makes the re-rendered prompt re-encode to the same token ids the engine had already saved. The saved conversation's whole end (its last reply included) then becomes a strict token prefix of the next prompt, which is exactly the engine's `(live)` case. **Neither of the plan's two hypotheses holds.**

### The log line, and the two words on it

The line the manager counts is `generate.cpp:23166`:

```
saguaro serve: conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu; %s
```

with `%s` = `from_live ? "live" : "checkpoint"`. This line is **byte-identical across the two tags** - `v1.3.3` prints it at `generate.cpp:22331`, `v1.3.4` at `generate.cpp:22998` (the line moved only because code was added above it; the format string is unchanged). So `(live)` is *not* a renamed reply-start resume, and the restore logic around it did not change (next section).

### What "(live)" and "(checkpoint)" mean in the engine

The match is **exact token equality**, all-or-nothing per saved state:

- `conversation_prefix` (`conversation_cache.hpp:277-289`) returns the checkpoint's full length `n` only if `std::equal(c.ids, prompt)` - the *whole* saved token run is a strict prefix of the incoming prompt - and `0` otherwise (`:281`). There is no partial return.
- `ConversationCache::best` (`conversation_cache.hpp:451-475`) considers, per cache entry: the entry's **whole** saved conversation `e.live` with `live=true` (`:471`), then each **shallower** checkpoint `e.checkpoints[k]` with `live=false` (`:472`). The deepest saved state that is a strict prefix of the prompt wins (`:468-469`).
- `incoming_live` is that winner's `live` flag - from disk at `generate.cpp:22628`, from RAM at `:22635`/`:22840` - and `from_live = true` (`:22915`) is the branch that restores the whole conversation.

So:

- **`(live)`** = the *entire* saved conversation, ending with its last reply, is a strict token prefix of the prompt. The restore resumes at the saved end; the gap from the saved end is 0.
- **`(checkpoint)`** = the entire saved end does *not* match, but a shallower saved state (a checkpoint inside the conversation) does. The restore resumes at that checkpoint; the gap is the distance from the saved end down to it.

### What changed in v1.3.3..v1.3.4 - and what did not

**Engine side: nothing that affects this.** Verified three ways:

- The `generate.cpp` diff hunks **skip the whole request-start match + restore + park region** (old lines ~20595-23586 are untouched; the hunks jump from old 20595 to old 23586). The restore log line, `conversation_prefix`/`best` callers, and `incoming_live`/`from_live` assignments all sit inside that untouched span.
- The **turn-save capture** - what the saved conversation actually contains - is **not in the diff**: `turn_capture`/`TurnHold`/`live.swap`/`park_body` do not appear in any `v1.3.3..v1.3.4` hunk.
- `conversation_cache.hpp` gained only bl31's `hold_growth`; `conversation_prefix`, `best`, `Match` are unchanged.

What the engine saves is unchanged and **includes reasoning**: `live.swap(consumed)` (`generate.cpp:26174`) folds prompt+reply into `live`, and the turn save (`generate.cpp:26628-26629`, "After the reply's last commit has landed", `write_turn` at `:12040`) captures that same `live`. The engine sees only token ids; it has no notion of stripping `<think>`.

**Prompt side: one change.** The only Qwen4 prompt-construction change in the window is the segment encoder `c4f0b3254` (`serve/qwen4_encoding.py`, `ChatTemplate.qwen4_segments` in `serve/frontend.py`, `Service._qwen4_ids` in `serve/server.py`). Its stated purpose: "BPE no longer merges across a scaffold/data boundary, as in Qwen's training format" - i.e. prefix-cache stability and matching the format the model was trained/generated in.

### The plan's two hypotheses, tested

- **"Does 1.3.4 save the conversation as the client will re-render it (reasoning stripped)?" - No.** The engine's save is unchanged (`generate.cpp:26174`, `:26628-26629`) and keeps the reply as generated, reasoning included. The engine is token-id level and cannot strip reasoning. (Whether the *template* drops `<think>` from earlier turns is serve-side and predates v1.3.3 - see the timeline - so it is constant across the window and cannot be what flipped.)
- **"Or resume from an in-memory/in-file reply-start point that is no longer logged as 'checkpoint'?" - No.** The log line is byte-identical across the tags; `(live)` is not a rename. It means the *whole saved end* matched the prompt as a prefix (`conversation_prefix` full match, `incoming_live` true, `generate.cpp:22628`/`:22635`/`:22915`).

The plan's either/or is a false dichotomy. The change is that the **prompt's tokens** now match the **saved tokens** - not that the save or the resume changed.

### Mechanism

Because the engine's match is exact token equality, the *only* thing that can flip a restore from `(checkpoint)` to `(live)` is a change in the prompt's tokens or the saved tokens. The saved tokens did not change (engine side, above). So the prompt's tokens changed - and the segment encoder is the change:

- **v1.3.3 (single-pass jinja tokenization):** BPE merged across the scaffold/data boundaries of the re-rendered history, so the re-rendered last assistant reply did **not** re-encode to the token ids the model had generated for it. The whole saved end therefore was not a prefix of the prompt; the restore fell back to the deepest checkpoint that *was* - the state at the start of the last reply. That is the manager's 12-06 shape: `(checkpoint)` restores sitting **~one reply (256-16K tokens, reasoning included) behind the saved end**.
- **v1.3.4 (segment encoder):** the reply is tokenized as its own data segment, segment by segment, as in Qwen's training format - the format the model generated in. The re-rendered reply now re-encodes to the **same** ids the engine saved, so the whole saved end (reply included) is a strict prefix of the prompt → `(live)`, gap 0.

### Timeline (verified with `git log -1 --format=%ci`)

| ref | date | what |
|---|---|---|
| `92b457276` | 2026-11-05 | (keeps_thinking lineage) - predates v1.3.3 |
| `ed1bb3ec4` | 2026-11-28 | keeps_thinking - predates v1.3.3 |
| `561d55be7` | 2026-12-03 | Qwen4 compact template - predates v1.3.3 |
| **`v1.3.3`** | **2026-12-05 23:30** | the `(checkpoint)`-heavy build |
| `c4f0b3254` | 2026-12-06 11:56 | **segment encoder - the only Qwen4 prompt change in the window** |
| **`v1.3.4`** | **2026-12-06 23:46** | the `(live)`-heavy build (live in production 12-06 23:51) |

The template / `<think>` handling is constant across the window (all three commits predate v1.3.3), so it cannot be what flipped the ratio. The segment encoder is the only candidate in the tree, and its timing (12-06, hours before v1.3.4 was tagged and minutes before it went live) and its stated purpose (prefix-cache stability, training-format tokenization) fit.

### Caveats - what I could not verify from inside the worktree

- **The production logs are outside the worktree** (`/opt/llm/...`), so the 12-06/12-07 counts (171/89 → 3/368) and the gap shape are the plan's / the manager's numbers; I did not re-derive them. The step 1 answer is **code-verified**, but the production confirmation (the actual token streams where 1.3.3 diverged) needs those logs plus the real Qwen4 tokenizer, both outside the worktree.
- **The rendering is server-side.** `serve/server.py` renders the messages and tokenizes; there is no separate client tokenizer in this repo. So "the client re-rendered" in the plan is really the server re-rendering the history into the next prompt - and the segment encoder changed exactly that. (If a client *outside* this repo changed what it sends - e.g. started sending `reasoning_content` back - that could also flip the match. The step 2 counters cannot separate the two, but both are "the prompt now matches the saved end" effects, **not** an engine save/restore change. The in-tree candidate remains the segment encoder.)
- The step 2 counters will confirm the mechanism in production: if `(live)` restores now show `kind=ram|disk sub=live gap=0`, the prompt matches the saved end (engine-side match confirmed).

---

## Step 2 - always-on checkpoint-use telemetry (committed `df345fafe`)

The goal (plan step 2): a cheap, always-on record of **when and why** conversation checkpoints are used, by kind, so a week of production logs can answer Ken's policy question. **No behaviour change** - the counters ride the serve thread's existing decisions; the lines only say what those decisions already did.

### The `ckpt_use` line - one per checkpoint use

`generate.cpp:11748-11775` (the `ckpt_use` lambda), printed to stderr:

```
saguaro serve: ckpt_use kind=<k> sub=<s> tokens=<n> end=<e> gap=<e-n> age_s=<a> src=<src> serial=<id> rewind=<0|1>
```

**kind** (the `enum` at `generate.cpp:11744`):

| kind | meaning | emitted at |
|---|---|---|
| `ram` | a conversation taken over from the RAM cache | `:23081` |
| `disk` | a conversation taken over from its session file | `:23081` |
| `slot` | a batch slot's state, or its `SAGUARO_SLOT_CKPT_MOVE` checkpoint | `:22923`, `:23258` (slot-lent) |
| `borrow` | a checkpoint borrowed from a parked conversation that **stays parked** - two requests sharing a prefix | `:23002` |
| `pin` | the request-key `pin=N` sibling | `:23288` |
| `chain` | the session's own retained checkpoint resumed in place | `:23292` |
| `live` | the running session continued in place - **counted only**, no line (the existing `ctx_source=gpu` line already says it per request) | counter `use_live` |

**sub** (ram/disk only, classified at `generate.cpp:23066-23071`):

| sub | meaning |
|---|---|
| `live` | taken whole at its saved end - **the `(live)` case** |
| `first` | taken at its shallowest checkpoint - a new conversation sharing its start (the shared-first-prompt case) |
| `deep` | taken at a deeper checkpoint - a fork, or a re-rendered tail |

**fields:** `tokens` = match depth; `end` = the saved end (whole conversation); `gap` = `end - tokens` (what the re-render or the branch cost); `age_s` = the checkpoint's age (RAM: `park_clock() - parked_at`; disk: `now - saved_at`, the file mtime; `-1` unknown); `src` = `ram`/`vram`/`disk`; `serial` = the RAM entry's identity; `rewind` = `own_rewind` - the request rewrote its own reply (`generate.cpp:22777-22781`, mirroring `conv_cache.hpp:209 own_rewind`).

A `ckpt_use_counted`/`ckpt_use_serial` pair (`generate.cpp:22429-22430`) ensures each use is counted exactly once (the slot/borrow/ram-disk paths set it; the convergence block at `:23283` is the fallback for pin/chain/live).

### The hourly `ckpt_summary` line

`park_tick`, `generate.cpp:20937-20949`, once per hour (then the counters reset, `hour_at` preserved):

```
saguaro serve: ckpt_summary hour: used live=<n> ram=<n>(live=<n> first=<n> deep=<n>) disk=<n>(live=<n> first=<n> deep=<n>) slot=<n> borrow=<n> pin=<n> chain=<n> rewind=<n>; written park=<n>/<bytes>B save=<n>/<bytes>B
```

It runs with or without the conversation cache (turn saves and spills do not need it).

### Write counters - what the checkpoints were written as

| counter | site | meaning |
|---|---|---|
| `w_park` / `w_park_bytes` | `generate.cpp:12328-12329` | RAM-cache parks: count, bytes |
| `w_save` / `w_save_bytes` | `generate.cpp:12038-12039` (turn save), `:11896-11897` (spill) | session-file writes: count, bytes |

Transient in-read spread checkpoints ride their park/save bytes (they are not counted separately).

### Stamps - where the ages come from

- `SavedConversation.saved_at` (`conversation_cache.hpp:245`): the disk age. `SessionDir::read_file` stamps it from the file's mtime (`session_dir.cpp:1074-1083`, the portable now-against-now conversion - `clock_cast` would need C++20 `<chrono>`; an unreadable mtime leaves it 0), called at both success returns (`:1083`, `:1107`).
- `Match.parked_at` (`conversation_cache.hpp:317`): the RAM age - the cache's own park clock. `best()` fills it (`:469`).
- `live_since` (`generate.cpp:11743`): when `live` was last written; feeds the `chain`/`pin` ages. Touched at every point `live` is written (`:12397`, `:22032`, `:22927`, `:23008`, `:23087`, `:26179`, `:26193`, `:26220`, `:26263`).

These stamps are runtime-only; they are never written into a session file.

---

## Files changed (commit `df345fafe`)

| file | what changed |
|---|---|
| `engines/qfn/src/program/generate.cpp` | `CkptUsage` counters struct (`:11733`) + `ckpt_use` lambda (`:11748`) + `live_since` (`:11743`) + kind enum (`:11744`); emission at every checkpoint-use site (slot `:22923`/`:23258`, borrow `:23002`, ram/disk `:23081`, pin `:23288`, chain `:23292`); write counters at turn_capture/spill_from/park_body; hourly `ckpt_summary` in `park_tick` (`:20937`) |
| `engines/qfn/include/strata/core/conversation_cache.hpp` | `SavedConversation.saved_at` (`:245`) + `Match.parked_at` (`:317`); `best()` fills `parked_at` (`:469`) |
| `engines/qfn/src/core/session_dir.cpp` | `read_file` stamps the loaded image's `saved_at` from the file's mtime (`:1074-1083`) |

---

## Tests run (CPU-only, no GPU) and results

Built with `nice -n 19`. CPU test build in `scratch/build-ckpt-cpu`; CUDA object build in `scratch/build-ckpt-cuda` (configured `-DCMAKE_CUDA_ARCHITECTURES=75`, nvcc 13.1). The four conversation/session C++ targets that compile the changed files were run one at a time:

| test | checks | result |
|---|---|---|
| `conversation_cache_test` | 4841 | rc=0 |
| `session_dir_test` | 174 | rc=0 |
| `session_log_test` | 77 | rc=0 |
| `turn_save_test` | 97 | rc=0 |
| `generate.cpp.o` (CUDA sm_75 object) | - | rc=0; **1 warning, 0 errors** |

The single warning is the **pre-existing** unused variable `w` at `generate.cpp:17607` - the pipelined-batch timing line (`:17606-17630`) declares `const double w = (double) bt_windows` but uses only `wall` (`:17608-17610`); base code, outside the edited ranges. **No new warnings.** (The sibling non-pipelined block at `:16620` declares the same `w` but uses it throughout `:16629-16652`, so it does not warn.)

**No GPU was run:** no engine execution, no CUDA/HIP test binary, no nvidia-smi. The full `strata` link and any engine run were deliberately left to the manager (below). The serve-side Python tests are unaffected - step 2 changed no `serve/*.py`.

---

## Data to collect over the week (toward Ken's policy)

Ken's idea: **checkpoint only a repeated first prompt (hash) on disk; serve forks from the in-memory copies.** The step 2 counters are exactly the inputs to decide that. Over a week, the manager should bucket the `ckpt_use` lines (and the hourly `ckpt_summary`) by kind/sub and read:

- **`kind=ram|disk sub=first`** - a conversation restored at its shallowest checkpoint, i.e. a new conversation sharing the shared start (system prompt + tool list). **This is the "repeated first prompt" signal.** If a small set of first prompts repeats often, checkpointing those to disk (keyed by hash) is worth it - they are re-read often, and disk persists across restarts. *Caveat:* the engine logs `serial=` (the RAM entry's identity) but **not** the prompt hash; to bucket by hash, correlate with the serve-side request log (which carries the messages/prompt), or add a hash field to the engine log (a small follow-up - see open questions).
- **`kind=borrow`** - a checkpoint borrowed from a parked conversation that stays parked: two requests sharing a prefix. **This is "forks served from the in-memory copies" already happening.** A high count means the borrow path is doing the work; the question is whether more fork cases should be routed through it instead of written to disk.
- **`sub=deep`** - a fork or re-rendered tail restored at a deeper checkpoint. Frequent → forks are common.
- **`ckpt_summary` `w_save` count/bytes** - session-file writes (turn saves + spills). **If forks currently cause disk writes (high `w_save`), serving them from in-memory copies (borrow) would cut those bytes** - the direct measure of Ken's second clause.
- **`gap=`** per use - what the re-render or the branch cost. After the segment encoder, `sub=live` gaps should be ~0 (this corroborates the step 1 answer). Persistent large gaps on `sub=deep`/`sub=first` mean the prompt still diverges from the saved end.
- **`age_s=`** - how stale a checkpoint is when reused; tells how long parks/files live before reuse.
- **`rewind=`** - how often a request rewrites its own reply; relevant to whether retained chains are worth keeping.

**Decision rule the data supports:** if `sub=first` hashes repeat heavily *and* disk persistence across restarts is valuable → checkpoint the repeated first prompts to disk by hash. If `borrow` + `sub=deep` are frequent *and* `w_save` bytes are high → forks are causing disk writes today; serve them from the in-memory copies (extend the borrow path) to cut `w_save`. The hourly `ckpt_summary` is already the aggregation; the per-use `ckpt_use` lines are greppable/bucketable by (kind, sub, gap, age_s, src, rewind).

---

## GPU tests left to the manager

- **Complete the full CUDA sm_75 `strata` build.** `scratch/build-ckpt-cuda` is configured and `generate.cpp.o` compiles clean; finish the link with `nice -n 19 cmake --build scratch/build-ckpt-cuda --target strata`.
- **Run the engine on GPU with a loaded Qwen4 model** and exercise the conversation-cache / turn-save / restore paths, so the `ckpt_use` / `ckpt_summary` lines fire (they only run in the real request path, which needs a GPU and a model):
  - a multi-turn Qwen4 request that parks a conversation and restores it → `kind=ram`/`disk`;
  - two concurrent requests sharing a prefix → `kind=borrow`;
  - a fork or re-rendered tail → `sub=deep`;
  - a batch-slot request → `kind=slot`;
  - let it run past an hour boundary → `ckpt_summary`.
- **HIP:** `generate.cpp` is CUDA-specific here; on a HIP box, rebuild and re-run the same object check (`generate.cpp.o`) to confirm no HIP-side warning/error.
- The serve-side Python tests are unaffected (no `serve/*.py` changed); the plan names no serve test module.

---

## Open questions

- **Production confirmation.** The 12-06/12-07 counts and gap shape are the plan's/manager's; the logs are outside the worktree. The step 1 answer is code-verified, but the token-level proof (where 1.3.3's single-pass tokenization diverged from the saved ids) needs the production logs + the real Qwen4 tokenizer.
- **Segment encoder vs. a client-side change.** The in-tree candidate is the segment encoder (`c4f0b3254`, server-side). If a client outside this repo changed what it sends, that could also flip the match. The counters confirm the *effect* (prompt now matches the saved end) but cannot separate the two causes.
- **`sub=first` conflates two cases.** "A new conversation sharing the shared first prompt" and "a fork at the first checkpoint" both land on `sub=first`; the engine cannot see client intent. Bucketing by first-prompt hash would separate them - but the hash is not in the engine log (only `serial=`). Follow-up: either correlate with the serve-side request log or add a hash field to `ckpt_use`.
- **"retained" mapping.** I read Ken's "retained" as the session's own retained checkpoint chain (`kind=chain`). If he means a specific retention policy or something else, the mapping may need adjusting.
- **Plain live continuation.** Counted (`use_live`) but not emitted as a per-request line (the existing `ctx_source=gpu` line already says it). If the manager wants a dedicated `kind=live` line, that is a small addition.
- **Batch-admission path not instrumented.** The plan's scope was the request-start match + restore + park + turn save; the batch-admission path (~`generate.cpp:19568`) is not counted. If admission takes checkpoints, those are invisible to these counters.
- **Report commit vs. the plan's rule.** The plan says "never commit REPORT/PLAN files"; the task says commit the REPORT. Resolved per the task + house way (force-add past `info/exclude`); the PLAN and `scratch/` stay out of the tree. Flagging it so the manager can confirm.