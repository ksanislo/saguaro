# REPORT - batch-admit-fallback

Task: PLAN-batch-admit-fallback.md - 1.3.4 on Paul's P40 production (`--parallel 2`, one 24 GB card): a
conversation over ~130K ended after 1 token - `batch admission failed: elastic slots: the slot budget
(SAGUARO_ELASTIC_SLOTS_MIB) has no room for 167634 cells in slot 0`, then `[saguaro] done: 1 tokens in 4 s
(length, cancel=False)` - which the client (opencode) shows as max tokens. Base: saguaro/dev (ec20e9978).
Branch: saguaro/q1-batch-admit-fallback, 6 code commits + this report, named paths only, no attribution
lines. No GPU was run: the engine change was host-compiler syntax-checked only; the GPU list for the manager
is below.

## What changed

The bug's shape: `BGEN <slot> <max_new>` is rewritten by the engine to `GEN 1` - the solo path reads the
prompt and makes the first token, then `copy_to_slot` copies the conversation into the batch slot, which
decodes the rest. When the copy's fit fails (the slot budget cannot back the whole conversation), the engine
printed `BADM <slot> 0` and the request simply ended: its 1 token, DONE finish `length` - the client reads
that as max tokens. Only the no-RAM refusal had a way out (`BADM <slot> 0 ram` -> the driver continues the
request in the solo session, which still holds the conversation).

Three halves, per the plan:

1. **Engine** (`engines/qfn/src/program/generate.cpp`, the BADM site of the serve loop): a failed
   `copy_to_slot` is classified. The no-RAM refusal keeps its marker (`BADM <slot> 0 ram`, as before); the
   VRAM (`no VRAM is left`) and slot-budget (`elastic slots: the slot budget (SAGUARO_ELASTIC_SLOTS_MIB) has
   no room`) refusals - new - print `BADM <slot> 0 solo`, with an engine line saying the slot could not hold
   the conversation, the solo session still holds it, and the marker sent. The elastic give path (the expert
   cache giving the slot budget its room) already runs inside the fit before this point - `slot_fit` calls
   `give()` per stage and retries; the marker is what is left when the card has given all it can. An unmarked
   `BADM 0` (a device sync failure, ...) ends the request as 1.3.4 did - scoped to memory refusals,
   deliberately (a poisoned context fails the solo path too, and the engine exits on a sticky one).
2. **Server** (`serve/qfn_engine.py`, `generate_batched`'s BADM handling): the fallback that existed for
   `ram` now covers `solo` too - when nothing else decodes (and more than one token is left, and no cancel),
   the request goes on in the solo session with the engine's marker said on the line
   (`[saguaro] slot N could not hold this conversation (no VRAM / no slot budget): it goes on in the solo
   session (batch-admit fallback)`); otherwise it ends on the 503 that says why (`EngineOutOfRam` /
   `EngineOutOfVram` - retryable, never the silent 1-token length). The fallback also books the conversation
   in `main_held` (the main context holds it now - the fallback's own premise; the clear above leaves it
   empty, which would tell the next request's SAGUARO_SLOT_SOLO routing the main context is free when it is
   not). An unmarked `BADM 0` behaves exactly as before.
3. **Setup** (`saguaro.py`, `qfn_parallel_slot_check`, called by `write_config_qfn` and
   `write_config_qwen4`): on ONE card, `--parallel N > 1` is refused when the context's K/V
   (ctx x the engine's measured kv_bytes_token - `QF.KV_BYTES` for Qwen3.8-Flash-Next, `Q4F.kv_layers x
   KV_BYTES_LAYER` for Qwen4) outgrows the card's slot budget (`SAGUARO_ELASTIC_SLOTS_MIB` as the config's
   env carries it, the engine's default 1024 MiB a card) - with the numbers and the way out (`--parallel 1`,
   a shorter `--context`, or the budget raised). Skipped where the check does not apply: several cards (each
   its own budget), `--parallel 1`, the elastic slots off or lean (a lean slot holds no VRAM arrays backed
   from a budget), and AMD (the engine forces lean slots there whatever the env says). The refusal is the
   setup's own kind (`ling_parallel`'s shape): what cannot be promised is not written.

The give path was already on in Paul's config (`SAGUARO_ELASTIC_SLOTS_GIVE=1` rides `QF.GENERIC_ENV` into
every config the setup writes) and still could not fill the gap - see the investigation below.

## Files

- `engines/qfn/src/program/generate.cpp` - the BADM site: refusal classification, the `solo` marker, the
  engine's line (commits c8e8bd904, ebf8ed0bc).
- `serve/qfn_engine.py` - the driver's BADM handling: `ram`/`solo` fallback, which-refusal line, the
  `main_held` booking (commits 070e64f95, 8193988da). NOTE: the task's workflow line ("change
  engines/qfn/serve/server.py and run tools/saguaro/extract_qfn_engine.py") names a generator that no longer
  exists - commit 3b064de7d (12-05) deleted `engines/qfn/serve` and `tools/saguaro/extract_qfn_engine.py`
  and made `serve/qfn_engine.py` the source ("This file is the source: edit it directly", its own header;
  docs/DIVERGENCE.md setup/tools item 2). Editing it directly is this tree's workflow; nothing was generated.
- `saguaro.py` - `qfn_parallel_slot_check` + the two config writers' calls (commit 5f1208444).
- `serve/test_batch_admit_fallback.py` - new, the plan's CPU tests (commits 8193988da, e39a53e9b).

## Tests run and their results

The plan names the unit tests: "admission failure -> fallback, finish reason never 'length' with tokens <
max_tokens". One new module, run one at a time, CPU-only, against a fake engine speaking the compiled
engine's lines (the `test_qwen4_yield` shape):

- `python -m unittest serve.test_batch_admit_fallback -v` - **10 tests, OK** (~2 s):
  - `test_a_budget_refusal_goes_on_in_the_solo_session` - the bug's own shape (`BADM 0 solo`): the answer
    completes (`[11, 12, 257]`, the re-sent GEN reads nothing again), the end is the solo leg's `stop`, every
    token counted (`generated` 3 = the first leg's included), the fallback line says which refusal;
  - `test_the_finish_is_never_length_below_max_tokens` - folded into the run above: `len(out) < max_new` and
    the finish is not `length` (the bug's shape would be `length` with 1 token);
  - `test_a_ram_refusal_still_goes_on_in_the_solo_session` - the marker that already fell back keeps working;
  - `test_a_refusal_with_another_slot_decoding_is_the_503_that_says_why` - `EngineOutOfVram` (503), the slot
    freed (no busy leak - the finally's own branch);
  - `test_an_unmarked_refusal_ends_the_request_as_before` - the scope pin (device refusals unchanged);
  - `test_the_engine_speaks_it` - the engine source pinned (the marker, the two refusal prefixes);
  - `SetupOneCardCheck` (5 tests) - the setup check refuses past the budget, passes within it / with a raised
    budget / several cards / parallel 1 / lean-or-off slots.
- `g++ -fsyntax-only -std=c++20` over `engines/qfn/src/program/generate.cpp` (the build's include paths,
  `STRATA_VERSION` defined) - **exit 0, no errors** (the change is host code; no nvcc, no GPU).
- `py_compile` over `serve/qfn_engine.py` and `saguaro.py` - clean.

Not run, per "run ONLY the test modules the plan names": the adjacent modules that read what changed were
checked by inspection instead - `serve/test_qwen4_yield.py`, `serve/test_qfn_read_beats.py` (fake engines
printing an unmarked `BADM <slot> 0`: the driver's path for those is unchanged, and
`test_an_unmarked_refusal_ends_the_request_as_before` pins it), `serve/test_slot_solo.py`,
`serve/test_qfn_batch_stats.py` (the `BADM 1` / `BQ` success paths: untouched), `tools/test_setup_qfn.py`
and `tools/test_setup_qwen4.py` (every `--parallel` case there is a hip card - skipped by the new check -,
several cards - skipped -, or `--parallel 1` / no key - skipped; the AMD `--parallel 2` test
`test_parallel_given_on_that_card_is_deliberate_and_untold` is explicitly out of the check's reach). The
manager may want them re-run; they are CPU-only.

## The investigation (the plan's questions)

**Why a 167K conversation needs more slot budget than one P40 can give at `--parallel 2`.** The two paths
back a conversation's K/V differently:

- The **solo path** runs with `--kv-resident 32768` (the setup writes `min(ctx, 32768)`): only the newest
  32,768 cells of each QSA layer stay in VRAM - a fixed window (0.39 GiB at Qwen3.8-Flash-Next's measured
  12,672 B a token; ~0.32 GiB at Qwen4-35B-A3B's 10,560 B - 10 QSA layers x 1,056 B, `--kv int8`,
  `tools/qwen4_fit.py`) - and the whole K/V sits pinned in host RAM, streamed (`SAGUARO_KV_HOST_ELASTIC`
  grows the host copies with the conversation). A 167K conversation costs the solo path that fixed window
  plus ~1.7 GiB of RAM - which is why the read itself succeeded and the first token was made.
- A **batch slot** is different: its session's arrays are sized for `--max-context` and backed elastically
  from the card's slot budget - `SAGUARO_ELASTIC_SLOTS_MIB`, default **1024 MiB a card** (shared by every
  slot on the card) - and the admission must back the WHOLE conversation before the copy
  (`slot_admit_fit` -> `slot_fit(b, upto + 1)`). 167,634 cells at Qwen4-35B-A3B's 10,560 B a token is
  ~1.7 GiB of K/V alone - over the default budget before the indexer rows and the RoPE table the budget
  also covers - and the give path (the expert cache handing its chunks to the budget, down to its
  128-slot floor, the read's loan protected) had already run inside the fit: the error is the fit's final
  word, after the give attempt, so on Paul's card the cache's given band was spent - at its floor or
  protected by the loan (his log, which I did not read, carries the KMEM / give lines that say which).
  Hence "no room for 167634 cells". `--parallel 2` is what puts the request on this path at all (at
  parallel 1 there are no slots and no admission - the solo path holds any conversation), and it doubles
  the claimants on the same per-card budget.

So the asymmetry is real and structural: the slot's VRAM backing scales with the whole conversation; the
solo path's does not. The numbers above are the plan's own (167,634 cells) against the engine's constants;
Paul's log itself (`/opt/llm/...`, read-only, outside this worktree) was not read.

**Should a batch slot stream K/V from the host like the solo session does?** That is the structural fix, and
the data is already half there: under `--serve` every batch slot pins a host copy that grows with its
conversation (`SAGUARO_KV_HOST_ELASTIC`, generate.cpp's slot-host-elastic note). What is missing is the read
path: the slot's decode window and its admission are VRAM-budget-bound (`slot_grow_or_end`: "a decoding slot
whose next window would need memory the budget does not have ends there"; the admission's fit asks the budget
for the whole conversation). Making the slot's window stream from the host copy with a resident window - the
solo session's `kv_stream` shape - would remove the budget ceiling (a slot would cost the solo path's fixed
resident window - 0.32-0.39 GiB at the two models' K/V - plus host RAM) and with it this whole failure class.
It is a deep engine change (the batch window's K/V reads, the slot sessions' kv mode, the pipelined groups'
assumptions), unverifiable without GPU runs, and beyond this task's scope: **deferred, recommended as the
follow-up** (it would also let the setup offer `--parallel N` on one card at long contexts again). Until then
the give path + this fallback + the setup's refusal are the answer.

## GPU tests for the manager (none run here)

1. **The build**: a full CUDA build of `engines/qfn` (only the host-compiler syntax check ran here).
2. **The bug's live reproduction** (P40-class, `--parallel 2`, a conversation over the card's slot headroom,
   e.g. >130K at a long context): expect the engine's `batch admission failed: ...` line, then `slot N could
   not hold the conversation (the slot budget): the solo session still holds it (BADM N 0 solo)`, then the
   driver's `[saguaro] slot N could not hold this conversation (no VRAM / no slot budget): it goes on in the
   solo session (batch-admit fallback)`, and the answer COMPLETES (no `done: 1 tokens ... (length)`).
3. **The 503 path**: two concurrent long conversations on one card so the second's admission is refused while
   the first decodes: the client gets the 503 (`EngineOutOfVram`), the refused request's slot is free after
   (no busy leak), and a retry works.
4. **The `ram` marker regression on real hardware**: a slot refused for its host copies (`no RAM is left`)
   still goes on solo (the path extended, not replaced).
5. **The setup refusal**: one-card P40 config with `--parallel 2` at a context past the card's slot headroom
   (the bug's own shape: over ~130K on Paul's card; the check refuses from ~100K at Qwen4's 10.6 KB a token
   against the 1 GiB default): the new refusal with its numbers; `--parallel 1` writes;
   `SAGUARO_ELASTIC_SLOTS_MIB` raised in the config env past the context's K/V allows it; a several-card
   split and an AMD card are unaffected.
6. **The adjacent CPU modules** listed above (not plan-named, so not run here): `serve/test_qwen4_yield`,
   `serve/test_slot_solo`, `serve/test_qfn_batch_stats`, `serve/test_qfn_read_beats`, `tools/test_setup_qfn`,
   `tools/test_setup_qwen4`.

## Open questions

1. **Host-streaming batch slots** (above): the structural fix; deferred for GPU verification.
2. **The setup check counts the budget alone, not the give path.** A card with a large expert cache could
   genuinely back `--parallel 2` at a long context (the give evicts experts as it gives - answers slow but
   run), and the check refuses it anyway. Deliberately conservative (the plan: "should not offer --parallel N
   ... where a slot cannot hold the context it allows"; the guarantee the budget alone gives is the honest
   one), with the way out in the message. Should the setup estimate the give room (Q4F.fit's cache room) and
   warn instead of refuse when the cache could cover it? That trades the promise's certainty for fewer
   refusals.
3. **Unmarked refusals still end the request** (a device sync failure in `copy_to_slot`): scoped out - a
   poisoned context fails the solo path too and the engine exits on a sticky one. If field reports show
   non-memory admission refusals ending answers, the same marker can carry them.
4. **The new-way admission** (`SAGUARO_SLOT_ADMIT`, multi-GPU splits only - `SPLIT_ENV`): its failures answer
   `BRE` -> `engine_refusal` -> the 503 (explicit, retryable - no silent truncation there), but they get no
   solo fallback either: the read went into the slot, not the main session, so continuing solo would need the
   engine's `copy_from_slot` brought back. Same class of failure on a split rig (per-card budgets, more total
   VRAM): listed, not fixed - the plan's bug is the old way, which is what a one-card P40 runs.
5. **The budget branch's message does not say whether the give path ran.** Paul's config had
   `SAGUARO_ELASTIC_SLOTS_GIVE=1` and the refusal was still the budget one (the cache at its floor / the loan
   protected); only the `qsa_dev_pin_failed` branch says "the card's expert cache gave all it can". A log
   clarity follow-up (say the cache's given/floor state in the budget branch too).
6. **This report's commit vs the plan's "never commit REPORT/PLAN files".** The task's instructions say to
   write this report and commit it; the plan's base line says never commit REPORT/PLAN files (the house habit
   shows as the "drop the task's report files" commits before merges, and the shared `.git/info/exclude` names
   this file). The instructions win here - this file is committed as asked, force-added past the exclude the
   way an earlier task's report was (commit 217dc3ae4's note: "the house way"); PLAN-batch-admit-fallback.md
   stays untracked, as it should.

## Housekeeping

- Stayed inside the worktree (relative paths only; the one absolute path is the venv's python); nothing was
  read, listed or written outside it (Paul's log at /opt/llm was NOT read - the plan's quotes are the source).
- No GPU: no CUDA/HIP test binaries, no engine run, no nvidia-smi; the engine change is syntax-checked only.
- `scratch/` holds nothing needed by the commits (the helper sanity-run was inline, nothing written).
- Commits: c8e8bd904 (engine), 070e64f95 (server), 5f1208444 (setup), 8193988da (tests + main_held),
  ebf8ed0bc (the engine's log line), e39a53e9b (the tests' kv_bytes is Qwen4's own) - each on its named
  paths, `git add` of the changed files only. This report is force-added past the shared exclude (open
  question 6).