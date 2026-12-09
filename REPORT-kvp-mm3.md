# REPORT - kvp-mm3 (Ken 12-07 RULE: memory context-wins-over-caches) for the MiniMax-M3.1 engine

Task: `./PLAN-kvp-mm3.md`. Role: coder. Base: `saguaro/dev` @ `ec20e9978`. Worktree: `saguaro-q1-kvp-mm3`, branch
`saguaro/q1-kvp-mm3`. The plan's design source: QFN's kv-priority - REPORT-kv-priority.md on `saguaro/q1-kv-priority`
(commit 4fa3018e2; the relief callback the serve loop registers, `engines/qfn/src/program/generate.cpp:7512`, and its
`set_host_relief` / `host_make_room` seam, `engines/qfn/src/core/layer.cpp:1135` and `:1656-1680`, the reactive
relief at `layer.cpp:1309` round-0-asks-then-retries) - read from this repo's git history; GLM's twin port
(`include/maya/core/kv_relief.hpp` on `saguaro/q1-kvp-glm`) is the no-switch shape this port mirrors. This change
applies the rule to src/mm3 (the MiniMax-M3.1 engine, binary `maya-mm3`).

The rule: a conversation's K/V growth takes from every evictable cache, cheapest-to-refetch first, down to its
floor, BEFORE a request is refused or an answer truncated; parked (idle) conversations give their host K/V back
first under pressure (they read from token 0, or their saved file, when they return); setup plans MUST + K/V at
the configured context x conversations, caches get the rest. MM3 has no memory-driven truncation to cover - under
pressure it refuses (the path the relief fixes), and "the context is full" (mm3_model.cu:4783) is the hard
max_ctx limit, not a cache giving way.

---

## What changed (committed)

Four named-path commits on `saguaro/q1-kvp-mm3`, no attribution lines:

| commit | what | files |
|--------|------|-------|
| `b16827d79` | step 1 - the relief hook, the elastic host K/V's pin seam, the idle conversation's give-back | `src/mm3/mm3_kv_relief.hpp` (new, 56 lines), `src/mm3/mm3_model.cu`, `src/mm3/mm3_model.hpp` |
| `c9ba2c489` | step 2 - the serve loop's relief walk | `src/mm3/mm3_main.cpp` |
| `3fac8b0c4` | docs - the CHANGELOG's 1.3.5 line + the SETTINGS.md row's give-back clause | `CHANGELOG.md`, `docs/SETTINGS.md` |
| `c1279cfaa` | the card script for the manager (force-added past the gitignore's `scratch/`, DS4's precedent) | `scratch/kvp-mm3/run.sh` |

**The bug (QFN's P40 bug in MM3's clothes):** the engine's K/V growth path under `--kv-streaming` is the elastic
host K/V - a conversation's host K/V is pinned per position step as it grows, `Impl::kvh_ensure`
(mm3_model.cu:995, reached from `ctx_ensure` :703 and `Model::ctx_fit`), each step `kvh_register`ed
(cudaHostRegister, :976). On a refused registration the step rolls back all-or-nothing (:1021-1026) and the grow
returns false with "KV streaming: X MB of pinned host memory not registered (RAM?)" - it never asks an evictable
cache to give way. That refusal ends the request (`ctx_fit` false -> `room()`'s `failed(*gp, err)`, or `admit`'s
ERR + DONE cancel, mm3_main.cpp:1863-1871) even while an idle conversation's pinned host K/V could give the bytes
back. That is the bug the rule fixes.

**The fix - QFN's seam pattern at MM3's seam:**

1. **The hook** - `src/mm3/mm3_kv_relief.hpp` (new): `mm3::set_kv_relief(KvRelief)` / `mm3::kv_relief(bytes,
   growing)`, QFN's `set_host_relief` / `host_relief` shape (generate.cpp:7512) and GLM's `kv_relief.hpp`,
   header-only host code so a CPU test can hold it. MM3's one addition: the hook carries the **growing** sequence,
   so the walk never has to guess which conversation is growing - the `state_load` edge being that
   `Model::state_load`'s `ctx_ensure(I.bound)` runs before admit marks the slot busy (mm3_main.cpp:870's
   `load_state` reads the slot back pre-admit). A build with no registration answers 0 and the pin refuses as it
   always did.
2. **The seam** - `kvh_ensure` (mm3_model.cu:995), where QFN's `host_make_room` sits: a grow the driver refuses no
   longer ends the request while a cache could give way - round 0 asks `kv_relief(want_bytes, s)` for the bytes the
   grow still wants (:1038) and retries the whole grow once with what the caches handed back (`attempt()` at
   :1033-1053, QFN's reactive relief, layer.cpp:1309). A refusal after that, or nothing given, is the refusal below
   - now with the numbers (what was wanted in MB and positions, what the caches gave, :1044-1048).
3. **The give-back** - `Impl::kvh_release_conv(s)` (mm3_model.cu:1098) + the `Model::kvh_release_conv` wrapper
   (:5841, declared mm3_model.hpp:207 the walk calls): an idle conversation's whole elastic host K/V unregistered
   run-by-run at the base each was made at (`kvh_unregister` :985, whose `madvise(MADV_DONTNEED)` returns the pages
   to the OS), the cards synced quiet first - the same quiet `kvh_trim`'s give-back waits for (:1064), now the
   invariant every give-back keeps - and the bytes freed answered (0 when the conversation has nothing pinned,
   before touching the device). The conversation reads from token 0, or its saved file, when it comes back.
4. **The walk** - `serve_multi` registers `mm3::set_kv_relief` where the model, the `seqs` and the walk are all in
   scope (mm3_main.cpp:2006-2027), cleared by a scope guard (`KvReliefScope`, :2028-2030) at the function's end
   (QFN's `HostReliefScope` shape; GLM's kv_relief scope guard). The walk: the idle conversations' pinned host K/V,
   least recently used first (`seqs[].used` ascending), never the growing sequence (the hook carries it), nor any
   running (busy) conversation. Each victim: `m.kvh_release_conv(s)` gives its whole host K/V back, its serve-side
   cache (`seqs[].state` / `.held`) cleared so it reads from token 0 - or its saved file, `slots.load`'s own - when
   it comes back; the walk logs each give-back ("KV streaming: conversation S gave X MB of pinned host K / V back
   to conversation G's grow", :2021) and stops once the asked bytes are met. "Parked first under pressure."

**What stays (and why it is not walked - the inventory, `scratch/kvp-mm3/inventory.md`):**

- **The expert RAM tier (the pinned pool) and the index cache's host tier (`ic_host`)** are each ONE pinned region
  (the pool's `cudaHostAlloc` / `reg_map` registration at mm3_model.cu:3047-3049; `ic_host` (:678) a single
  pinned allocation holding every position - one `cudaFreeHost`, :1408) with no granular give-back short of
  unpining all of it - so the relief does not walk them, and the setup sizes them (step 3) so they do not starve
  the configured K/V. This is MM3's shape, not an omission: DS4's RAM expert store is chunked
  (`ExpertStore::relieve`, walked there), MM3's pool is monolithic.
- **The expert VRAM cache** (`Layer::resv` / `res_base` / `res_ids`, mm3_model.cu:127-129) frees VRAM, not the
  contended RAM: the VRAM growth's relief is the elastic path's own chain (`ctx_take`, :765, down to a layer's
  floor), already in place and verified unchanged.
- **The OS page cache** is left as QFN's relief left it: a refused pin is exhausted PINNED RAM, which dropping clean
  file pages does not create - the file-evict path (`file_evict()`, mm3_model.cu:1581) only drops pages after they
  are read, a hint, not a forceable give-back.
- **`serve()`'s single sequence** (dispatch mm3_main.cpp:2809: `m.seqs() > 1` goes to `serve_multi`) has no idle
  conversation to take from, so only the multi-conversation loop registers the walk; `serve()`'s pin refuses with
  the numbers as before. The walk runs on the serve thread only - every `ctx_ensure` caller (admit, the decode
  steps, `state_load`'s copy, :496) is this thread - so the `seqs` it walks need no lock.

---

## Step 1 - inventory (MUST vs EVICTABLE), with file:line and today's give-back rule

`scratch/kvp-mm3/inventory.md` (untracked, scratch) - MUST vs EVICTABLE with file:line and the give-back rule. In
brief:

- **MUST (never evicted):** the dense weights / minimum working set (VRAM, no give-back); the growing
  conversation's own K/V (its host rows `kvh_backed[s]` and VRAM ring - what the rule protects; the relief never
  touches the conversation that is growing).
- **EVICTABLE, cheapest-to-refetch first:**
  1. **parked / idle conversations' host K/V** (`kvh_backed` mm3_model.cu:609, `kvh_runs` :610) - **the relief's
     first, granular, safe step**, walked: NEW `kvh_release_conv(s)` unregisters every run at its own base +
     `madvise(DONTNEED)`, `kvh_backed[s]=0`; the conversation reads from token 0 (or its saved file) when it
     returns. Floor: 0 pinned (re-read).
  2. **the expert RAM tier (the pinned pool)** - NO granular give-back today (ONE `cudaHostRegister` /
     `cudaHostAlloc` region at :3047-3049): not walked; the setup sizes it (step 3).
  3. **the index cache host tier (`ic_host`, :678)** - NO (a single allocation holding every position): not walked.
  4. **the expert VRAM cache** - `ctx_take` (:765) already gives the region's tail for the index keys' VRAM (the
     VRAM side, in place).
  5. **the OS page cache** - not forceable to 0; left as QFN left it.

The plan's "expert caches / RAM tier / parked conversations" maps onto MM3's consumers this way: "parked
conversations" is the idle conversations' host K/V (the walked step, "parked first under pressure"); "expert
caches / RAM tier" is the monolithic expert RAM tier + index cache (not walked - no granular give-back - and
setup-sized) plus the expert VRAM cache (already wired, VRAM side).

---

## Step 2 - the port (status: DONE, commits `b16827d79` + `c9ba2c489`; docs `3fac8b0c4`)

The hook, the seam and the give-back (`b16827d79`), then the serve loop's walk (`c9ba2c489`) - above. The docs
(`3fac8b0c4`): the CHANGELOG's 1.3.5 line and the `SAGUARO_MM3_KV_HOST_ELASTIC` row's give-back clause (the row
now says the pinned host K/V has a taker beyond the conversation that pins it).

**Mode scoping (where the relief is effective).** The elastic host K/V - the resource the relief gives back -
exists only under KV streaming with host rows: `kv_ring > 0` (the context's K/V streaming, not resident whole in
VRAM) + `SAGUARO_MM3_KV_HOST_ELASTIC` (on by default) + the mmap of the range succeeds (the one mmap'd range and
the per-sequence `kvh_backed` at mm3_model.cu:590-628; the `kv_ring > 0` host-rows setup at :2615-2644). Under
`--parallel`, KV streaming with per-conversation host rows needs
`SAGUARO_MM3_PAR_STREAM=1` (mm3_model.cu:2274-2285): without it the engine drops `kv_resident` and the K/V stay in
VRAM, where this relief does not reach (the VRAM growth's relief is `ctx_take`, already in place). So the walk's
home is `--parallel` + `SAGUARO_MM3_PAR_STREAM=1` + `--kv-streaming on`; everywhere else it is correctly inert
(`serve()` has one sequence; the VRAM-resident `--parallel` default has no host K/V to give).

**No new switch.** As QFN's and GLM's kv-priority carry none, the relief reads no new env: it rides the existing
`SAGUARO_MM3_KV_HOST_ELASTIC` knob and does nothing until a pin is refused, so every other path is byte-identical.
(The run script's two arms - pressured / free - stand in for DS4's on/off toggle, which MM3 has no switch to turn.)

---

## Step 3 - setup plans for MUST + K/V (status: already the rule's shape; documented, not changed)

- saguaro.py `mm3_context_limit` (:9208) returns "ram" when the configured context's pinned K/V cache does not fit
  in `ram - max(0, need - vram)`, where `need` = `MM3_MEMORY_GB` (:747, 250) - "179 GiB of weights, the experts not
  in VRAM pinned" - so `need` already carries the expert RAM tier; `mm3_recommended_context` (:9228) recommends the
  largest context that costs no speed. The setup therefore already plans MUST + K/V (the pool is part of `need`, and
  the K/V must fit in the RAM the model leaves) - "caches get the rest."
- The engine-side half of the rule (honour any configured context x conversations that fits MUST + K/V by letting
  the caches give way at runtime, so an over-sized pool no longer starves K/V into a refusal) is step 2's commits.
- QFN's step 3 was design-only too (REPORT-kv-priority step 3: "designed"; its engine-side half coded in 4fa3018e2,
  the setup-side left). MM3's setup side already multiplies against the spare, so the rule needs no setup change
  here - recorded, not invented.
- The residual the inventory records: the engine's load-time pool sizing (`ram_avail() - ram_headroom()`,
  mm3_model.cu:3011-3012) and the setup's `need` are separate figures; a pool that took more than the setup allowed shows
  up only as the runtime pin refusal the relief now answers (open question 2).

---

## Step 4 - low-memory proof plan (card script for the manager)

**`scratch/kvp-mm3/run.sh`** (commit `c1279cfaa`, force-added past the gitignore's `scratch/`, DS4's precedent -
its `kvp-ds4 step 4` - so the manager's card runner collects the tracked `scratch/*/run.sh`):
`run.sh PACK EXE [RAM_GB] [VRAM_GB] [LANES] [MAXNEW] [PROMPT_TOKENS] [TOKEN_ID] [HOG_GB] [CTX]`. One engine run per
arm (pressured, then free), the engine's own stdin/stdout protocol (no server): the engine runs `--serve --parallel
LANES --kv-streaming on` with `SAGUARO_MM3_PAR_STREAM=1` and `SAGUARO_MM3_KV_HOST_ELASTIC` on (the relief's home -
step 2's mode scoping), `SAGUARO_MM3_SLOT_DIR` a scratch folder. Phase A sets the victims (LANES-1 conversations read
a prompt each, finish, sit idle with their host K/V pinned); phase B is the pressure (`RAM_GB` caps the process in a
systemd `MemoryMax` scope, `HOG_GB` joins a RAM hog inside it, then the LANES'th conversation grows its host K/V and
the relief serves it). The driver merges the engine's stdout (READY / DONE / ERR) and stderr (the relief's give-back
and pin lines, the refusal's numbers) into the run's log. The verdict per arm: every request answered (a DONE per
rid), no refusal, no "the context is full"; the give-back / pin / refusal lines counted. Exit 0 when both arms answer
every request with no refusal; the give-back contrast (pressured > free, ideally > 0 vs 0) is the proof, and whether
the pressure was enough to make the relief fire is reported for the manager's read, not hard-failed.

For the manager to run on real cards (this worktree has no GPU and ran none):
- **Low memory, the plan's shape:** a rig where the minimum fits - 1M context (`--max-context 1048576`) + 2-4
  conversations (`LANES`), `RAM_GB` sized so the engine's pins come under pressure (`HOG_GB` to force it),
  `PROMPT_TOKENS` up to 1048576 for the whole context. Expect: the relief's give-back lines under pressure; NO
  refusal; the free arm showing the relief inert (no give-back line, every request answered - byte-identical).
- **A P40-style rig (24 GB VRAM / 31 GB RAM) at `--parallel 2`:** two long agent conversations - MM3's analog of
  QFN's P40 evidence. Expect: admission succeeds, the answer whole, the give-back line under pressure.

---

## Tests run and results

- **Build (the only compile-level verification possible here - no GPU, no GPU runs):** the full `maya-mm3` build is
  **not possible in this tree** - `third_party/ggml` is a partial checkout (only `ggml-common.h`, `LICENSE`, three
  patches, `VERSION.txt`; no `CMakeLists.txt` or `src`), and fetching it would need network and would modify
  `third_party/`. So the per-file compile plus the symbol check is the proof, as QFN's kv-priority REPORT's was:
  - `nvcc -std=c++20 -I include -I src/mm3 -I third_party/ggml -DMAYA_DS4_IQ_ONLY -gencode arch=compute_80,code=sm_80
    --threads 4 -c src/mm3/mm3_model.cu` -> object, **PASS** (the only warning is the pre-existing `mm3_os.hpp:168`
    volatile-compound-assignment note, outside this change's hunks). CUDA 13.1 dropped `compute_70`, so the check
    builds at `compute_80` / `sm_80`.
  - `g++ -std=c++20 -I include -I src/mm3 -I third_party/ggml -I /usr/local/cuda/include -DMAYA_DS4_IQ_ONLY
    src/mm3/mm3_main.cpp` -> `-fsyntax-only` and `-c` both **exit 0** (mm3_main.cpp has no device code; CMake does
    not set CUDA language for it, so the host compiler builds it).
  - **Symbol check:** `mm3_main.o`'s reference to `mm3::Model::kvh_release_conv(int)` is `U` and resolves against
    `mm3_model.o`'s `T` definition; the hook's function-local statics (`mm3::kv_relief_fn()::f`,
    `mm3::kv_relief_mu()::m`) are the one instance shared across the two TUs (the `u` / unique-global symbols merge),
    so the walk `serve_multi` registers is the instance `kvh_ensure` calls.
- **No GPU run** (per the constraints): no CUDA/HIP test binary, no engine build or run, no `nvidia-smi` load. The
  engine was compiled per-file (no device touched); the card script is for the manager.
- **No CPU test module was named by the plan for this change,** so none was run (the run brief's rule). The
  per-file compile + symbol check is the compile-level proof.
- **Syntax checks (the card script):** `bash -n scratch/kvp-mm3/run.sh` clean; the embedded `drive.py` extracted and
  `py_compile` clean (114 lines); the argument and `LANES >= 2` guards (the relief needs serve_multi's idle
  conversations, so LANES 1 is refused).

## CPU tests left to the manager (the modules that read what changed; none plan-named, none run)

The change is in the engine's serve loop / model relief (mm3_model.cu, mm3_main.cpp) and the new header-only hook
(mm3_kv_relief.hpp). The CPU unit modules that read the ground around it (all exist as CMake targets; none names this
change, none was run):

- `tests/mm3_kv_host_growth_test.cpp` (:1397) - the elastic host K/V's grow / trim rule (`mm3_kv_host_growth.hpp`,
  the rule `kvh_ensure` follows, mm3_model.cu:49,968); the header is untouched, so this is a regression check.
- `tests/mm3_slots_test.cpp` (:1391), `tests/mm3_park_test.cpp` (:1404) - the slot table and the park (a given-back
  conversation reads from its saved file); both untouched.
- `tests/mm3_serve_wire_test.cpp` (:497) - the serve loop's stdin protocol (the walk is registered in `serve_multi`);
  `tests/mm3_state_gate_test.cpp` (:532) - the state gate (`state_load`'s pre-admit `ctx_ensure` edge the hook's
  `growing` parameter answers); `tests/mm3_lane_plan_test.cpp` (:1387) - the lane plan. All untouched.
- The doc tests for `3fac8b0c4`: `tools/test_settings_doc.py` (the `SAGUARO_MM3_KV_HOST_ELASTIC` row edit - it pins
  no line's text; its checks are the server's and the installer's reads documented, the ENGINE_CHECKED list, the two
  dead switches) and the CHANGELOG-reading doc tests (the 1.3.5 line is added, none removed).

## GPU tests left to the manager

1. `scratch/kvp-mm3/run.sh` on a low-memory rig (the plan's shape): 1M context + 2-4 conversations, the relief's
   give-back lines under pressure, no refusal in the pressured arm; the free arm showing the relief inert
   (byte-identical - no give-back line, every request answered).
2. A P40-style rig at `--parallel 2` with two long agent conversations: admission succeeds, the answer whole.
3. The relief-inert byte-identity on a card: with no cap / hog (the run script's free arm) the engine behaves exactly
   as the base (the relief does nothing until a pin is refused).
4. The CPU tests above (the plan named none; the manager's call).
5. The victim-timing read on a real run (open question 3): confirm the pressured arm's idle conversations keep their
   host K/V pinned as victims, and that phase B's grow takes a free sequence rather than evicting a victim.

## Open questions

1. **The expert RAM tier and the index cache have no granular give-back.** They are each ONE pinned region (the
   pool's `cudaHostAlloc` / `reg_map` registration, mm3_model.cu:3047-3049; `ic_host`'s single pinned allocation,
   :678), so
   the relief cannot take from them short of unpining all of it - unlike DS4's chunked `ExpertStore::relieve`. If a
   configured context's K/V ever needed more than the idle conversations' host K/V can give, these would be the next
   consumers. Should a granular give-back exist (free a pool piece -> its experts read from the file), or is the
   setup's sizing (step 3) enough? With the relief in place the over-sized case is a speed penalty, not a refusal.
2. **The setup's `--parallel` formula targets the VRAM mode, not the relief's home.** `mm3_recommended_context`
   (saguaro.py:9228) plans `n * kv <= vram * MM3_PARALLEL_VRAM_SHARE` - the default `--parallel` (K/V in VRAM, where
   the relief is `ctx_take`), not the `SAGUARO_MM3_PAR_STREAM=1` host-rows mode this relief serves (step 2's mode
   scoping). `PAR_STREAM=1` is opt-in / experimental. Should the setup also plan the host-rows mode's K/V, or is the
   runtime relief enough for an opt-in mode?
3. **The card script's victim timing / sequence reuse is unverified (no GPU here).** Whether MM3's idle conversations
   keep their host K/V pinned as relief victims (rather than the slot mechanism dropping them first), and whether
   phase B's grow takes a free sequence rather than evicting a victim, cannot be confirmed without a card. If the
   slot logic drops an idle conversation before the relief needs it, the pressured arm may not fire - the manager
   tunes `LANES` / `PROMPT_TOKENS` / `RAM_GB` / `HOG_GB`, and `SAGUARO_MM3_SLOT_DIR` (set to a scratch folder) makes
   a dropped victim read back from its file.
4. **The hook has no CPU test.** `mm3_kv_relief.hpp` is header-only and designed so a CPU test can hold it, but none
   pins it (GLM's twin `kv_relief.hpp` carries none either, and the plan named no module). A small CPU module could
   pin `set_kv_relief` / `kv_relief` (set -> the walk is called with `(bytes, growing)`; cleared -> `kv_relief`
   answers 0). Left to the manager / the next test sweep.
5. **`test_repo_tidy`'s red set grows by this branch's tracked task files.** `tools/test_repo_tidy.py` flags tracked
   `REPORT-*.md` and `^scratch/`; this branch tracks `REPORT-kvp-mm3.md` (force-added, this file) and
   `scratch/kvp-mm3/run.sh` (force-added, `c1279cfaa`), so the test is red at HEAD by the disclosed house state
   (int-135d's review: "red at HEAD by the disclosed house state ... until the next merge drops them") - the merge to
   `saguaro/dev` drops them, exactly as DS4's `run.sh` and REPORT did.

## Notes on process

- Commits are named-path (`git add <files>`, never `-A`), no attribution lines (no Co-Authored-By / Claude-Session /
  Assisted-by).
- `scratch/` is not committed except `run.sh` (force-added past the gitignore's `scratch/`, DS4's precedent so the
  manager's card runner collects it); `inventory.md`, the commit-message drafts and the reference dumps
  (`ref-ds4-run.sh`, `ref-ds4-report.md`) stay untracked, as DS4's did.
- This REPORT is committed per the task instruction ("write and commit ./REPORT-kvp-mm3.md"), force-added past the
  shared `info/exclude` that names `REPORT-*.md` (and this file) - the house way; the plan's "never commit
  REPORT/PLAN files" is read as covering the PLAN and intermediate scratch reports, with the final task REPORT
  force-added (the precedence DS4's and GLM's reports recorded). The PLAN stays uncommitted.
- The docs (`3fac8b0c4`) follow GLM's precedent - the CHANGELOG's 1.3.5 line and the existing knob's row clause -
  because MM3, like GLM, carries no switch and the relief rides an existing knob (`SAGUARO_MM3_KV_HOST_ELASTIC`).
  DS4 took the lighter road (its notes: "VERSION/CHANGELOG/NOTICE untouched (the release process owns them)"); the
  divergence is recorded here, and GLM's is the closer analog for a no-switch relief.
- No GPU runs (per the constraints): no CUDA/HIP test binary, no engine, no `nvidia-smi` load - the engine was
  compiled per-file (nvcc / g++, no device touched) and the card script is for the manager. No path outside the
  worktree read, listed or written; the design sources (REPORT-kv-priority.md, 4fa3018e2; GLM's `kv_relief.hpp`)
  were read from this repo's git history.
- `serve/qfn_engine.py` untouched (the generated-file rule is moot: the MM3 engine is src/mm3, built directly, and no
  `engines/qfn` or `serve/` file changed). VERSION / NOTICE untouched (CHANGELOG touched per GLM's precedent, above).