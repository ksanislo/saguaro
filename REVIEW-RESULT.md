# REVIEW-RESULT - bl5: MiniMax-M3.1 saved conversations under --tp

**Verdict: MERGE-WITH-NITS**

Reviewed `git diff 787bbb30ae92f11b535138bbd6fdb074f922e3e4..HEAD` (branch `saguaro/q1-bl5-mm3-saves-tp`:
the `99aff3f12` merge of bl4's tip `cadf31d95`, then `65eae7056` step 1, `1796bb4e6` step 2, `81f17ff27`
step 4, `41b2b832b` the report) against `PLAN-bl5-mm3-saves-tp.md` and `REPORT-bl5-mm3-saves-tp.md`.
No correctness bugs found. The nits below are process/observation only; none blocks the merge.

## Findings

### HIGH / MEDIUM

None.

### NITs and observations

1. **NIT (process) - the REPORT file is committed although the plan says "never commit REPORT/PLAN files"**
   (`41b2b832b`). The commit message documents the deviation ("force-added past the shared info/exclude
   that names this file, the house way for the task's report and the operator's instruction"), and the
   house precedent exists in this repo's history (`99fe6d68c` committed `FIX-REPORT.md` the same way);
   the PLAN file stayed untracked as the plan requires. The claimed operator instruction cannot be
   verified from inside the worktree (the shared git dir is outside it), so this is noted, not judged.
2. **NIT (report accuracy) - "the only warnings are the two pre-existing ones" is slightly incomplete.**
   A fresh sm_75 build (below) also shows pre-existing warnings in files bl5 never touched:
   `src/mm3/mm3_kernels.cu:1061`/`:1210` (#128-D "loop is not reachable") and `src/mm3/mm3_exl3.cu:334`/
   `:519`/`:2448` (#177-D unused). The substance holds: the two named ones are the ones from the report
   (`src/mm3/mm3_os.hpp:159` #3012-D; `src/mm3/mm3_tp.cu:1333` #225-D, verified pre-existing via
   `git log -L` - it is `a3d9fb60a`'s VRAM line), and **none comes from the new code**.
3. **Observation (intended, flagged in the report) - the tp INFO line changes.** `kv_bytes_token=` and
   `kv_ram_bytes=` (printed at `src/mm3/mm3_main.cpp:384-385`) are now real figures under `--tp`
   (`src/mm3/mm3_tp.cu:996`, `:999`) where they were 0/absent before; report note 6 flags the
   monitor/panel consumers. Intended parity, nothing to fix.
4. **Observation - bare `fseeko` in the new code** (`src/mm3/mm3_tp.cu:2988`, `:3063`) mirrors the
   pre-existing pattern in `src/mm3/mm3_model.cu:5019`/`:5038`/`:5159` and `src/mm3/mm3_dspark.cu`;
   no new portability burden (report decision 10).

## Checks (each with where it was verified)

### Correctness of the tp state machinery

- **Head mapping is right and pinned.** Member m holds global KV heads `[m*mkv, (m+1)*mkv)` - the exact
  cut `upload_slice` makes of k_proj/v_proj (`src/mm3/mm3_tp.cu:920-921`); `tp_gather_row` /
  `tp_scatter_row` (`src/mm3/mm3_state_gate.hpp:79-86`) concatenate the members' shards in member
  order, which is the file's full-row head order. The unit test
  (`tests/mm3_state_gate_test.cpp:68-97`) checks head h lands in member h/mkv at local head h%mkv and
  that scatter-then-gather is the identity, over t in {1,2,4}, mkv in {1,4}, cb in {8,128,256}.
- **The file layout is byte-for-byte Model's.** Per layer: K codes, K scales, V codes, V scales (full
  rows of all n_kv heads), then the index keys (`src/mm3/mm3_tp.cu:2990-3029` vs
  `src/mm3/mm3_model.cu:5041-5096`); zero-sized scale arrays are skipped on both sides (the `ksb1 &&` /
  `vsb1 &&` guards match Model's `ksb &&` / `vsb &&`). The chunked gather/scatter goes through the same
  host functions in both directions (`rows_io_tp`, `src/mm3/mm3_tp.cu:2933-2989`).
- **Index keys: replicated, as the report claims.** `icr` appears nowhere in `src/mm3/mm3_tp.cu` (the
  tp ic is a plain whole cache: `dalloc(dv, S.ic, o.max_ctx * g.ix_dim)`, `:948`, no tier bounds);
  saved from the group's first member (`pl.ic = l.sl[0].ic`, `pl.ic_dev = M[gr.mem[0]].id`,
  `:2925-2926`) and uploaded to every member on restore (`:3066-3071`).
- **The ring refill mirrors Model's** (`src/mm3/mm3_tp.cu:3076-3105` vs `src/mm3/mm3_model.cu:5178-5199`):
  tags -1 outside the last R positions, `tag[r+i] = a+i`, H2D into the device tag array (allocated at
  `:952-955`); host copy and VRAM ring share the position-major `[pos][mkv][cb]` carve
  (`k::kv_carve`, `src/mm3/mm3_kernels.cuh:51-65`, host rows = `o.max_ctx * mkv` at `:975-985`), so
  the shard row strides (`pl.mkv * cb`) are consistent across host copy, VRAM ring and file.
- **The dspark section rides the unchanged bl4 Draft API** with the same calls Model makes
  (`src/mm3/mm3_tp.cu:3108-3125` vs `src/mm3/mm3_model.cu:5202-5220`): append on save, 40-byte header
  read + `dspark_header_ok` + layers/kv geometry check on load, else `reset()`.
- **`state_id` is byte-identical in format** to Model's (`src/mm3/mm3_tp.cu:3128-3132` vs
  `src/mm3/mm3_model.cu:5009-5011`) - same fields, same order - so a `--tp` folder's identity matches a
  layer-split run's for the same pack and kv formats, which is what cross-restore checks.
- **Park image == file layout**: `park_bytes` (`:3165-3173`) == what `park_begin` stages per layer
  (`:3196-3201`: `n*(kcb+ksb+vcb+vsb) + n*icb`, then the draft section) == what `park_capture` writes
  (four arrays in the same order, then ic, `:3281-3352`); the caller leases exactly
  `park_bytes + meta` (`src/mm3/mm3_main.cpp:707-715`). `StateRows` values match Model's `state_rows()`
  (`src/mm3/mm3_model.cu:576-580`).
- **The `n_kv % tp` guard covers every group**: groups are {0}-lone + tp-groups or all tp-groups
  (`src/mm3/mm3_tp.cu:631-645`), so sizes are 1 or tp, and `n_kv % tp == 0` implies `n_kv % t == 0`
  for every group; the guard is at all four entry points (`:2991`, `:3034`, `:3166`, `:3176`) as the
  report claims. The lone-first-group case degenerates to the identity at t=1 (gather/scatter of one
  whole shard), which the unit test covers (t=1).
- **Scratch sizing is sound**: `kv_scratch` = 2 chunks x max full row (`:3003-3006`), `park_scratch` =
  t x chunk x per-head row bytes, resized only upward (`:3299-3300`); `tag_scratch`/`ic_scratch` grown
  once, as Model's are.

### Behaviour with the feature OFF is unchanged

- Every forwarder is an `if (tpe)` at the very top of the Model method, before the `state_ok()` /
  `max_ctx` checks (`src/mm3/mm3_model.cu:5042-5044`, `:5107-5109`, `:5233`, `:5241`, `:5343`, `:5474`,
  `:5488-5491`, `:5005-5007`); with `tpe == nullptr` every one of them falls through to the pre-bl5
  code path untouched. `tpe` is constructed only when `o.tp > 0` and the run is not `--parallel`, a GGUF
  pack, `--ablate`, or Windows - each of those falls back to the layer split at load
  (`src/mm3/mm3_model.cu:4905-4913`, `:4915-4928`, `:4931-4948`, `:4949-4958`), and a failed tp load
  deletes it (`:4961-4967`). So `--tp` + `--parallel` (the multi path, `src/mm3/mm3_main.cpp:1331-1336`)
  never sees a TpEngine, as the report claims (decision 9).
- `state_ok_rule()` / `state_refusal_note()` (`src/mm3/mm3_state_gate.hpp:37`, `:41`) return exactly
  what the old two-argument rule returned for the non-tp, non-drafter case (true / ""), and
  `Model::state_ok()`'s non-tp branch is unchanged (`src/mm3/mm3_model.cu:4999`). The only callers are
  `mm3_model.cu:4999`/`:5002` and the test (grepped).
- The new `st.kv_host_bytes` / `st.kv_pos_bytes` assignments are in the tp load only
  (`src/mm3/mm3_tp.cu:996`, `:999`); the layer-split load keeps its own (`src/mm3/mm3_model.cu:3122`,
  unchanged), and the formula matches it (`k::kv_bytes(kf, vf, n_kv) * n_layers`).

### Locks, threads, stdout

- The new code takes **no mutex** (grepped the diff: no `mutex`/`lock_guard`/`unique_lock`); the only
  synchronisation is the `live` atomic claim with acquire/release, the same pattern as Model's ParkJob
  (`src/mm3/mm3_tp.cu:3121` comment, `:3245` set-last, `:3418-3420` cleared-last) - no nested acquire
  of a non-reentrant lock anywhere.
- **One capture at a time**: `ParkQueue::run1` is a single worker thread that pops one job, runs its
  copy, and only then pops the next (`src/mm3/mm3_park.hpp:318-338`), so the shared `park_scratch`
  (report decision 5) is safe; the serve thread's inline saves use `kv_scratch`/`ic_scratch`/
  `tag_scratch`, which the park path never touches (the park copies ic straight into the image,
  `src/mm3/mm3_tp.cu:3344`).
- **The shared-cache race is closed by the serve thread's ordering, as in the layer split**: tp runs one
  conversation, and the next request's cache writes happen only after `slots.await_cache(0)`
  (`src/mm3/mm3_main.cpp:943`), which waits for *every* queued or running copy of cache 0
  (`wait_cache_copy` -> `!any(cache, true, true)`, `src/mm3/mm3_park.hpp:257-260`) - and `park_capture`
  returns only after every copy it queued completed (done-event sync, `src/mm3/mm3_tp.cu:3377-3387`).
  The gate events are recorded on each member's compute stream at `park_begin`
  (`src/mm3/mm3_tp.cu:3233-3243`) and host-synced before any row is read (`:3271-3280`), covering the
  parked conversation's own forwards; the dspark runs copy on the head member's job stream behind the
  same waited gate (`:3354-3380`).
- `~Impl` frees every park job's stream/events on the right device, after syncing them
  (`src/mm3/mm3_tp.cu:381-398`), bounded by `pj.park_s.size()` checks.
- **No stdout from the new code** (grepped): the NOTE lines still come from the serve thread only, so
  no interleaving is introduced; the park NOTEs (`src/mm3/mm3_main.cpp:727-731`, `:744-750`) are
  unchanged.

### Generated file

- `serve/qfn_engine.py` and `tools/saguaro/extract_qfn_engine.py` are **not** in the diff
  (`git diff --name-only` grepped: no match). Nothing generated was touched by hand.

### Tests really exercise the change

- `tests/mm3_state_gate_test.cpp` covers the rule (now always true), the empty note, the byte sizes,
  the tp head-order mapping (identity + per-head placement, the sweep above), and the bl4 dspark header
  round-trip/validation. The mapping functions are the one rule both tp directions share, so the test
  pins the cross-restore contract; the full save/load round-trip needs cards and is in the manager's
  batch (below), exactly as the plan divides it.
- `mm3_slots_test` is unchanged and green (the plan asked it to stay green).

### No paths outside the repo, no secrets

- Grepped the diff's added lines: the only absolute paths are in `REPORT-bl5-mm3-saves-tp.md`'s prose
  (the build tree's location, the host's convention); no code path, no key, no token.

## Gates re-run here (CPU-only, one at a time, build tree under `scratch/`)

- `cmake -S . -B scratch/build -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON` - clean (log `scratch/cmake-configure.log`).
- `nice -n 19 cmake --build scratch/build --target mm3_state_gate_test mm3_slots_test -j 24` - clean;
  `nice -n 19 cmake --build scratch/build --target maya-mm3 -j 24` - clean, links
  (`scratch/build-tests.log`, `scratch/build-mm3.log`); warnings only the pre-existing ones (NIT 2).
- `nice -n 19 ctest --test-dir scratch/build -R "mm3_state_gate|mm3_slots" --output-on-failure` -
  **2/2 passed** (#21 `mm3_state_gate_test`, #80 `mm3_slots_test`), the same test ids the report saw.
- `python3 tools/check_hip_compat.py` - **rc 0** ("every CUDA name and header the HIP build compiles has
  a mapping, no inline PTX, and no void* arithmetic"; the tool's SyntaxWarning line is pre-existing
  noise, `scratch/hip-compat.log`).
- `serve/test_new_engines_ui.py` still cannot be imported here (no jinja2 - the report's environment
  gap); its two `mm3_main.cpp` pins were verified by grep instead: the `::mm3::env("MM3_SLOT_DIR")`
  count is 2 (`src/mm3/mm3_main.cpp:831`, `:1331`) and the M2 comment string is intact
  (`serve/test_new_engines_ui.py:1022-1023`).
- No GPU was touched: no engine run, no CUDA binary executed, no `nvidia-smi`.

## Card work left to the manager (unchanged from the report's list)

The plan's CARD BATCH, verbatim from the report: mangonel 4xT4 MiniMax `--tp 2` - save at 20K, restart,
restore -> greedy equal; a `--tp` file restored without `--tp` and the reverse; a park/unpark under
`--tp` (resident and streamed layouts); the 100K save's exit time under the server's 50 s quit; bl4's
card batch riding with it (the dspark section under `--tp`, and the no-drafter window reset); plus the
two worth-one-line checks: `--tp` + `--parallel`'s load-time fallback INFO, and the tp INFO line's now
nonzero `kv_bytes_token`/`kv_ram_bytes` with the park pool sized off them. Also unexercised here: the
lone-first-group case (odd `ng`), and `n_kv % tp` for the actual pack (the guard refuses a bad split at
save/restore/park time either way).