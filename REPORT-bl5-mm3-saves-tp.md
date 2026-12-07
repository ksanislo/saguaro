# REPORT - bl5: MiniMax-M3.1 saved conversations under --tp (tensor parallel)

Plan: `PLAN-bl5-mm3-saves-tp.md` (source: REPORT-a2.md MiniMax item 2 - `--tp` is the setup default on 3+ EXL3 GPUs).
Branch: `saguaro/q1-bl5-mm3-saves-tp`. The plan's base is "saguaro/dev with bl4 merged" - bl4 had not landed on dev
when the branch was cut, so bl4's tip (`cadf31d95`) was merged in first as `99aff3f12`; bl5's steps stand on bl4's
`Draft::state_save / state_load` unchanged. Not committed, per the plan's rules.

## What changed

Under `--tp` the MiniMax-M3.1 engine is a TpEngine whose caches live per member: each member holds a contiguous cut
of the KV heads, `mkv = n_kv / tp` (`upload_slice(dv, "k_proj"/"v_proj", j*mkv*hd, (j+1)*mkv*hd)`, `mm3_tp.cu:920-921`),
while the index-key cache `ic` is replicated whole - `max_ctx * ix_dim` per member (`:948`); only the indexer's
compute weights are sliced (`mix`, `:924-925`), the stored keys are not. TpEngine now writes and reads the SAME
`.bin` the layer-split Model writes - per layer, per position, K codes, K scales, V codes, V scales, each a full row
of all `n_kv` heads, then the index keys - by gathering each member's head shard into the full row: streamed rows
(`kvh.ring > 0`) come from the pinned host copy with no device work and the VRAM ring is refilled and retagged;
resident rows ride chunked async D2H per member (`kStateChunk` = 4096 positions). Restore scatters back through the
same mapping, so a file written under `--tp` restores on a layer-split start and the reverse. Index keys are saved
from the group's first member and uploaded to every member. The dspark section (bl4) rides the unchanged Draft API -
TpEngine's `draftm` is the same `Draft` class on the head member. `state_ok_rule()` now returns true for every
engine and the refusal note is empty; `Model` forwards every state/park call to `tpe` when `tpe != nullptr`,
replacing the `if (tpe) return false` lines, so `serve()`'s two folder opens (`mm3_main.cpp:831-836` and the
multi path `:1331-1336`) work unchanged. `--tp` combined with `--parallel`, a GGUF pack, `--ablate` or Windows
falls back to the layer split at load (`tpe == nullptr` there), so the multi path is unaffected. The docs say so.

### Commits (one per plan step)

| step | commit | what |
|---|---|---|
| base | `99aff3f12` | merge of `saguaro/q1-bl4-mm3-saves-dspark` (`cadf31d95`): the `.bin`'s trailing dspark section, `Draft`'s state API, the rule dropping the drafter term - the branch was cut before bl4 landed, clean merge |
| 1 | `65eae7056` | TpEngine's state machinery (4 files, +686/-0): `TpStatePlan`/`state_plan`, `rows_io_tp` (gather/scatter through the head mapping), `state_save`/`state_load`/`state_id`, the park pipeline (`kParkJobs` 4, `ParkJob`, `park_bytes`/`park_begin`/`park_capture`/`park_write`/`park_end`), the four scratch buffers, `~Impl`'s park cleanup, `st.kv_host_bytes`/`kv_pos_bytes` set on load; the head-order mapping as host functions in `mm3_state_gate.hpp` (`tp_shard_bytes`, `tp_shard_at`, `tp_gather_row`, `tp_scatter_row`) + the unit test; `g.n_kv % tp` refused at all four entry points |
| 2 | `1796bb4e6` | Model's forwarding (4 files, +54/-36): `state_ok`/`state_refusal`/`state_id`/`state_save`/`state_load`/`park_bytes`/`park_begin`/`park_capture`/`park_write`/`park_end` forward to `tpe` first; `state_ok_rule()` -> true, `state_refusal_note()` -> ""; header + doc comments; the test's rule checks updated. `mm3_main.cpp` needs no change (both folder opens ask `m.state_ok()`) |
| 3 | - | no-op: saguaro.py never printed "--tp means no saves" - `set_up_mm3` (`:9571+`) writes no `SAGUARO_MM3_SLOT_DIR` and the greps the plan names ("tensor-parallel", "no saves") find nothing; noted in `81f17ff27`'s message |
| 4 | `81f17ff27` | docs (3 files, +7/-4): SETTINGS.md's `SAGUARO_MM3_SLOT_DIR` row (the "refused with a note under `--tp`" clause dropped, the bl5 sentence added), DIVERGENCE.md item 6 (Where names `src/mm3/mm3_tp.cu`; the switch sentence), FEATURES.md's saves column (the tp clause + `1796bb4e6`). bl4's step 4 touched the same three docs and no CHANGELOG - followed; `docs/release-notes-1.2.8.md` left alone as history |

### Files

- `src/mm3/mm3_state_gate.hpp`: `tp_shard_bytes(mkv, cb)` / `tp_shard_at(m, mkv, cb)` (member m's shard of a full
  row: head `h` lives in member `h/mkv` at local head `h%mkv`) / `tp_gather_row` / `tp_scatter_row` (host, chunked);
  `state_ok_rule()` -> true; `state_refusal_note()` -> "".
- `src/mm3/mm3_tp.hpp`: the eight method declarations.
- `src/mm3/mm3_tp.cu` (+607): `kStateChunk` 4096, `ic_scratch`/`tag_scratch`/`kv_scratch`/`park_scratch`,
  `struct TpStatePlan`, `state_plan(li)`, `rows_io_tp(...)`, `state_save`, `state_load(…, int n_file = 0)`,
  `state_id`, `kParkJobs` 4, `struct ParkJob`, `park_jobs`, `park_bytes`, `park_begin`, `park_capture`,
  `park_write`, `park_end`; `~Impl` destroys every park job's stream/gate/done events; load sets
  `st.kv_host_bytes`/`st.kv_pos_bytes`; the `TpEngine::*` forwarders at the end of the file.
- `src/mm3/mm3_model.cu`: the ten forwarders (each at the very top, before the `state_ok()`/`p->o.max_ctx` checks -
  under `tpe` the layer-split `p` is never loaded, `p->L` empty); `state_ok()` ->
  `(tpe != nullptr || !p->L.empty()) && mm3::state_ok_rule()`.
- `src/mm3/mm3_model.hpp`: the state doc block updated.
- `tests/mm3_state_gate_test.cpp`: the head-order mapping test (member `h/mkv`, local head `h%mkv`;
  scatter-then-gather is the identity; `t` in {1,2,4}, `mkv` in {1,4}, `cb` in {8,128,256}) + the rule checks.
- `docs/SETTINGS.md`, `docs/DIVERGENCE.md`, `docs/FEATURES.md`: the step-4 wording above.

## Decisions and deviations

1. The plan's base ("saguaro/dev with bl4 merged") did not exist - bl4 was still a branch. Merged bl4's tip in as
   `99aff3f12` before any bl5 work; the merge is clean (bl4 touches the dspark files + the rule's drafter term,
   bl5 the tp/model/gate files).
2. The plan asked to check whether `ic` is split or replicated: replicated (`:948`, whole `ix_dim` per member; only
   the compute weights are sliced, `:924-925`). Saved from the group's first member, uploaded to every member.
3. The head mapping is the contiguous cut `upload_slice` makes (`:920-921`): member m holds global KV heads
   `[m*mkv, (m+1)*mkv)`. Written as host functions in `mm3_state_gate.hpp` with the unit test, exactly as the plan
   asked, so a `--tp` file restores without `--tp` and the reverse (the file holds full rows either way).
4. The first group may be a lone member (`(ng-1) % tp == 0`, e.g. 3 GPUs at tp 2 -> {0},{1,2}): the mapping
   degenerates to the identity at t=1 and is handled. `g.n_kv % tp != 0` is refused at all four entry points - such
   a split could not hold every head anyway (`upload_slice`'s cut would drop heads; a pre-existing hole the guard
   surfaces instead of papering over).
5. `park_capture` carries its own `park_scratch`, separate from the serve thread's `kv_scratch`/`ic_scratch`/
   `tag_scratch` - the serve thread's inline saves run beside parks. ParkQueue's `run1` serializes captures among
   themselves, so one capture is in flight and one scratch suffices.
6. Resident park copies are chunked async D2H (per member, on the job's park stream, per-chunk sync then gather)
   because the pool's arena is plain host memory, not CUDA-mapped - Model's single big async copy per array does
   not exist here. Gather/scatter go through the same host mapping functions as the save/load path.
7. The tp load now sets `st.kv_host_bytes` (and `kv_pos_bytes`, for the INFO line): `park_setup` sizes the pinned
   pool at `kv_host_bytes/4` clamped [512 MiB, 32 GiB] (`mm3_main.cpp`); without them a tp run would clamp to the
   floor and large parks would go inline.
8. The forwarders sit before the `state_ok()`/`max_ctx` checks - under `tpe` the layer-split `p` is never loaded
   (`p->g`/`p->o` default), so a check through `p` would refuse every tp save.
9. `mm3_main.cpp` untouched: the plan's step 2 asked to check the `--parallel` path - `--tp` + `--parallel` falls
   back to the layer split at load, so the multi path never sees a TpEngine; both folder opens ask `m.state_ok()`,
   which is now true. The two strings `serve/test_new_engines_ui.py:1022-1023` pins (the `MM3_SLOT_DIR` env count
   of 2 and the slot-dir comment) verified intact by grep.
10. No `std::fseeko` - nvcc has none; the file's own bare `fseeko(f, (off_t)…)` pattern is mirrored (the compile
    caught it; `mm3_model.cu` does the same).

## Built and run (host only - no GPU was touched)

mangonel, `nice -n 19` throughout; the build tree is `/data/llm/build-bl5-mm3-saves-tp` (the host's convention,
outside the worktree), logs in `scratch/`.

- Configure: `cmake -S . -B /data/llm/build-bl5-mm3-saves-tp -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 -DMAYA_BUILD_TESTS=ON` - `MAYA_ENABLE_CUDA` and `MAYA_BUILD_TESTS` both default OFF, and `nvcc` is not on PATH (the 13.1 toolkit path given); ggml found at 0.24.0.
- Build: `nice -n 19 cmake --build /data/llm/build-bl5-mm3-saves-tp --target maya-mm3 mm3_state_gate_test mm3_slots_test -j 24` - links clean. The only warnings are the two pre-existing ones (`mm3_os.hpp(159)` #3012-D; `mm3_tp.cu(1333)` #225-D, from `a3d9fb60a`'s VRAM lines - verified with `git log -L`), none from the new code.
- `nice -n 19 ctest --test-dir /data/llm/build-bl5-mm3-saves-tp -R "mm3_state_gate|mm3_slots" --output-on-failure` -> 2/2 passed (`mm3_state_gate_test` #21, `mm3_slots_test` #80), 0.07 s.
- `python3 tools/check_hip_compat.py` -> rc 0: "every CUDA name and header the HIP build compiles has a mapping, no inline PTX, and no void* arithmetic" (the tool's own SyntaxWarning line is pre-existing noise, rc unaffected).
- `serve/test_new_engines_ui.py` cannot be imported on this host (`ModuleNotFoundError: jinja2`) - a pre-existing environment gap unrelated to this work; its `mm3_main.cpp` pins verified by grep instead (decision 9).
- No engine run, no card, nothing outside the worktree but the build tree; no attribution lines.

## Card work left for the manager (the plan's CARD BATCH, with bl4)

The plan's batch verbatim: mangonel 4xT4 MiniMax `--tp 2` (EXL3 pack if present, else the setup's `--tp` config):
save at 20K, restart, restore -> greedy equal; a `--tp` file restored without `--tp` and the reverse; a park/unpark
under `--tp`. Exit time of a 100K save under the server's 50 s quit (note it for the exit-budget work).

- bl4's card batch was to run with bl5's (bl4's report's card section, in the bl4 worktree) - the dspark section
  under `--tp` rides with it: a `--tp` file with a drafter restored on a `--tp` start with the same drafter, and
  the no-drafter file's window-reset path.
- Worth one card line while the engine is up: `--tp` + `--parallel` (falls back to the layer split at load -
  confirm the INFO says so and saves work through the split), and the tp INFO line's `kv_ram_bytes`/`kv_pos_bytes`
  now nonzero (decision 7) with the park pool sized off them.
- Park under `--tp`, both layouts: resident (`--kv-resident` off, the ring refills + retags on restore) and
  streamed (the pinned host copy, no device work); `SAGUARO_MM3_PARK_MB` pool sizing against the new
  `kv_host_bytes`.

## Notes and open questions

1. The 100K exit time under `--tp` is unmeasured - the card batch's number. The QUIT path saves inline when the
   pool is exhausted; the tp gather rides the bus chunk by chunk for resident rows (4096-position chunks, per
   member), while streamed rows ride pinned RAM. Note it for the exit-budget work as the plan says.
2. `n_kv % tp` for the actual MiniMax-M3.1 pack is unverified here (no pack on this host) - the guard refuses a
   non-divisible tp at save/restore/park time; 4xT4 at tp 2 divides if n_kv is even (expected 8, from the plan's
   `mkv = g.n_kv / t` anchors).
3. The lone-first-group case (odd `ng`) never occurs on 4xT4 at tp 2 - the mapping handles it, unexercised on a
   card.
4. Cross-restoring a `--tp` file carrying a dspark section onto a layer-split start (and the reverse) depends on
   the same pack geometry - unchanged from bl4's design, card check owed.
5. The ring refill on restore assumes the current run's ring size; rows are position-ordered (`pos % ring`) so any
   `--kv-resident` size restores - by design (bl4), unverified on a card.
6. The tp INFO line's `kv_ram_bytes` was 0/absent before bl5 and is now a real figure - the monitor/panel
   consumers see a change; intended parity, noted for the serve side.
7. The CHANGELOG line owed at merge (house practice; bl4's step 4 set the precedent of no CHANGELOG in the step
   itself).