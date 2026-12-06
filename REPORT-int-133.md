# REPORT-int-133 — Saguaro 1.3.3 integration, branch `saguaro/q1-int-133`

Role: coder. Host: CPU-only worktree `/data/llm/saguaro-q1-int-133` (no GPU; nothing that
touches a card was run). Date: 2026-12-05. Status: the safely-carriable plan steps are
committed; the card-dependent and large-new-feature steps are documented below for the
manager with their analysis. The branch has no upstream configured; pushing is left to the
manager (see "Left to the manager").

## What this branch is

`PLAN-int-133.md` continues the 1.3.3 integration. The prior session's work lives on
`saguaro/int-133` (head `ca009c6a3`, in the separate worktree `/data/llm/saguaro-int-133`,
off limits here). This branch starts at `e51502227` — the tip of `saguaro/dev`, now
1.3.4-dev (release/1.3.3 was cut at `830313998`) — and carries that work forward onto dev:
the int-133 branch is merged in, then `saguaro/q1-pa10-read-beats`, then the two review
items the plan leaves open that could be done safely on a CPU host.

## Committed (first-parent, on top of `e51502227`)

| commit | what |
|---|---|
| `cf4a397e9` | Merge `saguaro/int-133` (`ca009c6a3`) — the whole prior-session integration (p1-shared-restore, parity-saves-exit, parity-session-cap, q1-p3-equal-chunks-all, up1-glm-server, up1-engines, pk1-pascal-q8-one-copy, mac-f5-diskread, and the review fix commits) onto dev 1.3.4. 66 files. |
| `b30ed8835` | Merge `saguaro/q1-pa10-read-beats` (`7e19c6d78`) — the shared live read-progress beat (`include/maya/program/read_beat.hpp`) the six non-QFN engines print and `serve/server.py` parses, so the web graph shows a long read live for GLM/DS4/MM3/Hy4/IK2/Ling as it already does for QFN. |
| `981b4f8dc` | review-133 MAJOR (d), Ken's ruling part 1: the save-folder cap defaults to **auto** (the disk decides) on GLM/DS4/Hy4/MM3/IK2 instead of a fixed GB number; docs rows updated. |
| `ed5a3b062` | review-133 MAJOR (e) part 1: a read-ahead **byte cap** on `Restores` (`include/maya/program/restore.hpp`) + a `restore_test` case. |

### Merge conflict resolutions (cf4a397e9, b30ed8835)

All conflicts were "kept both" or a documented side-choice; the notable ones:

- `CMakeLists.txt`: dev's `ds4_ep_test` kept beside int-133's `restore_test` /
  `exit_save_test` / `session_cap_test` / `prompt_chunks_test`; the duplicate
  `find_package(Threads REQUIRED)` dropped.
- `docs/FEATURES.md`: dev's folded 8-column "QFN (+ Qwen4)" matrix kept; int-133's
  equal-chunks row remapped into it.
- `docs/SETTINGS.md`: dev's `SAGUARO_UPDATE_REEXEC` row kept at the update section;
  int-133's variant dropped (dev already carries a second row near `SAGUARO_SUPERVISOR` —
  a pre-existing duplicate, out of scope).
- `tools/test_setup_ik2.py`: dev's per-card-pair shape kept plus int-133's
  `SAGUARO_IK2_SLOT_DIR` → `("var","models","Inkling-2-Mini","slots")` assertion.
- `engines/qfn/serve/server.py`: dev's deletion kept. On this dev `serve/qfn_engine.py` **is**
  the source — `tools/saguaro/extract_qfn_engine.py` and `engines/qfn/serve/` were removed by
  `e8fe38481` (a9-deletions-2), confirmed by `docs/DIVERGENCE.md:630`. The plan's standing
  "never edit serve/qfn_engine.py by hand; regenerate it" rule is stale for this tree.
  int-133's only change there (the `"stray"` session_event_text reason) already arrived via
  the auto-merged `serve/qfn_engine.py`.
- pa10 (`b30ed8835`): `src/hy4/hy4_main.cpp` (the `read_beat.hpp` include beside
  exit_save/session_cap; the `ReadBeat read_beat;` declaration beside PF1's `even_chunk` `W`),
  `src/ik2/ik2_main.cu` and `src/ling/ling_main.cu` (the include beside exit_save/session_cap).

## Verification (CPU only — nothing here ran a card)

Merged tree (both merges), one module at a time, all rc 0:

- `session_dir_test` 174 checks; `restore_test` ok (4 engines); `exit_save_test` ok;
  `session_cap_test` 97/97; `prompt_chunks_test` ok; `glm_verify_commit_test` 6 cases;
  `glm_memory_test` ok; `ds4_cpu_prepare_rows_test` + stub ok; `ling_unit_test` ALL;
  `hy4_tp_summer_test` PASS; `ds4_pool_test` all passed; `mm3_state_gate_test` ok;
  `ik2_tier_test` ok; `hy4_conv_test` ok; `ds4_serve_wire_test` ALL; `mm3_serve_wire_test`
  ALL; `hy4_plan/populate/ring/pstream/snap` ok.
- pa10: `read_beat_test` OK; `serve.test_read_rate_beats` 17, `test_read_rate` 35,
  `test_read_rate_per_second` 6, `test_read_rate_replay` 4, `test_read_rate_true` 18 — all OK
  at the branch's own counts. `py_compile` clean on `serve/server.py`, `serve/qfn_engine.py`,
  `saguaro.py`.
- **serve suite**: all 92 `serve/test_*.py` modules, one process each,
  `TMPDIR=$PWD/scratch/tmp` → **92/92 rc 0** (log `scratch/serve-suite.log`). The two commits
  after that run (`981b4f8dc`, `ed5a3b062`) touch no `.py` file (only C++/CUDA/headers/docs/
  tests), so the result holds at HEAD.

After the two fix commits:

- `981b4f8dc` (auto defaults): `g++ -fsyntax-only` clean on `generate.cpp`, `ds4_main.cpp`,
  `hy4_main.cpp`, `mm3_main.cpp`; `nvcc -arch=sm_75 -c` clean (build only) on `ik2_main.cu`.
- `ed5a3b062` (byte cap): `restore_test` **ok (4 engines)** including the new
  `test_read_ahead_cap`, built `-Wall -Wextra` clean; `g++ -fsyntax-only` clean on the three
  C++ engines that use `Restores` (`generate.cpp`, `ds4_main.cpp`, `mm3_main.cpp`);
  `nvcc -arch=sm_75 -c` clean (build only) on `ik2_main.cu`. Ling does not use the changed
  `Restores` API.

Known pre-existing, not caused by these merges: `tests/hy4_elastic_test.cpp:116` trips
`-Werror=sign-compare` (uint64_t vs int64_t); it passes without `-Werror` and the file is
identical on both sides of the merges.

## The two fixes in detail

### MAJOR (d) — slot cap defaults to auto (`981b4f8dc`)

Ken's ruling (PLAN-int-133.md:94): every engine's save-folder cap defaults to AUTO — the
folder's current use plus the disk's free space less the 16 GB keep-free floor (`session_cap`
`plan_room`) — not a fixed GB number that ignores the disk. An explicit number still caps;
`0` is off.

Changed the `cap_setting(...)` default argument from the fixed number to `0` (auto) on:
GLM `SAGUARO_GLM_SLOT_GB` (16→auto, `generate.cpp`), DS4 `SAGUARO_DS4_SLOT_GB` (16→auto),
Hy4 `HY4_SLOT_GB` (64→auto), MM3 `SAGUARO_MM3_SLOT_GB` (64→auto), IK2
`SAGUARO_IK2_SLOT_GB` (64→auto). `cap_setting()` itself is unchanged (unset → `def_gib>0 ?
def_gib*GiB : 0`), so the engines now take the disk-decides path; `session_cap_test` still
pins the function's own behaviour. Docs rows updated: `docs/SETTINGS.md` (GLM + DS4) and
`docs/HY4-FLASH.md`.

**Ling left alone on purpose**: its restore-dir cap (`ling_model.cu` `restore_dir_cap_bytes`)
is snapshot-size-scaled (`max(2 GiB, 4 snapshots)`), not a fixed disk-ignoring number, and is
a different knob (`--restore-dir-max-mb`).

The setup (`saguaro.py`) writes `*_SLOT_DIR` and QFN's `--session-dir-gib auto` but never a
fixed `*_SLOT_GB`, so there was nothing fixed to change on the setup side.

### MAJOR (e) part 1 — read-ahead byte cap (`ed5a3b062`)

review-133 MAJOR (e): the p1 read-ahead bytes (`Restores`' `fetched_` map) were unbounded and
not counted against a RAM budget. Added a byte cap to `Restores`:

- `set_cap(bytes)` / `cap()` / `held()`. Cap `0` (the default) = no cap: every engine and
  every existing path behaves exactly as before (`want` posts, `Deferred::release` releases on
  `!in_flight`, `cap_blocked_` stays empty, `read_ahead`/`repost_blocked` never reached).
- Past the cap (landed `fetched_` bytes + the reads in flight's files, best-effort via the new
  `Pool::live_paths()` + `file_size`), `want` posts no new read: the path is marked
  cap-blocked and the request still waits. When room frees — a landed read taken (`take`), a
  slot gone (`forget`), or a failed read — `repost_blocked` posts the refused reads again, so
  they are serialized, not dropped. `take`'s own synchronous read (a request's bytes it needs
  now) is not read-ahead and is never capped.
- `Deferred::release` now also holds an item whose read the cap refused, so a cap-blocked
  request is not released into a re-want spin.
- `tests/restore_test.cpp` `test_read_ahead_cap` (every engine): past a two-file cap the third
  want is refused; the landed read-ahead sits at the cap not past it; a cap-blocked request
  stays set aside through `Deferred::release`; taking a landed one frees room and reposts the
  refused read, which then lands and is released.

**Not yet wired into the engines**: the cap defaults to 0, so no engine calls `set_cap` yet.
Wiring each engine's `Restores` to its RAM budget (and counting the read-ahead against it) is
the remaining half of "not counted against GLM/DS4/MM3 RAM budgets" — it needs each engine's
budget figure and a card smoke, so it is left to the manager (see "Left to the manager").

## Left to the manager (card-dependent, large-new-feature, or host-bound)

These are the plan's open items that could not be safely carried on a CPU-only host. Each is
listed with what is needed and the analysis done so far.

### 1. MAJOR (e) part 2 — STOP should drop a deferred request without waiting for its read

Plan item 4, second half: "STOP waits for a pending read in DS4/MM3 ... let STOP drop a
deferred request without waiting."

Analysis: in MM3 a STOP is set as a flag by the reader thread (`mm3_main.cpp:273-282`), not
queued. A request whose kept conversation is still being read is set aside in `deferred`
(`:1812`). When its read lands it is released and admitted, and `admit` resets `in.stop`
(`:1820`) — so a STOP that arrived while the request was deferred is lost and the request runs
anyway. The serve loop reaches `slots.restores.pool.wait_any(25)` (`:2004`) while only deferred
requests remain, so it waits for the read rather than dropping the request. DS4 is
event-rig driven (no blocking `wait_any` in its serve loop); its equivalent is the
`deferred.release`/`admit_waiting` path in `restore_land` (`ds4_main.cpp:3576`).

Why not carried: dropping a deferred request means the server must still get a terminal DONE
for it (else the server hangs waiting), which ties the change to each engine's DONE/rid
formatting; and the plan itself lists "DS4: STOP while a read is pending" as a **card test**.
This is a delicate serve-loop concurrency change in two engines that cannot be verified here.
Recommended: implement the drop-plus-terminal-DONE for MM3 and DS4 and verify on card.

### 2. review minor (plan item 5) — commit the provisional window on GLM error exits

Plan item 5 (REVIEW-up1-rename.md l.22-24): in `src/core/glm_mtp.cu` `decode_spec_pipe`, the
`!ok` breaks after `win_pipe_begin` (`:853`, and the next-window begin at `:1016`) and before
`window_commit` (`:971`) — and the same in the DFlash decode loop in `src/core/glm_dflash.cu`
(`win_pipe_begin` at `:1888`/`:2067`, `window_commit` at `:2051`, error exits `return false`) —
never commit the window. The reviewer's fix: on those error exits call
`for (Glm5Model* m = this; m; m = m->split_next_.get()) m->win_prov_commit(1);`
(`glm_window.cu:2049`) before leaving.

Analysis: `win_prov_commit` is idempotent (it returns early when `prov_ser == 0`), and
`window_commit` already calls it for piped windows. Crucially, `win_pipe_begin` **already**
cleans up an uncommitted previous window on the next begin (`glm_window.cu:1660-1664`): it
detects `prov_ser != 0` and drops the drafts' routes (stores keep=1, resets `prov_ser`). So the
uncommitted provision is transient and self-healing on the next GLM decode; the reviewer's fix
is a refinement — commit-at-exit (with the stream-level `prov_commit`) instead of
drop-at-next-begin (keep only) — not a critical leak.

Why not carried: the plan says this "needs a GLM card smoke"; it is error-path-only GPU
windowing/streaming code spanning two CUDA files; the "dflash loop (~1016)" reference is
ambiguous (glm_mtp.cu:1016 is inside `decode_spec_pipe`, the DFlash loop is in glm_dflash.cu);
and whether the extra stream-level `prov_commit` is correct/harmless on an errored stream is a
card question. The single-point, idempotent-safe way to carry it (if the manager wants it) is
to add the `win_prov_commit(1)` loop in `decode_spec_pipe`'s post-loop drain section
(`glm_mtp.cu:1020`, before the stream syncs) and the equivalent in glm_dflash.cu's error
exits — it is a no-op on the normal path and on exits after `window_commit`. Verify on card.

### 3. Ken's auto-cap ledger ruling (PLAN-int-133.md:99-115) — scoped follow-up

Ken's two later rulings ask for more than part 1 delivered:

- **Per-drive shared view** (line 99): each engine's auto cap is computed alone (its folder +
  free − 16 GB), so two or more models on one drive each believe they may use all the free
  space. Required: a per-drive ledger (e.g. `<fs-root or models-dir>/.saguaro-sessions.json`
  keyed by filesystem id under a lock) listing every model's session folder, its use and its
  newest/oldest save times; auto then means "all models' saves together stay under free disk −
  16 GB"; room is made by evicting the globally least-recently-used conversation that is NOT in
  use — in another model's folder only when that model is not running (its engine holds a lock
  file while up), else that model is asked to trim (or its share capped at an even split).
  Tests with two fake engines on one tmpfs/ZFS dir. Document in SETUP/SETTINGS.
- **llama-swap back-to-back switching** (line 109): the shared auto cap must protect EVERY
  model's most recent save(s) even on a low-disk setup — per model a guaranteed minimum (at
  least its newest conversation per active slot / its last exit save) that global eviction never
  touches; global LRU eviction takes older saves first, across all models, before any model's
  newest. If even the per-model newest cannot fit above the 16 GB floor, shrink the floor toward
  the existing `--session-min-free-mib` guard rather than drop a model's last save, and log it.
  Test: two fake engines alternating exit save / start on a small dir (e.g. 2× the largest save
  + floor) — both always restore their latest conversation.

Why not carried: this is a large new cross-process feature (a shared on-disk ledger, locking,
cross-model eviction, per-model guarantees, floor shrinking, and a two-fake-engine test), well
beyond an integration merge, and it is unverifiable here (it needs two fake engines and a
shared filesystem). No ledger code exists anywhere in the tree today. It should be scoped as
its own task/branch. The part-1 auto default (`981b4f8dc`) is the foundation it builds on.

### 4. Full builds (plan item 1) — host-bound

The plan's "finish the sm_75 + sm_61 builds" were done on the **mangonel** GPU host in the
prior session (HANDOFF: sm_75 full build BUILD OK 562/562; sm_61 QFN with CUDA 12.9 BUILD OK).
This worktree is CPU-only and its CUDA is **13.1**, which dropped Pascal — so the **sm_61 build
cannot be done here** at all. What was carried here: single-TU compile checks (`nvcc
-arch=sm_75 -c` on `ik2_main.cu`; `g++ -fsyntax-only` on `generate.cpp`, `ds4_main.cpp`,
`hy4_main.cpp`, `mm3_main.cpp`) on the merged tree and after each fix, all clean. A full sm_75
build of the merged tree, and the sm_61 build (needs an older CUDA toolkit, e.g. mangonel's
12.9), are for the manager on the GPU host.

### 5. Push and the card batch (plan item 6)

`saguaro/q1-int-133` has no upstream configured (remotes `fork`/`origin`/`saguaro` exist; the
branch tracks none). Pushing is left to the manager. The card batch (plan "Card tests needed")
is listed below.

## Card tests needed (a later batch; none run here)

From the plan, plus the two items above:

- GLM: disk take-back of a 30K+ slot (seq_grow fix), SLOT_FAST save + exit save under the cap,
  late close on /v1/chat and /v1/messages streams, glm_verify_commit on card. **Plus**: the
  MAJOR (e) part-2 STOP-while-a-read-is-pending, and (if carried) the MAJOR (e)/item-5
  provisional-window error-path commit smoke.
- DS4: background restore read + cap with a read in flight; exit saves; **STOP while a read is
  pending** (MAJOR (e) part 2).
- MM3: same as DS4 + QUIT with running requests (saves-exit A2). **Plus** the STOP-while-a-read-
  is-pending (MAJOR (e) part 2).
- Hy4 / IK2 / Ling: save under cap, restart restores, exit save budget; Ling .tmp purge at
  start. **Plus**: with the new auto defaults, confirm each engine's folder cap resolves to the
  disk-decides value and an explicit `*_SLOT_GB` number still caps.
- QFN (T4 + P40 sm_61): equal prompt chunks (p3), Mac F5 .sessionlog mapped read, pk1
  q8_one_copy_parity on P40, Qwen4 thinking stream (THINK_CLOSED gate) on OpenAI + Anthropic
  streams.
- HIP (mortar): smoke each engine from `~/scratch/int133/build` on port 8091+ per the mortar
  protocol.
- pa10: one card smoke per engine that the web graph shows a long read live (RHB beats).

## Open questions / notes for the manager

1. **pa10 `REVIEW-RESULT.md` is missing.** The plan (line 117) says to merge pa10 and "fix its
   nits from its REVIEW-RESULT.md," but no `REVIEW-RESULT.md` exists on `saguaro/q1-pa10-read-
   beats` or in any ref reachable from it (the review's MERGE-WITH-NITS verdict is recorded only
   in the plan). The nits are not recoverable here. If they matter, the manager should locate
   the review and apply them.
2. **The shared server's DS4 slot cap is still a fixed 2 GB.** `serve/qfn_engine.py`
   `deepseek_slot_env` (`:4157`, `:4165`) `setdefault`s `SAGUARO_DS4_SLOT_GB=2` for the
   `deepseek41` arch, overriding the engine's new auto default on the server-run DS4 path. It
   was left as-is: it is a deliberate small per-run folder cap (a 6.5K-token conversation is
   ~17 MB, so 2 GB holds ~117) and `setdefault` lets a config/shell win. Whether Ken's
   "default to auto" ruling should also change this server-side 2 GB to auto is the manager's
   call. The comment at `:4162` ("2 here, 16 in the engine") is now stale — the engine default
   is auto, not 16.
3. **MAJOR (d) edge case.** Ken chose "default auto" over the alternative "keep the newest when
   it alone exceeds the cap." With an auto (disk-driven) cap a single conversation exceeding it
   is now rare, but the plan noted hy4 `trim()` / mm3 `trim()` still drop "a save the cap cannot
   hold even alone." Worth confirming on card (with the auto default) that such a save is kept
   or dropped as intended; DS4 already documents "never the one just written, so a conversation
   bigger than the cap stays."
4. **`docs/SETTINGS.md` has a pre-existing duplicate** `SAGUARO_UPDATE_REEXEC` row (near
   `SAGUARO_SUPERVISOR` and again at the update section) — present on dev before these merges,
   left as-is (out of scope).