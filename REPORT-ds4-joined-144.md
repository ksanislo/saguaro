# REPORT-ds4-joined-144 — the four jobs read together

**Branch** `saguaro/q1-ds4-joined-144` · **Plan** `PLAN-ds4-joined-144.md` · **Design** `docs/design/DS4-ON-HOST.md`

The plan merged `saguaro/q1-int-144` first, then read the five review items together and answered each with file:line,
fixed what was wrong, and left the card tests as ONE ordered list. Nobody was asked anything — each open question is
decided here with the reason. No card was available and none was started: everything is compiled and run on the CPU /
fake driver, and the card tests are handed to the manager with their exact commands in the design doc's new section
"The card tests, in order".

## Commits

| Step | Commit | What |
|---|---|---|
| merge | `c650141a50` | `saguaro/q1-int-144` (223 commits) merged in, no conflicts |
| items 1-3 | — | **no code changed** — each answered safe below, with the reason |
| 4 | `16f5a58936` | `--dspark` translated, not refused (`serve/families/ds4.py`, `serve/test_ds4_host.py`) |
| 5 | `9d8d793ad1` | `docs/design/DS4-ON-HOST.md`: the state of every unit + one ordered card test list |

## Item 1 — the give-way during a drafted step: safe, nothing to fix

The question: can `DS4_HOST_GIVE_WAY` move bytes while a drafted step's state is live? No, by construction:

- The give-way moves **expert granules only**. `el_layers_ok()` skips the drafter's layers (`src/ds4/ds4_model.cu:2071-2102`),
  and the take pool carries only the expert tail's granules (`:2097-2102`) — never a conversation's state, never a draft ring.
- The take stands **before** the step begins: `store_.ensure_cells` — the only give-way trigger — runs at the top of
  `begin_group` (`runtime/sched/src/host_loop.cpp:1814`), before `propose` and `m_.begin` (`:1945`).
- The give-way window is exactly begin..keep: `under_way_` is pushed at begin (`:1965`) and erased at keep (`:1975`),
  per lane. DS4 overrides no `side_thread()` / `reads_beside()` / `lanes()`, so there is one thread and no give-way
  can land between a step's begin and its keep.

The card test that proves it on a real card is test 4 of the ordered list (both switches at once, `DS4_CHECK_ELASTIC=1`
comparing every byte): a byte not as given, or an answer apart from the drafting arm's, is item 1's fault, by name.

## Item 2 — the plan books the drafter, the rings and the take's slots: each exactly once, on and off

The review's worry was a double booking behind the `!l.mtp` guard. The guard covers something else entirely:

- `src/ds4/ds4_model.cu:8630-8631` (inside `load_dense`, from `:8534`): `dalloc(d, l.win, g.win*win_rb(), &d.caches)`
  runs for **every** layer including the mtp blocks; the `!l.mtp` guard beside it covers only the spec *backups*
  (`ring_bak`, `c_snap`, `c_rows`), not the block rings. So there are **two distinct allocations, each booked once**:
  - the engine's load-time block ring — booked in `Work::spec` (`models/ds4/ds4_pack.hpp:322`, in `card()`, so in
    `DevicePlace::work_bytes` :396) and matched by `bind()`'s `u.buffers + u.caches` (`models/ds4/ds4_runtime.cpp:216-222`);
  - the host's per-conversation `drafter_rings` state part (`ds4_pack.hpp:268`) — booked ×seqs
    (`ds4_runtime.cpp:180-188`).
- **Drafting off** books nothing: `o.dspark = p.lay.drafter_rings > 0` (`ds4_runtime.cpp:171`); the engine zeroes
  `g.n_mtp` when `!o.dspark` (`ds4_model.cu:5071`) and skips the `mtp.` tensors (`:4991`, `:5023`), so no ring is
  allocated and no `Work::spec` term stands.
- **The take's slots** are booked once, through the expert cache: the take is carved from the expert-cache slot range,
  booked via `device_expert_bytes += cache_slots * cache_slot_bytes` (`app/model_host/host_plan.hpp:123-126`), and
  `cache_take_fits` (`host_plan.hpp:417-444`, applied at `app/model_host/host_main.cpp:1038-1062`) cuts the take so its
  2× pinned RAM fits the plan's headroom "by construction". Engine side: `ds4_model.cu:10540`.
- Both states are pinned by tests that fail without a fix: `models/ds4/tests/ds4_pack_test.cpp:145-203` — off at
  `:153-154/:179/:199-202`, on at `:162-197` (weights = dense+mtp `:170`, `work_bytes == woff.card() + won.spec` `:181`,
  the ring term `:192`). All 40 DS4 CPU tests pass on this tree (below).

## Item 3 — a width-1 step after a partly refused window: reads committed state only, safe

- `Ds4Model::keep()` (`models/ds4/ds4_runtime.cpp:343-361`): returns immediately when `p.spec_windows <= 0` (`:345` —
  "what it ran is what the conversation keeps"); otherwise, per row, `spec_commit(i, cells[i])` commits the kept rows,
  rolls back the rest, **and seeds the blocks' rings with the kept rows** (`:351-354`; `seed_drafter(r.p0, kept, r.r0, err)`
  at `ds4_model.cu:29795` inside the commit path). `decode()` defensively resets `p.spec_windows = 0` / `spec_tails`
  at entry (`:280`). So after any window — full, partial or refused — the next width-1 step reads committed state only.
- The ik2-joined fault (a window record carried across a step) has no DS4 shape: no window record is carried across a
  step, and `keep()` is called on every surviving path — `host_loop.cpp:2056` (normal) and `:2032-2034` (pick_rows
  failure, kept all 1s); a `begin` failure means nothing ran or the conversations leave the Store (`:1954-1960`).
  `Model::begin` defaults to `decode` and `Model::finish` to a no-op (`include/saguaro/model/model.hpp:616/620`); DS4
  overrides neither, so finish cannot fail mid-window.
- **Decision, no defensive rollback added**: the path is unreachable, and any guessed verdict on an unreachable branch
  could corrupt state worse than discarding it. The card proof is test 2's parked and ending chats (one divergent token
  after a park or an ending is item 3's fault, by name); no CPU test is possible because the path needs a device.

## Item 4 — `serve/families/ds4.py` translates the drafting settings, refuses nothing the host does (`16f5a58936`)

- `--dspark on/off/none` now maps one to one: `on` → `env["SAGUARO_DS4_HOST_DRAFT"] = "1"` + `updates["draft"] = 15`
  (`DRAFT_WIDTH`, the cap `serve/families/ds4.py` adds; `kWin = 16`, `src/ds4/ds4_kernels.cuh:22`); `off` → the env
  alone (the drafter loads, nothing drafts); `none` → neither. The translation reaches the host: `serve/model_host.py`
  carries `draft` → `--draft` (`:12/:74/:86-87`).
- `--dspark-conf` is no longer refused: the host has no confidence floor to set, so the flag now carries a note saying
  the host's own `DraftWidth` weighs offered widths by the drafts' probabilities and acceptance rates.
- `SAGUARO_DS4_DRAFT_COST` joined `IGNORED_ENV` (read by `src/ds4/ds4_main.cpp` alone); `SAGUARO_DS4_DRAFT_VRAM` needs
  no translation — the engine reads it itself (`ds4_model.cu:8951`). `DEFAULT_HOST` stays `False` (flipped after the
  card tests).
- Tests: `serve/test_ds4_host.py` — the refusal test loses the two dspark rows; the new
  `test_dspark_is_translated_not_refused` asserts the env, `out["draft"]`, the host args (`--draft 15`), the notes and
  the off/none shapes. 21 tests OK, 2 skipped (the toy-host wiring needs `MODEL_HOST_TEST_TOY`; pre-existing skip).
  `tools/check_env_ban.py`: rc 0, 3204 reads all in the allowlist.

## Item 5 — `docs/design/DS4-ON-HOST.md` (`9d8d793ad1`)

The state of every unit is now in the doc, and the card tests are ONE ordered list — "The card tests, in order", after
the units-left list: build once, then (1) serve parity (unit 1a), (2) the four drafting arms (unit 4, with item 3's
parked/ending chats), (3) the give-way alone (unit 2), (4) both switches at once (item 1), (5) the measurement
(`draft_measure.py` + speed) — each with its command and expected result. The Unit 2 and Unit 4 card-test paragraphs
point at the list. The dangling report references now point at the git blobs that carry the removed reports' text
(`REPORT-ds4-host-143.md` at `6673babe12`, `REPORT-ds4-give-144.md` at `e73f84601e`); `REPORT-ds4-draft-144.md` was
never committed, and the doc says so.

## Tests run, and what they say

CPU build (no CUDA, no card):

    cmake -S . -B scratch/build-cpu -DMAYA_BUILD_TESTS=ON -DSAGUARO_HOST_DS4=ON
    cmake --build scratch/build-cpu --target <all 37 ds4_*_test + saguaro-model-fake> -j6

- All 37 DS4 test executables and `saguaro-model-fake` built clean; no warnings of ours.
- `ctest -R ds4`: **40/40 passed** (4.03 s), including `ds4_pack_write` + `ds4_host_plan` (the DS4 plan on a fake
  24 GiB card, `PASS_REGULAR_EXPRESSION "card 0: must"`) — the plan-side booking of item 2, green on this tree.
- `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_ds4_host`: **21 OK, 2 skipped** (system `python3` lacks
  `jinja2`; the venv interpreter is the one this repo's tests run under).
- `tools/check_env_ban.py`: rc 0 (run at the item 4 step; the doc change adds no code reads).
- **CUDA and HIP compile: not applicable, and stated as such** — this branch changed no C++ file (`serve/families/ds4.py`,
  `serve/test_ds4_host.py`, `docs/design/DS4-ON-HOST.md` only). The merge's C++ changes came from `saguaro/q1-int-144`
  already compiled and tested there.
- No card, no model start, per the plan.

## The card tests the manager must run

None has run. The exact commands, in order, each with its expected result, are in
`docs/design/DS4-ON-HOST.md` § "The card tests, in order" (one 16 GB card; a 24 GB card runs them all with its own
free-VRAM figure). The pack: `/data/llm/models/DeepSeek-V4.1-Flash-1017-GSQ-RCO/pack-maya` — the one
`tools/card_tests/dspark1214_arms.py` ran DSpark on (block 5, markov rank 256, target layers 37-39); a pack without the
DSpark blocks offers no drafter and tests 2's arms 2-4, 4 and 5 would have nothing to draft — the load's `[ds4]` line
says which ran (`models/ds4/ds4_runtime.cpp:238/:248`).

## Open questions — decided, with the reason

1. **The stale `check_env_ban` allowlist entry** (`models/ds4/ds4_pack.hpp SAGUARO_DS4_HOST_DRAFT`,
   `config/env_reads_allow.txt:799`): the tool warns it "reads a tree the tree no longer carries". Cause:
   `tools/gen_env_switch_table.py:23`'s `TREES` excludes `models/ds4`. **Left as is**: the entry documents a real read
   (`ds4_pack.hpp:28`), the warning predates this branch, and dropping it would hide a live read. Fixing the generator
   is out of scope here.
2. **Reports are not committed by `ref/RULES.md`, but the task requires this one**: committed with `git add -f`
   (precedent `5ccbe78226`). The old task reports were removed from the root by earlier steps; their text lives in the
   git blobs cited above.
3. **No defensive rollback for item 3** (reason under the item): the path is unreachable; a guessed verdict on it
   could corrupt state worse than discarding it. The card list's test 2 covers it where it can be observed.
4. **`DEFAULT_HOST` stays `False`** until the card tests pass (the doc's header says so; flipping it is the switch-over
   unit, not this branch's).
5. **The two skipped serve tests** need `MODEL_HOST_TEST_TOY` (toy-host wiring); pre-existing skip, not caused here.

## Files changed on this branch

- `serve/families/ds4.py` — item 4 (the `--dspark` translation, `DRAFT_WIDTH`, `--dspark-conf` note, `IGNORED_ENV`).
- `serve/test_ds4_host.py` — item 4's tests.
- `docs/design/DS4-ON-HOST.md` — item 5 (state of every unit; the ordered card test list; the report pointers).
- `REPORT-ds4-joined-144.md` — this file (`git add -f`).
- The merge commit `c650141a50` brought in `saguaro/q1-int-144`'s 223 commits; nothing of theirs is re-listed here.