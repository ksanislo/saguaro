# REPORT-hy4-joined-144 — Hy4 on the model host: the joined pass

**Branch** `saguaro/q1-hy4-joined-144` · **Plan** `PLAN-hy4-joined-144.md` · **Design** `docs/design/HY4-ON-HOST.md`

The plan's one paragraph, done: the host family's joined pass - a step's rows, several chats', in ONE engine window
over the conversations' memory each - is ported as the other host families have it (ik2's joined pass, the
`SAGUARO_IK2_HOST_JOIN` path's; ds4's engine window over the rows), behind `SAGUARO_HY4_HOST_JOIN`, off until a card
run measures it. No card was available and none was started: CPU tests and builds only; the card tests are the
manager's, with their commands below.

## What changed, and why the pass is unit 3's window

The engine's joined window already existed: `Model::forward_rows` (`src/hy4/hy4_model.cu:14970`, unit 3,
hy4-rows-144) groups a step's rows into windows of at most W tokens, each row's cache work over its own memory
(`bind_rows`, `hy4_model.cu:1240`), the token work over the whole window. What the family lacked was the plan's
shape: a named joined pass of its own, as the other families have. So:

| Step | Commit | What |
|---|---|---|
| 1 | `a578a00d12` | `models/hy4/hy4_spec.hpp`: `join_on()` - `SAGUARO_HY4_HOST_JOIN`, `=1` only, off by default |
| 2 | `23b8f4bfdd` | `models/hy4/hy4_family.cpp`: decode routes to the joined pass on `rows_on() \|\| join_on()`; the load's line says the pass is on; the drafter's note names both switches |
| 3 | `e2f3e91a16` | `models/hy4/tests/hy4_spec_test.cpp`: the plan's fake-engine tests (31 new checks) |
| 4 | `eb1715088e` | `docs/design/HY4-ON-HOST.md`: the state paragraph, §3 item 3, unit 3's row |

- **The switch** (`hy4_spec.hpp:444-454`): `join_on()` reads `SAGUARO_HY4_HOST_JOIN`, `=1` only - the family's
  other switches' shape (`rows_on`, `dev_logits_on`, `give_way_on`). Off (the default): decode's rows run one after
  the other, byte-identical to unit 1 (the routing reduces to the base's with the switch off and `SAGUARO_HY4_ROWS`
  unset). One load line at bind says the pass is on (`hy4_family.cpp:174-177`), per ref/RULES.md.
- **The routing** (`hy4_family.cpp:283-288`): `rows_on() || join_on()` → `run_rows` (`hy4_run.hpp:134`) → one
  `forward_rows` for the step's rows. `SAGUARO_HY4_ROWS` (unit 3's own switch) enables the same pass; the two names
  now exist because the plan names this one after the series (`SAGUARO_IK2_HOST_JOIN`, `ds4-joined-144`) - whether
  `SAGUARO_HY4_ROWS` is retired after the card measurement is the manager's call (open question 1).
- **A chat alone takes the same path**: with the pass on, a width-1 step of any row count - 1 included - goes
  through `run_rows`; one row is the window the single-conversation path runs (the same kernels in the same order,
  unit 3's finding). Full speed is the card run's measure (card test 3).
- **The drafts stay with a chat alone**: the engine's `forward_rows` refuses the drafter's hring
  (`hy4_model.cu:14981-14985`: the batched window's store would write several conversations' states into one
  ring), so with `--draft` above 0 and the MTP block loaded, decode runs the step's rows one after the other
  whichever switch is on - the plan's "unless the joined pass can carry them cleanly": it cannot, and the load's
  line says so (`hy4_family.cpp:188-190`). Carrying the drafts in the joined window is engine surgery (a per-row
  hring) - a later unit, not done here.
- **No new buffer**: the pass reuses unit 3's window (`Impl::RowsWin`, `hy4_model.cu:1226-1234`, host memory,
  per call) and the host's logits window; the placement is unchanged (nothing to book).

## Tests run, and their results (no card, no engine run, no model start)

- **`hy4_spec_test`** (the plan's "tests with the fake engine"; CPU build, `scratch/build`,
  `-DSAGUARO_HOST_HY4=ON -DMAYA_BUILD_TESTS=ON`): **222 checks, 0 failed** - the 191 before plus 31 new in the
  joined-pass block (`hy4_spec_test.cpp:900-1000`):
  - the switch: `=1` on; `0` and unset off;
  - **1, 2 and 4 rows**: each step's rows in ONE engine call at their own positions (`row_calls`, `rows_seen`,
    `want_seen`, `positions`), each row's tail written once, at the row's own slot;
  - **one leaving in the middle**: chat 3's answer ends - the next joined step names the three that go on; the left
    chat's tail keeps its last tokens, no slot moves, nothing of the step reaches it;
  - **one in a read**: chat 4's prompt read in two `run_row` chunks between the joined steps - its tail holds the
    read's last 8 tokens, and the next joined step takes it at the prompt's end (pos 15) without moving another
    chat's history.
- **Fail-before** (the new checks' teeth): with `run_rows`' tail loop patched to write every row into row 0's tail
  (the per-row isolation the block pins), **7 checks turn red** - 6 of the new block's (the 4-row, 2-row, leaving
  and final-step tail checks) plus the existing unit-3 tail check; the patch restored (`hy4_run.hpp` byte-identical,
  `git status` clean) gives 222/0 again. The switch checks fail without the change by construction (`join_on` did
  not exist on the base - the test file does not compile against it).
- **Env lints** (ref/RULES.md 12-28's checks): `tools/check_env_ban.py` rc 0 (3204 reads, all in the allowlist);
  `tools/gen_env_switch_table.py --check` rc 0 (no change to `serve/env_switches.py`); `serve/test_legacy_env_warn.py`
  18 tests OK (the venv's python); `tools/test_settings_doc.py` 5 tests OK.
- **CUDA** (the touched target only, `nice -n 10 -j6`): nvcc 13.1
  (`-DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75`,
  `-DSAGUARO_HOST_HY4=ON`), `hy4_model` - the family over the engine, `hy4_family.cpp` compiled with
  `HY4_FAMILY_ENGINE=1` - builds clean: the 19 warnings are the pre-existing set (`mm3_os.hpp:156`,
  `hy4_kernels.cu`, `hy4_model.cu:10412`/`:10484` - the hy4-draft-144 report's same list), none in the changed
  files.
- **HIP**: the tool's own one-time configure (`tools/hip_syntax_check.py`'s `prepare` + `run_configure`, ROCm 7.1
  syntax toolchain `/data/llm/toolchains/rocm-7.1-syntax`, the pinned ggml `/data/llm/toolchains/llama.cpp-3cf03257`,
  gfx1201, 755 entries; its 668-file sweep NOT run - the integration runs that once), then `-fsyntax-only` with the
  entry's own flags over **only the branch's changed files the database carries**: `models/hy4/hy4_family.cpp`
  (`/usr/bin/c++ -DHY4_FAMILY_ENGINE=1 -DMAYA_USE_HIP=1 -DMAYA_HIP_ARCHS="gfx1201" ...`) - **clean**. The other two
  changed files: `hy4_spec.hpp` is a header - no database entry of its own, covered transitively through
  `hy4_family.cpp` (no `.cu` includes it - the one grep hit, `hy4_model.cu:13914`, is a comment);
  `tests/hy4_spec_test.cpp` has no entry (the tool configures with `MAYA_BUILD_TESTS=OFF`) and **no HIP part** - a
  CPU test that includes no GPU header. The changed files carry no HIP code of their own; the check passes because
  the family's database entry compiles clean under the HIP configuration.

## The card tests, in order (the manager's; nothing here was run)

The machine and the pack are the hy4-draft-144 report's (a T4 first, then the paired/quad layouts; the pack at
`<hy4-pack>`). Expect: the joined pass changes how the rows run, never what they answer - every joined-on run's
answer file must equal the joined-off run's (the hashes are the evidence).

1. **Build the host with the family** (CUDA; touched targets only, `-j6` max per RULES 1.4.1):

   ```sh
   cmake -S . -B scratch/build-card -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DSAGUARO_HOST_HY4=ON \
         -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
   cmake --build scratch/build-card --target saguaro-model hy4_host_check -j6
   ```

2. **The joined pass on vs off, several chats** - the plan's measure. The load line names the pass when it is on:

   ```sh
   SAGUARO_HY4_HOST=1 CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family hy4 --pack <hy4-pack> --parallel 4 --serve   # off (default)
   SAGUARO_HY4_HOST=1 SAGUARO_HY4_HOST_JOIN=1 CUDA_VISIBLE_DEVICES=0 ./scratch/build-card/saguaro-model --family hy4 --pack <hy4-pack> --parallel 4 --serve   # on
   ```

   Expect: with `=1` the load's line "hy4: the joined pass is on (SAGUARO_HY4_HOST_JOIN=1)"; four chats' answers
   identical to the off run's and to four solo runs' (greedy, same seeds); the step's rows in one window (the
   per-step GPU time is the measurement that decides the default).

3. **A chat alone keeps its full speed** - the plan's "a chat alone must take the same path and keep its full
   speed": one chat, `--parallel 1`, joined on vs off - the decode tok/s of the two runs equal within noise (one
   row IS the single-conversation window; a slow-down here is a fault, by name).

4. **The engine-vs-host harness** (`models/hy4/tests/hy4_host_check.cpp` - two chats read one after the other,
   then decoded side by side; it needs no change for the switch, as its header says for `SAGUARO_HY4_ROWS`):

   ```sh
   SAGUARO_HY4_HOST=1 SAGUARO_HY4_HOST_JOIN=1 ./scratch/build-card/models/hy4/hy4_host_check --pack <hy4-pack> --mode host --gpu 0
   ./scratch/build-card/models/hy4/hy4_host_check --pack <hy4-pack> --mode host --gpu 0
   ```

   Expect: the same file out (the per-token hashes the evidence), and the same file as `--mode engine`.

5. **The drafts stay with a chat alone**: `--draft 3` with the joined pass on - the load's second line says the
   step's rows run one after the other (the batched window's store would write several conversations' states into
   one hring), and the answers equal the `--draft 3` run without the switch.

## Open questions for the manager

1. **`SAGUARO_HY4_ROWS` vs `SAGUARO_HY4_HOST_JOIN`**: two switches now enable one pass (either on → the joined
   window). Kept both because unit 3's switch is documented, tested and named in `hy4_host_check`'s header; whether
   `SAGUARO_HY4_ROWS` is retired (or made an alias) after the card measurement is a call this report does not make.
2. **The allowlist line (ref/RULES.md 12-28)**: the new read is in `models/hy4/hy4_spec.hpp`, which the scanner's
   trees do not cover (`tools/gen_env_switch_table.py:23`'s `TREES` = src, engines, models/qfn, runtime/mem - the
   gap the ds4-joined-144 review named). No line joined `config/env_reads_allow.txt`: the family's precedent is
   uniform - `SAGUARO_HY4_HOST`, `SAGUARO_HY4_ROWS`, `SAGUARO_HY4_DEV_LOGITS`, `SAGUARO_HY4_GIVE_WAY` and
   `SAGUARO_MM3_DEV_LOGITS` (all read in `models/<fam>/`) have none - and a hand-added pair would be reported
   stale by `check_env_ban` and dropped by the next `--write`. Extending `TREES` to `models/` is the fix if the
   rule is to bind here; it would flag the ~23 pre-existing family names at once (the mm3-joined-144 report's
   names_check note), so it is not this branch's to make. All four of the rule's checks pass as they stand (above).
3. **The drafts in the joined window**: the engine refuses it by design (the hring is one conversation's). Carrying
   the MTP drafts through the joined pass needs a per-row hring in `forward_rows` - engine surgery, a later unit;
   until then the joined pass is the no-drafter path, as the plan allows.

## Notes

- `serve/qfn_engine.py` untouched. No secrets in the diff. Worktree-contained: `scratch/` for every log, the
  configure and the builds; relative paths only (the brief's own toolchain paths for the HIP configure and the
  venv's python excepted); no `cd`, no `git stash`, no `pkill -f`/`pgrep -f`; no sub-agents; tests one at a time;
  no `git add -A`; nothing pushed (the manager's job). This report is committed with `-f` per the branch's
  precedent (the plan names it a deliverable; the repo's local exclude carries the single-file entry) - ref/RULES.md
  12-28's no-reports rule is the manager's to reconcile, as every prior branch's report routed it.
- The `models/hy4` path is outside the root `.gitignore`'s re-inclusion list (`/models/*` with no `!/models/hy4/`);
  the family's files are tracked, so the changes committed normally (git prints its ignore hint on `git add` for
  the path; the staged content is exactly the diff above). Worth a `.gitignore` line at integration, not this
  branch's to make.