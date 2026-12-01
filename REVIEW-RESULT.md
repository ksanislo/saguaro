# Review - u85 intake (upstream Maya v1.1.85+v1.1.86 + dev 6118d904e) at `61a02b0c9` (round 3)

MERGE-WITH-NITS

All ten round-2 findings and the three CI-red extras are fixed, each verified here against the code (and,
where the module was in scope, against upstream's: the rewriter class and its tests are byte-identical to
v1.1.86's). One nit, below. The plan's five modules are green here; nothing else of the "Holds" list moved.

## Nit

1. `tools/maya_quants.py:83` - `is_ik2_mini`'s docstring points at `serve/server.py:11287` for the hidden
   thinking; that assignment is at `serve/server.py:11289` now. F3 wrote the pointer (`a43f1997b`), F7
   (`5443207e4`) then added two lines above it (`serve/server.py:7017-7022`). Two lines of drift in a
   comment; fix it whenever the file is next touched.

## The round-2 findings, verified fixed

- **F1 (blocker, `033fd0c28`)**: the INFO line ends `path=%s\n` again (`src/ik2/ik2_main.cu:13839-13842`) and
  the pin `serve/test_new_engines_ui.py:492` is satisfied: the format literal appears exactly once in the
  source, as do the three other literals that test asserts (`INFO engine=ik2 ...`, `STAT tok_s=%.1f ...`,
  `vram_used=...`). The only `starts=`/`think=` left in the engine are the comment that explains their absence
  (`:13838-13839`); nothing in `serve/` reads either word. The built `ik2_main.cu.o` in
  `scratch/u85dev-sm75-cuda` is newer than HEAD's source and its strings confirm: no `starts=1 think=1`,
  no `NOTE maya-ik2`.
- **F2 (high, `a194de4d5` + `bda0a17e9`)**: the streaming half is in - extracted `InklingRewriter`
  (`serve/frontend.py:1232-1492`) is byte-identical to upstream v1.1.86's (compared against the scratch copy;
  the report's "byte for byte" claim at `REPORT-u85-merge.md:47` is true at HEAD): `_text`'s call mode returns
  `self._stream()` (`:1296-1299`), `_mark` re-arms with `_reset_stream()` (`:1347`), both segment ends go
  through `_end_call` (`:1350`, `:1360`). Upstream's five tests came with it, byte-identical
  (`serve/test_inkling2_frontend.py:190-280`, `Streaming` class). `PicTok`'s removal is right: this tree's
  `InkTok` carries `<|unused_200054|>` once already (`:57`) - and the rewriter attaches only to inkling
  templates (`serve/frontend.py:1510`, fed from `getattr(self.template, "inkling", ...)`,
  e.g. `serve/server.py:6754`), so every other model's parse path is untouched. The module imports cleanly.
- **F3 (`a43f1997b`)**: the dead `model_key` body and the duplicate `IK2_MINI` are gone
  (`tools/maya_quants.py:71-77`); `IK2_MINI` is defined once (`:63`); `model_key`/`GLM53`/`is_glm53` exist
  nowhere in the tree (grep over `tools/` and `serve/`). The key rule now asks `is_ik2_mini(cfg)` and moves
  nothing today: the `"ik2"` and `"ik2-mini"` rows are the same numbers (`:54`, `:61`).
- **F4 (`158b5120a`)**: the lane calibration defaults to `~/.saguaro/ik2-offload-calib.txt` again
  (`src/ik2/ik2_main.cu:6172-6179`); `lane_calib_other_path` (`:6183-6186`) reads `~/.maya/...` only when ours
  has no line for the key, and returns "" whenever `SAGUARO_IK2_CALIB` names a file (`CALIB=0`: neither file
  read). One reader now (`lane_calib_read`, `:6218-6229`, called twice at `:6284-6285`) - dev's inlined copy
  and upstream's uncalled duplicate are both gone, and the comment agrees with the code. What is learned is
  appended to ours only (`:6378-6381`, `create_directories` first), never to `~/.maya`.
- **F5 (`82b5eb391`)**: the five notes print `NOTE saguaro ik2:` now
  (`ik2_main.cu:10230`, `:10233`, `:12496`, `:12914`, `:13820`); no `maya-ik2` string remains in any printf in
  `src/` (the rest are comments). `serve/server.py` keys these lines on the `"NOTE "` prefix alone
  (`:1669`, `:1891`, `:2382`, `:2487`, `:2730`), and `maya_bench`'s patterns match the sentence, not the name
  (`tools/maya_bench.py:126-129`) - so nothing parses what changed. The new gate rule
  (`tools/saguaro/rename_rules.py:140-144`) was tried directly: it renames `"NOTE maya-ik2: ..."` and
  `"WARN maya-hy4: ..."`, leaves already-renamed lines alone, and the plain `"maya-ik2: x"` rule still fires.
- **F6 (`de50e7e23`)**: `ik2_vision_model` (`saguaro.py:9476-9493`) is upstream's body - table from
  `ik2_man(small)`, `ready` false keeps the tower back - and `tools/ik2/download.json`'s small table names its
  own repo/file (`mmproj-Inkling-2-Small-F16.gguf`, `ready: true`), so the wrong-tower-under-the-wrong-label
  trap is gone; the "holds the tower back" line (`:9584-9587`) is now conditional on the right case. Both
  existing callers (`:3203`, `serve/model_pull.py`) pass no argument - Mini behaves as before, and Small stays
  deferred with `ik2_entry`.
- **F7 (`5443207e4`)**: the loop-guard stop's last two events go through `with_lp` with a fresh `was` before
  each (`serve/server.py:7016-7023`), the same shape as the answer's end (`:7220-7226`) and the #827 cut
  (`:7275-7280`).
- **F8/F10 (`9291f66ac`)**: the report's dashboard claim is narrowed to module-load level
  (`REPORT-u85-merge.md:199-207`) and the split's order note rides the `--gpus 3..8` bullet (`:147-152`).
- **F9 (`73f7a137a`)**: the comment at `src/kernels/cuda/glmd_dec.cu:325` names `SAGUARO_GLMD_MLA_DEC`, the
  name `:315` reads and the header documents.
- **F12 (`d7e981b17`)**: the two re-pointed `M1FromV1178` needles were emulated here (v1.1.78's text through
  `plan_tree`, the tool's own path): both renamed lines are byte-equal to our committed lines
  (`src/core/glm_window.cu:505`, `docs/RELEASE-CHECKS.md:52`).
- **F13 (`e6e69f1b5`)**: `drafting_choice` (`tools/maya_bench.py:130-177`) is upstream v1.1.86's minus the
  dead `or` line, plus our qfn branch (diffed against `git show v1.1.86:tools/maya_bench.py`); the fallback
  can see `said` now, and `tools/test_bench.py:230-247`, `:258` cover the changed and adjacent cases.

## Holds (checked again this round)

- **Generated file**: `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are byte-unchanged against
  `6118d904e` (diff empty) - nothing touched the source, no extract was due and none was faked.
- **Feature off is unchanged**: this round's engine changes are the INFO ending (back to dev's exact line),
  the calibration folder, and note wording. `DS4_ROUTER_ROWS` unset leaves the pre-merge launch path
  (`src/ds4/ds4_kernels.cu:4247-4253`; bare `DS4_*` names read straight from `getenv` are dev's existing
  convention in that file, `6118d904e:4229-4242`, not a new leak). `HY4_KV_GROW` stays opt-in.
  `InklingRewriter` is attached for inkling templates only (above).
- **Locks, threads, stdout**: this round's diff (`ba853ebe5..HEAD`) touches no mutex, no thread start; every
  changed print is a single `printf` of one whole line plus `fflush`, as before.
- **Docs gate**: no bare `IK2_*` setting names remain in `docs/` (grep); the mail-ring paragraph now says it
  "arms nothing" (`docs/INKLING2.md:508-509`).
- **Paths and secrets**: no absolute path outside the repo and no secret is added anywhere in the diff; the
  only home-dir files are the calibration pair (ours, plus the fallback this review asked for). The single
  `secret` grep hit is upstream's garbled reasoning fixture text at
  `serve/test_inkling2_nothink.py:40`.

## Tests, this review (the plan's five, one at a time, no GPU, no servers)

- `serve.test_server` **OK (213)**, `serve.test_priority` **OK (95)**, `serve.test_tools` **OK (29)** (the
  ds4-template case passes, as in round 2), `serve.test_dashboard` **OK (99)**,
  `tools/run_qfn_serve_tests.py` **OK (13)**; logs `scratch/rv3-*.log` - the counts and the ds4-case
  statement `REPORT-u85-merge.md:211-215` are true here.
- `py_compile` clean on every Python file the fix round touched. The engine build dir is current with HEAD
  (`ninja saguaro-ik2`: no work to do; object newer than source).
- The CI-discovered modules (test_new_engines_ui, the two inkling2 suites, test_bench, test_inkling2v_patch,
  test_rename_upstream) are still not runnable under this run's constraint; the coder's round-3 runs report
  them green, and this review independently verified their pins, imports and fixtures by reading and by
  emulating the tool - CI stays the last gate, as does the HIP compile (no ROCm in this worktree).
- The answers-may-differ list the KL card works from is unchanged since round 2 - it includes
  `SAGUARO_IK2_SPLIT_FETCH` default-on on a two-card RAM-split rig and the split-vs-pfx_reserve order note.
