# REVIEW-RESULT.md - second pass: MERGE-WITH-NITS

**MERGE-WITH-NITS.** Reviewed `git diff aaf9e5805a68cb598fca0620db7a5a79ad56b708..HEAD` (12 commits: the coder's
five - `dfaaa63a95` geometry chain + `--trunk` fix, `8523bf0d1a` measure-path tests, `b2211a408a` drafter_vram.py,
`f364a3a096` the arms tool, `6902973c0a` the REPORT - then the first review's `55be43b917` (FIX-FIRST: HIGH-1,
MEDIUM-1, NIT-1/2/3), then the five fix commits `b3012f4bf0` / `0ce1cc2606` / `adafceb3b3` / `8a6c71ddde` /
`a7fcdf3c7b` and `ce27fed42d` (FIX-REPORT.md); 11 files, +1438/-4) read-only against PLAN/REPORT/FIX-REPORT.
**All five first-pass findings are fixed and verified below**; what remains is three doc-level NITs, none touching
behaviour. Read-only: no code edited; REVIEW-RESULT.md the only file written (force-added past the shared
`info/exclude` that names it - `REVIEW-RESULT.md`, line 42 - the house way). CPU only, inside the worktree: no
GPU, no engine, no CUDA/HIP binary, no `nvidia-smi` load (the one module that shells out ran with the
`scratch/bin/nvidia-smi` stub on PATH), `TMPDIR=scratch` on every run, nothing outside the repo touched.

## 1. The five first-pass findings - all fixed, each re-verified against the tree

**HIGH-1 (arm tool parsed stdout lines that never reach engine.log) - FIXED, `b3012f4bf0`.** The fix is correct
and I re-verified every regex against the real engine format strings, character for character:

* `serve/server.py:1804-1805` starts the engine `stdout=subprocess.PIPE, stderr=self.log`; `_pump`
  (`:2011-2033`) consumes the stdout in-process (VRAM lines to `_vram_line`, `:2042-2052`; DONE/DP routed,
  `:2056-2106`) and never writes it to the log - the fact `burst_edit_ab.py`'s commit `15c1fa1148` (verified an
  ancestor of the base) records. What the log holds is the engine's stderr.
* `SERVE_RE` (`tools/card_tests/dspark1214_arms.py:72-73`) matches the single path's serve line
  (`src/ds4/ds4_main.cpp:2571-2576`: "saguaro ds4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms
  (%.1f tok/s), %lld generated in %.0f ms (%.2f tok/s); CPU lane ...") - groups 4/5 are generated/decode-ms, as
  `parse_facts` reads them (`:149-151`).
* `REQ_RE` (`:74-76`) matches the multi path's per-request line (`ds4_main.cpp:2925-2931`: "request %lld: prompt
  ... %lld generated in %.0f ms (%.2f tok/s, %zu conversations running; drafts %lld of %lld kept, DSpark %lld of
  %lld)") - groups 5/6/8/9/10/11 are generated/decode-ms/accepted/offered/ds_kept/ds_offered, exactly what
  `parse_facts` takes (`:158-166`). The request line carries the drafts split unconditionally (even 0 of 0), so
  the `none` arm on the multi path still serves.
* `KEPT_RE` (`:77`) matches the single path's kept line (`ds4_main.cpp:2579`, emitted only when `d_off > 0`);
  its "kept (DSpark" shape cannot also match the multi request line's "kept, DSpark", and `parse_facts` `continue`s
  after REQ_RE - no double count. `CAP_RE` (`:78`) matches `ds4_model.cu:9593-9595` ("DSpark block %d: %d of its
  %d experts' slots in VRAM, at most %d", emitted per mtp block only when `DRAFT_VRAM` is set - absence handled,
  `caps` stays empty). `CPU_LANE_RE` (`:79`) matches `ds4_main.cpp:2584-2586` (single path, `SAGUARO_DS4_DRAFT_VRAM`
  set). `NO_DRAFTER` (`:80`) is contained in the refusal (`ds4_main.cpp:5627-5629`), which the engine emits only
  for `--dspark on` (`dspark_on_asked`), matching grade's on-only gate (`dspark1214_arms.py:274-277`).
* No false positives across the engine's other stderr lines: the prompt-lookup line ("prompt lookup: ...") and the
  paused line ("request %lld paused ...") match neither SERVE_RE ("serve: prompt") nor REQ_RE ("serve: request").
* The natural-stop gate is the HTTP answers' `finish_reason` (`cardrun.answer_of`, `cardrun.py:378-384`, taken at
  `dspark1214_arms.py:252`) plus `served >= len(answers)` (`:188`); `read_log_settled` (`:119-128`) covers the
  stdout-then-stderr race (the engine's `fflush(stdout)` DONE precedes the stderr line, so the HTTP reply can land
  first) with a bounded 10 s wait, then grades what is there. The drafter's VRAM bytes come from `GET /metrics`'
  `gpu_map` (`vram_from_metrics` `:94-106`, `metrics_vram` `:109-116`, fetched before `srv.stop()` at `:253-255`) -
  the server's own copy of the panel: `serve/server.py:6641` returns `"gpu_map": self._gpu_map(cards)` and
  `serve/gpu_map.py:142-144`'s `view` entries carry `dev`/`total`/`free`/`drafter`, the four keys the tool reads;
  `gpu_map` is None for an engine without VRAM lines and a dead `/metrics` degrades to no figure - never a gate
  (`:115-116`).
* The tests were re-pinned on real-shaped logs (`tools/card_tests/test_dspark1214_arms.py:25-48`: stderr-only
  `single_log`/`parallel_log`, the unnatural stop through `finish_reason` `:99-100`, the VRAM check as
  `vram_from_metrics` over a metrics dict `:109-117`, a new no-draft-lines case for the `none` arm `:82-89`) -
  16 OK re-run by me.

**MEDIUM-1 (the OFF baseline loaded the drafter) - FIXED, `adafceb3b3`.** `--drafting-list` defaults to `none,on`
(`dspark1214_arms.py:305-309`). The engine does tell the two apart - `ds4_main.cpp:5386-5391`: `spec = v != "off";
o.dspark = v != "none";   // none: not even loaded` - so `none` is the plan's "without it" and the calibration's own
baseline (`tools/calibrate_ds4.py:111`: the two arms are ("none", "none", "without drafting") and ("dspark", "on",
"DSpark")). The distinction is disclosed in the tool's docstring (`:37-41`), the help text (`:306-309`) and REPORT
§4's bullet; `off` still runs when the list carries it.

**NIT-1 (grade() ignored --drafting-list) - FIXED, `0ce1cc2606`.** `grade` (`dspark1214_arms.py:258-298`) walks
every mode of the list per parallel count: the `on` arm carries the drafting gates (`:274-279`), every other mode
the "offered no DSpark drafts" gate named with its own mode (`:280-282`), the first mode is the baseline each of
the rest is compared against (`:283-297`), and a single-mode run prints each arm's line on its own (`:286-289`).
Missing arms still fail (`:269-270`). Tests: the `none,on` pair grades PASS
(`test_dspark1214_arms.py:176-183`), a longer `none,off,on` list grades every arm (`:185-194`), a missing arm still
fails (`:196-199`).

**NIT-2 (the report's DRAFT_VRAM spelling) - FIXED, `8a6c71ddde`.** Report-only. Verified: `saguaro_env`
(`include/maya/platform/saguaro_env.hpp:10-12`) prepends `SAGUARO_` and reads nothing else, and the read at
`ds4_model.cu:8807` is `saguaro_env("DS4_DRAFT_VRAM")` - only the prefixed spelling is live, as REPORT §1's row now
says; the engine's comment at `:8799` ("or DS4_DRAFT_VRAM") is not what the read takes, and the row says so. The
duplicated `getenv` at `ds4_main.cpp:2583` is pre-existing dead code (both halves read the same prefixed name) -
correctly left alone.

**NIT-3 (the empty-trunk crash was unworded) - FIXED, `a7fcdf3c7b`.** `geometry()`'s trunk path now checks the glob
and raises a worded `SystemExit` naming the folder (`tools/ds4/drafter_pack_gguf.py:142-145`: "the trunk folder holds
no .gguf file - --trunk wants the folder that holds the trunk's shards"), the module's own refusal shape (as
`convert()`'s architecture check at `:160-162`). Test: `test_drafter_pack_gguf.py`'s
`test_geometry_a_trunk_folder_with_no_gguf_is_refused_with_words` - 14 OK re-run by me.

**Not fixed, with reasons I accept:** `tools/card_tests/dflash_vs_mtp.py:89-113` carries the same latent
stdout-parsing defect HIGH-1 names - I verified it is untouched by this diff (0 commits in the range) and is an
ancestor of the base, so it is pre-existing and out of scope; FIX-REPORT's deferral to the manager is the right
call.

## 2. The rest of the diff re-verified (the first review's sound findings, spot-checked again)

* **Geometry chain (step 1):** `DSPARK_V41_FLASH` is the plan's numbers (`tools/ds4/pack_gguf.py:222-224`: block 5,
  noise 128799, markov rank 256, 128 experts top 3, target layers 37-39); the engine reads the six keys at
  `ds4_model.cu:614-616` and treats `d_block` 0 + no `mtp.0.attn.wq_a` as the drafter not loaded (`:618-620`);
  `dspark_fill` fills what the trunk lacks from the drafter's `.json` (`pack_gguf.py:240-249`); the drafter's
  tensors ride `tensors.txt` as `t mtp.*` lines (`pack_gguf.py:645-654`, `:684-689`) - the line
  `tools/calibrate_ds4.py:70-79`'s `has_drafter` reads. The three `geometry()` tests (trunk's keys taken, the file's
  own winning, an incomplete trunk falling back) and the two `dspark_fill` seam tests pin every seam; the
  `--trunk` fix itself (`sorted(...)[0]`, `drafter_pack_gguf.py:142`) is on a path that crashed before (TypeError
  on `next(list)`), so no behaviour that worked has changed.
* **Measure path (step 2):** model-blind end to end - `write_config_ds4` writes `--dspark none` when
  `CDS.has_drafter` sees the pack's `t mtp.` lines (`saguaro.py:9448-9449`); `needs_speed_calibration:6463-6476`
  gates deepseek/minimax on `has_drafter` + no recorded calibration, the `--parallel` gate being MiniMax's alone,
  so the live box's `--parallel 4` 1214 config still measures; `speed_calibration:6505-6506` dispatches deepseek to
  `speed_calibration_ds4:6626` -> `CDS.run` (the two arms none vs on, `calibrate_ds4.py:111`); `set_up_ds4`
  (`saguaro.py:9619-9631`) converts 1214's dflash GGUF into the model folder's own `dspark/` and names the pack's
  `--drafter` explicitly. The two new tests (`test_setup_ds4.py`'s `test_dspark_none_when_the_pack_has_a_drafter`
  and `test_1214_config_enters_the_speed_calibration`) pin the line and the dispatch; 128 OK re-run with the
  nvidia-smi stubbed.
* **drafter_vram.py (step 3):** the split matches the engine's placement - per-block cap `min(n_exp, cap)`
  (`drafter_vram.py:63-70` vs `ds4_model.cu`'s `vram_cap`, `:8796-8798`), experts read from the pack file, the rest
  dense; markov 132.6 MB (2 x 129280 x 256 x 2 B BF16) and fc 83.6 MB (15360 x 5120 x 1.0625 B Q8_0) check out
  against the map report's shapes. 4 OK re-run.
* **The arms tool's concurrency and hygiene:** `ThreadPoolExecutor(max_workers=par)` over stateless `cardrun.ask`
  HTTP calls (`dspark1214_arms.py:250-251`) - no shared mutable state, no locks, no nested acquire; `pool.map`
  keeps reply order so the pairs' answer agreement compares like for like. Each arm gets its own out folder, log and
  mark (`cardrun.py:206-249`, `:456-476`), so no cross-arm log contamination; `srv.stop()` in `finally` (`:254-255`)
  and `CardServer.stop()`'s port-owner cleanup (`cardrun.py:497-520`) cover a dead arm. `set_arm_args` (`:83-91`)
  mirrors the repo's own `set_arg` convention (`saguaro.py:5963-5968`), and repo-managed writes keep a single
  `--dspark` (`with_dspark` removes all before appending, `calibrate_ds4.py:61-67`; `write_config_ds4` writes it
  once), so the first-occurrence replace cannot desync from the engine's last-occurrence-wins parse on a real
  config.

## 3. Cross-cutting checks (the brief's list)

* **Feature OFF unchanged:** the only production change in the whole diff is `drafter_pack_gguf.py`'s `geometry()`
  - a converter tool, opt-in, on a path that crashed (TypeError) before step 1; the manager's real path (no
  `--trunk`) takes the file's own keys or the fallback, unchanged. No engine, serve or saguaro.py change; the two
  new tools are opt-in card-run tools. `git diff --stat` over `serve/ src/ include/ engines/` is empty.
* **Generated files:** `serve/qfn_engine.py` and every generated file are out of the diff - the rule is honoured
  (nothing to regenerate).
* **Locks / threads / stdout interleaving:** see §2 - no new locks, the executor shares no mutable state, and the
  tool reads only the engine's stderr (the log) and the server's own `/metrics`; the engine's stdout never reaches
  the log and the tool no longer pretends otherwise.
* **Tests that really exercise the change:** yes - the arm tool's parsers are pinned on logs shaped like the real
  ones (re-verified against the C++ format strings above), the grade's gates on recorded facts, the geometry at
  every seam, the measure path's line and dispatch. The one thing no CPU test can pin is the live engine's exact
  output on the box - which is what the manager's arm run measures.
* **No paths outside the repo, no secrets:** the diff adds no absolute path (grep over added lines for /data, /tmp,
  /opt, /home, /Users: none); the only `api_key` mentions are docstring prose ("no api_key"); the tools read the
  run config and write only under `--out` (default `scratch/...`, gitignored).
* **Commit hygiene:** 12 commits, one per step/fix/report, no `Co-Authored-By` / `Assisted-by` / session trailers
  (checked); `git status` clean; PLAN untracked past the shared exclude (`info/exclude:1348`), REPORT /
  REVIEW-RESULT / FIX-REPORT force-added past the exclude that names them (`:28`, `:42`, `:43`, `:1349`),
  `scratch/` gitignored (`.gitignore:22`).

## 4. Tests re-run (CPU only, one module at a time, `TMPDIR=scratch`)

The plan names no test modules (REPORT's Disclosed says so), so I ran the modules the diff touches, as the coder
did - every count matches FIX-REPORT exactly:

| module | result |
|---|---|
| `python tools/card_tests/test_dspark1214_arms.py -v` | **Ran 16 tests, OK** |
| `python -m unittest tools.test_drafter_pack_gguf` | **Ran 14 tests, OK** |
| `python -m unittest tools.test_ds4_drafter` | **Ran 13 tests, OK** |
| `PATH=scratch/bin:... python -m unittest tools.test_setup_ds4` (nvidia-smi stubbed) | **Ran 128 tests, OK** |
| `python -m unittest tools.test_drafter_vram` | **Ran 4 tests, OK** |
| `python tools/card_tests/dspark1214_arms.py --help` | rc 0 |
| `python -m py_compile` on all eight changed Python files | clean |

(Python is `/opt/llm/saguaro/.venv/bin/python`; the report ran `python3` - same tree, same results.)

## 5. Findings

**HIGH / MEDIUM: none.** All five first-pass findings are fixed (§1).

**NIT-1** `tools/card_tests/dspark1214_arms.py:192` - `tok_s`'s docstring still says "from the arm's DONE totals";
after HIGH-1's fix the totals come from the serve/request stderr lines and the DONE lines are not parsed at all.
Doc-only, in the very function whose data source changed - worth the one-word fix whenever the file is next open.

**NIT-2** `tools/test_drafter_vram.py` ends without a trailing newline (the diff's "\ No newline at end of file").
Cosmetic.

**NIT-3** `REPORT-ds4-dspark-1214-cal.md`'s "Tests run" table still carries the pre-fix counts (13 for
`test_drafter_pack_gguf`, 12 for `test_dspark1214_arms`) while HEAD's modules run 14 and 16; FIX-REPORT.md carries
the updated counts, so the pair reconciles - but the REPORT's §3/§4 prose was updated by the fix commits while its
table was not, so a reader of the REPORT alone sees stale numbers. Doc-only.

## 6. GPU owed to the manager (none run here; the FIX-REPORT's list, re-stated)

1. The real conversion: `python tools/ds4/drafter_pack_gguf.py --dflash <the real dflash gguf> --list` (expect 0
   UNMAPPED), then the real conversion + pack (setup's `ds4_1214_drafter_step` does both).
2. The embed/head order confirmation: `python tools/ds4/dspark_ref.py --dump <dump> --shards <1017 drafter shards>
   --pack <the pack> --head` - settles the `markov_w1`/`markov_w2` pair (REPORT open question 1; a scramble would
   show first in the arms' OFF/ON answer agreement).
3. The exact VRAM budget: `python tools/ds4/drafter_vram.py --dspark <model>/dspark/dspark.json --vram-cap 32`.
4. **The six arms** (UNBLOCKED - HIGH-1 fixed, baseline decided): `./tools/card_tests/dspark1214_arms.py <config>
   --port 8091 --draft-env SAGUARO_DS4_DRAFT_VRAM=32 SAGUARO_DS4_DRAFT_COST=1` - 1/2/4 chats x none/on, then the
   same without `--draft-env`; the acceptance / tok-s / drafter-VRAM / CPU-lane figures per arm are the plan's
   -28 %-vs-1017 answer. The speed calibration (`./saguaro.sh --config <cfg> --speed-calibration`) measures the
   solo none-vs-on figure.
5. The optional A/Bs: `SAGUARO_DS4_MARKOV_Q8=1`, `SAGUARO_DS4_DRAFT_DEV`/`SAGUARO_DS4_DRAFT_GPU`,
   `SAGUARO_DS4_ROUND_LOG`.
6. The standing CUDA sm_75 build precondition (this branch changes no engine source either).

## Disclosed

* Second-pass review: the first pass (`55be43b917`, FIX-FIRST) is part of the diff and its five findings are the
  ones fixed by `b3012f4bf0` / `0ce1cc2606` / `adafceb3b3` / `8a6c71ddde` / `a7fcdf3c7b`; I re-verified each fix
  against the tree (§1) rather than taking FIX-REPORT's word, and re-ran every module the diff touches (§4).
* No GPU test run or needed: the geometry, the measure path and the log parsing are CPU-side facts; every card-side
  figure is bounded in the reports and turned into a tool or a manager item (§6). No engine, no CUDA/HIP binary, no
  `nvidia-smi` load (stubbed), no server started.
* Worked unattended: no questions asked; relative paths only; no `cd`, no `git stash`, no `git add -A`, no
  sub-agents; scratch files (none needed beyond the test runs' own `TMPDIR=scratch` temp dirs) under `scratch/`.
* REVIEW-RESULT.md the only file written and committed (named path, force-added past the shared `info/exclude` that
  names it - the `55be43b917` precedent); no attribution lines.