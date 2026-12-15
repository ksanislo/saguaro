# FIX-REPORT.md - REVIEW-RESULT.md's findings, fixed (ds4-dspark-1214-cal)

Review: REVIEW-RESULT.md (verdict FIX-FIRST: HIGH-1 the arm tool cannot produce its figures on a real box;
MEDIUM-1 the OFF baseline is not the plan's "without it"; NIT-1/2/3). This run fixed **all five findings, one
commit each**: HIGH-1 `b3012f4bf0`, NIT-1 `0ce1cc2606`, MEDIUM-1 `adafceb3b3`, NIT-2 `8a6c71ddde`, NIT-3
`a7fcdf3c7b`. The review's two open decisions were taken as follows: the fix direction is the review's own
(parse the stderr serve lines that ARE in the log, gate the natural stop on the HTTP answers' `finish_reason`,
re-pin the tests) plus `GET /metrics`' `gpu_map` for the VRAM bytes the log cannot carry; the baseline is
`none` (not even loaded - the plan's "without it", the engine calibration's own), now the tool's default.
Everything CPU-only, inside the worktree: no GPU, no engine, no CUDA/HIP binary, no `nvidia-smi` load, no
server started; `TMPDIR=scratch` on every run. The plan names no test modules, so the modules the fixes touch
were run one at a time (the house convention): `tools/card_tests/test_dspark1214_arms.py` **16 OK**,
`tools.test_drafter_pack_gguf` **14 OK**; `dspark1214_arms.py --help` rc 0; `py_compile` clean on every changed
file. The review's own log simulation re-run against the fixed parsers
(`scratch/fix_high1_logsim.py`, from `scratch/review_logsim.py`'s lines): single p1 answered, 150/600 at
64.0 tok/s; parallel p2 answered, 270/1100; grade PASS.

## HIGH-1 - the arm tool read DONE/DP/VRAM-panel lines that never reach engine.log - FIXED

Commit `b3012f4bf0` (`tools/card_tests/dspark1214_arms.py`, its test module, REPORT §3/§4).

* `parse_facts` now parses only the engine's **stderr** lines - what a real `engine.log` holds: the single
  path's serve line (`src/ds4/ds4_main.cpp:2571`: prompt / generated / decode ms) and, when drafts were offered,
  its kept line (`:2579`: "drafts X of Y kept (DSpark A of B)" - the DSpark split from the prompt lookup's); the
  multi path's per-request line (`:2925-2932`: the same figures plus "drafts X of Y kept, DSpark A of B"); the
  load's cap line (`ds4_model.cu:9593`); each request's CPU-lane line (`:2584`, single path,
  `SAGUARO_DS4_DRAFT_VRAM` set); and the refusal (`:5627-5629`). `SERVE_RE`/`REQ_RE` replace `DONE_RE`/`DP_RE`/
  `VRAM_RE` - those matched the engine's stdout lines, consumed in-process by `serve/server.py`'s `_pump`
  (`:2011-2033`, `_route` `:2056-2106`) and never written to the log (the engine starts `stdout=PIPE,
  stderr=log`, `serve/server.py:1804-1805`; the repo's own `burst_edit_ab.py` commit `15c1fa1148` records it).
* The natural-stop gate is the HTTP answers' `finish_reason` (`cardrun.answer_of`, which `run_arm` already
  collected) plus one serve/request line per answer asked - not a DONE line's finish field.
* The drafter's VRAM bytes - the one figure the log cannot carry, the panel line being stdout - come from
  `GET /metrics`' `gpu_map` (`vram_from_metrics` / `metrics_vram`): the server's own copy of the panel (its
  `_vram_line`, `serve/server.py:2042-2052`, holds the engine's VRAM stdout lines in-process). A dead `/metrics`
  degrades to no VRAM figure in the evidence line - never a gate.
* `run_arm` reads the log through `read_log_settled` (bounded wait for the serve lines: the engine writes its
  stderr line right after the stdout DONE the server routes to the HTTP answer, so the reply can in principle
  land first) and fetches `/metrics` before `srv.stop()`.
* The 12 CPU tests pinned the wrong contract (synthetic logs embedding the stdout lines): re-pinned on logs
  shaped like the real ones - stderr-only `single_log`/`parallel_log`, the unnatural stop through the answers'
  `finish_reason`, the VRAM check as `vram_from_metrics` over a metrics dict, plus a new no-draft-lines case
  (the `--dspark none` arm: nothing offered). 13 OK at this commit, 16 after NIT-1's.
* REPORT §3/§4's figures prose updated to the same sources (the first version's claim to read the DONE/DP lines
  and the panel was false on a real box).

## NIT-1 - grade() hardcoded off/on and ignored --drafting-list - FIXED

Commit `0ce1cc2606` (`tools/card_tests/dspark1214_arms.py` + its tests).

* `grade()` now walks every mode of `--drafting-list` per parallel count: the `on` arm carries the drafting
  gates (loaded, offered > 0, no refusal), every other mode carries the "offered no DSpark drafts" gate (named
  with its own mode), and the first mode is the baseline each of the rest is compared against (a single-mode run
  prints each arm's line on its own). The `none,on` baseline the stock config itself writes
  (`saguaro.py:9448-9449`) grades instead of failing spuriously, and a longer list (`off,on,none`) no longer
  pays server starts for arms nobody grades.
* Tests: the `none,on` pair grades PASS; a longer `none,off,on` list grades every arm (the baseline's line vs
  off AND vs on); a missing arm still fails.

## MEDIUM-1 - the default OFF arm loaded the drafter; the baseline is now `none`, and the report says so - FIXED

Commit `adafceb3b3` (`tools/card_tests/dspark1214_arms.py`, REPORT §4).

* `--drafting-list` defaults to `none,on`: `--dspark none` does not load the drafter at all
  (`ds4_main.cpp:5389`, "none: not even loaded"), while `off` keeps the mtp blocks and their ~2.5 GB VRAM with
  speculation off (`ds4_model.cu:4959`, `:4884-4888`) - so `none` is the plan's "without it" (the -28 %-vs-1017
  reference) and the engine's own speed calibration's baseline (`tools/calibrate_ds4.py:111` compares none vs
  on). The `off` baseline would have carried the drafter's footprint and underestimated its gain by the
  drafter's own VRAM pressure on the trunk's experts.
* The tool's docstring and `--drafting-list` help say the engine tells the two apart and which baseline each
  measures; `off` still runs when the list carries it (the loaded-but-idle footprint is visible there).
* REPORT §4 gains the disclosure bullet (none vs off, with the engine's line cites), its schedule and PASS
  prose and the GPU list's item 4 now read `none/on`.

## NIT-2 - REPORT §1's "read as SAGUARO_DS4_DRAFT_VRAM or DS4_DRAFT_VRAM" - FIXED

Commit `8a6c71ddde` (REPORT §1's table row).

* The row now names the prefixed spelling only: `saguaro_env("DS4_DRAFT_VRAM")` reads `SAGUARO_DS4_DRAFT_VRAM`
  and nothing else (`include/maya/platform/saguaro_env.hpp:10-12`: "and only that (no bare DS4_* / HY4_*
  fallback)"; the read at `ds4_model.cu:8807`), and notes that the engine's own comment at `:8799` ("or
  DS4_DRAFT_VRAM") is not what the read takes. Nothing functional broke - the arm passes the prefixed spelling -
  the report was just inaccurate about pre-existing engine behaviour.

## NIT-3 - the empty-trunk crash was unworded (IndexError) - FIXED

Commit `a7fcdf3c7b` (`tools/ds4/drafter_pack_gguf.py` + its test module).

* `geometry()`'s trunk path now checks the glob and raises a worded `SystemExit` naming the folder and what
  `--trunk` wants ("the trunk folder holds no .gguf file"), the module's own refusal shape (as `convert()`'s
  architecture check) - instead of the bare `IndexError` step 1's fix left. Pre-existing shape, minimal fix,
  as the review said. Test: an empty `--trunk` folder's conversion is refused with "holds no .gguf" in its
  words - `tools.test_drafter_pack_gguf` 14 OK (the 13 prior + 1 new).

## Not fixed (out of this diff's scope, with reasons)

* `tools/card_tests/dflash_vs_mtp.py:89-113` carries the same latent defect HIGH-1 names (it parses the
  engine's stdout DONE lines out of `engine.log`) - the review itself marks it out of scope (a pre-existing
  ancestor of the base; the new tool copied its pattern, and `burst_edit_ab.py` shows the correct one beside
  it). The arms tool no longer shares the pattern; fixing the old tool is a separate change for the manager to
  schedule, not something to slip into this branch's fix run.

## Tests run (CPU only, one module at a time, `TMPDIR=scratch`)

| module | result |
|---|---|
| `python3 tools/card_tests/test_dspark1214_arms.py` | **Ran 16 tests, OK** (the 12 prior re-pinned on real-shaped logs + the none/on and longer-list grades; 13 at the HIGH-1 commit) |
| `python3 -m unittest tools.test_drafter_pack_gguf` | **Ran 14 tests, OK** (the 13 prior + the empty-trunk refusal) |
| `python3 tools/card_tests/dspark1214_arms.py --help` | rc 0 |
| `python3 -m py_compile` on the four changed files | clean |

No other module was run: the fixes touch only the two above (the other three of the branch's modules -
`tools.test_ds4_drafter`, `tools.test_setup_ds4`, `tools.test_drafter_vram` - are unchanged by this run, and
the review re-ran all of them green at `55be43b917`).

## GPU list owed to the manager (re-stated; item 4 UNBLOCKED)

1. The real conversion: `python tools/ds4/drafter_pack_gguf.py --dflash <the real dflash gguf> --list` (expect 0
   UNMAPPED), then the real conversion + pack (setup's `ds4_1214_drafter_step` does both).
2. The embed/head order confirmation: `python tools/ds4/dspark_ref.py --dump <dump> --shards <1017 drafter
   shards> --pack <the pack> --head` - settles the `markov_w1`/`markov_w2` pair (REPORT open question 1).
3. The exact VRAM budget: `python tools/ds4/drafter_vram.py --dspark <model>/dspark/dspark.json --vram-cap 32`.
4. **The six arms** - `tools/card_tests/dspark1214_arms.py` - HIGH-1 fixed (`b3012f4bf0`), baseline decided
   (`none,on` default, MEDIUM-1/NIT-1): run them with and without `--draft-env`
   (`SAGUARO_DS4_DRAFT_VRAM=32 SAGUARO_DS4_DRAFT_COST=1`). What to expect on the box: the acceptance / tok/s /
   drafter-VRAM / CPU-lane figures per arm, the OFF (`none`) arm's answers as the "without it" reference.
5. The optional A/Bs the arm's `--draft-env` carries: `SAGUARO_DS4_MARKOV_Q8=1`,
   `SAGUARO_DS4_DRAFT_DEV`/`SAGUARO_DS4_DRAFT_GPU`, `SAGUARO_DS4_ROUND_LOG`.
6. The standing CUDA sm_75 build precondition (this run changes no engine source either).

Fixes ran unattended: no GPU touched (no CUDA/HIP test binaries, no engine, no `nvidia-smi` load), relative
paths only, nothing outside the worktree, scratch files under `scratch/` (`fix_high1_logsim.py`, the test logs);
`FIX-REPORT.md` force-added past the shared `info/exclude` that names it (the house way, as REVIEW-RESULT.md and
this branch's REPORT were); no attribution lines.