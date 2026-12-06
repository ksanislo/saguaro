# REVIEW-RESULT — a9-deletions-2 continuation (PLAN item 1, the source-text test sweep)

Verdict: **MERGE-WITH-NITS**

Scope reviewed: `git diff 756c4a96062a6f233a8e02199073f8787bdc3476..HEAD` — 6 commits (`e3bcb07dd`,
`06926f42d`, `df9604b81`, `e57678194`, `5f74bbd71` test edits, `3bcd9c2af` the report), checked against
PLAN-a9-deletions-2.md (HANDOFF item 1's per-file rule) and REPORT-a9-deletions-2.md. Reviewer ran all eleven
plan-named test modules CPU-only (below); worktree clean before and after.

## Findings

### Nits

1. **Stale test name** — `tools/test_setup_qfn.py:2166`: `test_the_setup_fit_step_and_check_call_it` still says
   "and_check", but e3bcb07dd removed the `maya.main` `--check`-branch coverage (the call it pinned lives at
   `saguaro.py:13702`); the test now exercises only the setup fit step (`saguaro.py:10333`). The docstring
   (lines 2167-2169) states the removal honestly, so this is cosmetic — rename or split when convenient.

### Observations (plan-sanctioned deletions; no action required, recorded for the record)

2. **The batch driver's attach site is now pinned by no test.** `serve/qfn_engine.py:1062-1063`
   (`err.exit_code = self.proc.returncode` / `err.lines = start_log_tail_lines(log, log_start)`) lost its
   source-text pin in e57678194. What remains is genuine behavioural coverage of the pieces around it:
   `start_log_tail_lines` is imported and called off a real log file
   (`tools/test_crash_trace_page_parity.py:178-194`, traced correct against `serve/qfn_engine.py:457-475,524-531`),
   and the consumer side (`LoadState.fail` reading the fields, `serve/server.py:10346-10363`) is covered both by
   the new import-based test (`tools/test_crash_trace_page_parity.py:196-217`) and end-to-end by
   `serve/test_load_crash.py:141-151`. If the two attach lines were ever dropped, the crash page would silently
   lose the engine's log lines without any test failing. Low risk; the plan's "delete where there is no cheap
   seam" rule sanctions it and commit e57678194 carries the note.
3. **Three deleted UI pins have no behavioural replacement anywhere.** serve/test_server.py (06926f42d): the
   `sidebar.js` model-label, `chat-view.js` title and `chats.js` `max_text_file` pins (old lines ~2010-2015,
   ~2128-2130) are gone; the server side stays covered (`/health` `model_label` assertion kept in
   `test_the_model_shown_model_first`, and `serve/test_server.py:2122` for `max_text_file`), but the client reads
   (`serve/web/chats.js:648-649` etc.) are unpinned — test_server has no Node harness and test_new_engines_ui does
   not cover those three strings. A UI-label regression in those files would now be caught only by eye. Same for
   the dropped five-file `maya-ik2`/`build/maya-hy4` absence loop and the `{IK2_SHOWN}` / `model_pull.py` phrase
   pins in tools/test_docs_new_engines.py (5f74bbd71; the docs-page checks at lines 116-126 stay). All four are
   exactly what the plan's per-file rule allows ("else delete the assertion and add a one-line note in the
   commit"), and every commit message and docstring carries the note.
4. **Report wording, cosmetic** — REPORT-a9-deletions-2.md §2 says the only remaining `.py`/`.js` source-text reads
   are "the three deliberately kept": only the `preact.js` licence pin (`serve/test_dashboard.py:936-938`) is a
   specific-file read; the other two (`serve/test_dashboard.py:922-934` rglob scan,
   `serve/test_new_engines_ui.py:945-949` glob scan) are directory-wide scans, robust to moves as the report says.
   §4 open-question 1 states this correctly; the §2 phrasing is just loose.

## Verified clean (the brief's checklist)

- **Diff scope / feature OFF:** the diff touches only the five test files and REPORT-a9-deletions-2.md — no
  production code, no `serve/web/*`, no generated file. Feature-OFF behaviour is trivially byte-identical.
- **Generated file:** `serve/qfn_engine.py` is untouched by the diff (still hand-owned source, header
  `serve/qfn_engine.py:3`); `tools/saguaro/extract_qfn_engine.py` untouched. The new tests import it, never
  regenerate it.
- **Correctness of the replacements:** each replacement traced against the real implementation —
  `EngineStartFailed` fields (`serve/server.py:921-929`: bare case gives `None`/`[]`, kwargs case carries them),
  `LoadState.fail`/`crashed` (`serve/server.py:10346-10363`: int-code gate, getattr lines, plain `RuntimeError`
  → not crashed), `start_log_tail_lines` happy path and `None`-log case (`serve/qfn_engine.py:457-475,524-531`),
  `saguaro.__doc__` is the `--help` description the old source read extracted (`saguaro.py:13306`
  `description=__doc__`; the AMD phrase is in the docstring), the driver facts test really drives the real
  `_pump` (`serve/test_dashboard.py:567-603`), the Node About test renders the real `About()` with an adversarial
  engine-version state (`serve/test_dashboard.py:1830-1864`), the `loadSwapModels` Node tests pin the only fetch
  being `/running` (`serve/test_dashboard.py:1321-1354`), the vision tests assert the engine process's exact
  argv/env (`serve/test_server.py:2793-2850`, covering the dropped `IK2_VISION_GIB` server.py pin), and the memlock
  flow test asserts the warn line off `SetupFlow().setup` (`tools/test_setup_qfn.py:2166-2178`).
- **Locks / threads / stdout:** the new test code starts no threads, acquires no locks (`LoadState._log_lock` is
  not touched by `fail()`), and prints nothing. The newly imported modules are import-safe: `serve/server.py`
  (stdlib + serve submodules only, `if __name__ == "__main__"` guard at :11969), `serve/qfn_engine.py` (imports
  `strata_control`, no import-time threads or prints), `saguaro.py` (guard at :13751). No stdout-interleaving
  surface; modules run one at a time.
- **Tests really exercise the change:** yes — the replacements call real code (verified by reading the
  implementations above and by the green runs); no `inspect.getsource` remains in any of the eleven files (the
  only hit is a docstring mention at `tools/test_setup_qfn.py:2168`). The six no-change modules carry no
  `.py`/`.js` source-text pins beyond the two documented kept scans (statically swept; all re-run green below).
- **Paths / secrets:** no absolute paths in any code change (the report's prose mentions `/data/llm/...` and the
  venv path only to describe the environment); no secrets. Temp files go to `scratch/` inside the repo
  (`tools/test_crash_trace_page_parity.py:188-190`; `scratch/` is gitignored, `.gitignore:22`).
- **Commit hygiene:** one commit per edited file (verified with `git log --name-only`), clean messages, no
  Co-Authored-By/Claude-Session/Assisted-by trailers. The report commit force-added `REPORT-a9-deletions-2.md`
  against the `.git/info/exclude` convention and disclosed it in the message — consistent with the repo's
  long-standing exclude list. The report's branch-state claims check out: merge `e8fe38481` and pushed head
  `40c82f3e3` are ancestors of HEAD, and `ref/` holds exactly what §4 says (glm/ling/load.py + the emptied
  `ref/upstream-llama.cpp/` with README only, from `0d31ba516`).

## Test runs (this review — CPU-only, `CUDA_VISIBLE_DEVICES=` empty, house venv, one module at a time)

All eleven plan-named modules; every count matches REPORT-a9-deletions-2.md §3 exactly (logs in `scratch/review_*.log`):

| module | result | report claim |
|---|---|---|
| tools.test_setup_qfn | 187 OK (1 skip) | 187 OK (1 skip) |
| serve.test_server | 223 OK | 223 OK |
| serve.test_dashboard | 101 OK | 101 OK (102 → 101, −1 removed method) |
| tools.test_crash_trace_page_parity | 8 OK | 8 OK |
| tools.test_docs_new_engines | 7 OK | 7 OK |
| tools.test_setup_qwen4 | 95 OK | 95 OK |
| serve.test_new_engines_ui | 46 OK | 46 OK |
| serve.test_priority | 101 OK | 101 OK |
| tools.test_setup_ik2 | 69 OK | 69 OK |
| tools.test_setup_hy4 | 35 OK | 35 OK |
| serve.test_turbo | 24 OK | 24 OK |

The five edited modules' pre-edit baselines are corroborated by the coder's `scratch/base_*.log` (187/223/102/8/7,
all OK), and the dashboard method count 102 → 101 was verified directly. `serve/test_load_crash.py` (not a
plan-named module) was read, not run, to confirm the coverage claims in observations 2 and above.

## GPU tests left to the manager

None. This plan requires no GPU tests; nothing in the diff exercises a GPU, and this review ran no CUDA/HIP
binary, no engine and no nvidia-smi. The one compiled fixture in `tools/test_crash_trace_page_parity.py` (a host
C++ SIGSEGV smoke, pre-existing, unchanged) is CPU-only.