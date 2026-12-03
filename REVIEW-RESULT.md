# REVIEW-RESULT - Q36-P3 (pause / priority mid-answer), q36 engine
MERGE-WITH-NITS

Review of `git diff ba4ba0aad..HEAD` (commits `caf740982`, `7d88e2b42`, `6c586adc6`, `30088d203`, `de8bbecf0`)
against `PLAN-q36-p3-pause.md` / `REPORT-q36-p3-pause.md`. Reviewer ran the CPU tests only; no GPU was touched.
No code was edited by this review; `scratch/` holds the build logs and test output.

## Findings (by severity)

No HIGH/MED findings. Two LOW, several INFO.

**LOW 1 - QUIT can lose its condition-variable wake-up** (`engines/qfn/src/qwen35/q36_engine.cu:3727` +
wait predicate `:3743`). The stdin reader does `quit.store(true); cv.notify_one();` without holding `mu`, while
the main loop evaluates the new `quit.load()` term inside `cv.wait(lk, pred)` under `mu`: a QUIT landing between
the predicate evaluation and the park is never announced and the wait is not re-checked. Consequence is bounded:
`serve/server.py` `close()` (`serve/server.py:2763-2794`) never closes a `line` engine's stdin (`_ik2_eof` is
ik2-only, `serve/server.py:1827-1834`), so a missed QUIT idles the engine until `SAGUARO_ENGINE_QUIT_S` (50 s)
and then SIGKILLs it with the "did not end within 50 s" log - not a data issue, and not worse than the pre-P3
outcome (every idle QUIT used to end that way), so it does not gate the merge. Fix: take `mu` (a
`lock_guard`) around the store+notify, as the eof path already does correctly at `:3732-3734`.

**LOW 2 - control-prefixed junk is silently swallowed, and a test comment says otherwise**
(`engines/qfn/src/qwen35/q36_engine.cu:3761-3764`). The queued-line branch swallows any line with a
`PAUSE`/`RESUME` prefix, including the shapes `q36_serve_wire.hpp:44-46` deliberately declines
(`PAUSEME`, `PAUSE x`, `PAUSE 12x`): those stay ordinary (correctly queued by the reader) and then get no
answer at all. The real drivers never write such lines (`serve/server.py:2744-2750` only ever writes the four
classified shapes), so this is behaviourally safe - but `engines/qfn/src/qwen35/q36_serve_wire_test.cpp:59`
still claims "a wrong line goes to the queue, the loop answers ERR as before", which the loop no longer does
for these prefixes. Tighten the swallow to the intercepted shapes, or fix the comment; entry 17's honest-ERR
wording in `docs/DIVERGENCE.md` still holds for SAVE/RESTORE/PARK/UNPARK/ELASTIC, which is what it now claims.

**INFO 3 - the always-on `RESUME` line shifts the batch driver's first-chunk read-rate math for q36**
(`engines/qfn/src/qwen35/q36_engine.cu:3553` vs `engines/qfn/serve/server.py:3129-3132, 3136-3140`, and the
extracted copy `serve/qfn_engine.py:2691`). The nested batch driver does `read_to = reused` from RESUME and
computes each chunk as `PP done - read_to`, assuming the cumulative PP that Flash-Next prints; q36's PP
`done` counts only the fresh segment (`:3559`), so after a reused base the first chunk computes negative and
the #481 silence extension is skipped for that one chunk (the `chunk > 0` guard; later chunks and the
P125x `reused` figure - the whole point of the line - are right). Cosmetic, batch-only.

**INFO 4 - `ControlHit.keep/.all/.rid` are parsed but unused by the engine**
(`engines/qfn/src/qwen35/q36_engine.cu:3719-3727` reads only `kind`). Intentional and documented
(`q36_serve_wire.hpp:27-31`): the engine has one control-lines request at a time and says no `multi=`, so a
tagged `STOP/PAUSE <rid>` cutting that request is the family rule, and `keep` is the keep q36's STOP already
gives. The unit test still pins all four shapes.

**INFO 5 - two analyzed-and-correct races, recorded for completeness.**
(a) A PAUSE arriving between `stop.store(false)`/`paused.store(false)` and `ctl_req.store(true)`
(`q36_engine.cu:3518-3523`) is swallowed and the fresh request runs to its end - a nanosecond window, and the
slice treats the normal DONE as an early completion like every engine's. (b) The token emitted at the cut is
printed before the stop check (`:3648-3657`) and is not pushed to the session's held tokens, so the resume
re-reads exactly one token (`match_len` `:3404-3413`) - that IS the driver's documented "continues with one
token to read" shape (`serve/server.py:2740-2743`) and is what makes the temperature-0 resume identical.

## The brief's checks

- **Correctness** - the cut lands through the pre-existing `stop` flag at the same boundaries a STOP used to
  (`:3569` per chunk, `:3655` per token, `spec_step` watches `&stop` `:3661`); PAUSE differs only by the
  `paused` note (`:3591-3595`, `:3697-3699`, both stderr) and is armed only while the control-lines request is
  in flight (`ctl_req` guard `:3522-3523`, released on every exit). Reader intercepts STOP/PAUSE/QUIT out of
  band and never queues or answers them (`:3715-3727`), so the P01 review's out-of-step ERR cannot return. No
  bug found in the cut/keep/resume accounting (see INFO 5b; the MTP-draft-stretch re-read is report open
  question 4 - correct, slower, same as STOP's).
- **Feature OFF byte-identical** - the server side is byte-identical (empty diff for `serve/server.py`,
  `engines/qfn/serve/server.py`, `serve/qfn_engine.py`); every server behaviour is word-gated
  (`"pause" in f[2:]` `serve/server.py:1724`, `keepread` `:1739-1741`, PAUSE writes `:2739-2752`, cut gates
  `:6611/6646/6687/6697`), so any other engine and any older q36 binary run the old paths. For the q36 engine
  itself there is no runtime OFF switch (READY words are the switch - stated in `docs/DIVERGENCE.md` entry 18
  and report open question 5); the always-on additions are the two READY words and the `RESUME <n>` line, and
  every reader that can see q36 stdout already parses RESUME (`serve/server.py:1949-1961` multi-route,
  `:2439-2441` solo, `serve/qfn_engine.py:1603` `_control`, `:2691` solo; P124b's continue line `:6577-6596`
  is what the engine figure feeds).
- **Locks / threads / stdout** - no new lock is ever taken on the control-line path (atomics only), no nested
  acquisition anywhere, the reader thread writes nothing to stdout, and every stdout/stderr line is written
  whole by the main loop thread (`:3711-3735` vs `:3553-3560`); the paused notes are single stderr fprintfs.
  Only the QUIT wake-up nit above (LOW 1).
- **Generated file** - `serve/qfn_engine.py` is not in the diff; re-running `tools/saguaro/extract_qfn_engine.py`
  reproduced it exactly (`git status` empty afterwards).
- **Tests exercise the change** - `q36_serve_wire_test` runs the real `classify_control_line` the reader calls;
  `Q36PauseWords` drives the REAL `StrataEngine` start loop (words -> can_stop/can_pause/keeps_stopped_read/
  multi, plus the bare-`stop` regression) and pins the engine source's shapes; the cut itself (token/chunk
  boundary, text identity on resume) is only reachable with a model and is the card gate
  (`tools/card_tests/pause.py --mode answer|read`, which requires the `pause` READY word and the
  `prompt read continued` figure this change supplies).
- **Paths / secrets** - the diff adds no absolute paths outside the repo, no secrets (grep over the full diff);
  the only absolute paths are the venv python in report commands. Commits: 5 commits, one per plan step,
  correct author, no Co-Authored-By / Claude-Session / Assisted-by trailers.
- **P2 merge-safety** - engine edits stay inside `Serve` (READY line, reader, `request` guards/notes, `run`
  dispatch); the SAVE/RESTORE/PARK/UNPARK and ELASTIC refusals stand untouched (`:3765-3775`).

## CPU tests run by this review (all pass)

| # | What | Result |
| - | ---- | ------ |
| 1 | `g++ -std=c++20 -Wall .../q36_serve_wire_test.cpp` + run | all checks passed (no warnings) |
| 2 | `g++ -std=c++17 -I engines/qfn/include .../sampling_test.cpp` + run | 269 checks passed |
| 3 | `.../.venv/bin/python -m unittest serve.test_new_engines_ui` | OK - Ran 48 (Q36PauseWords 2) |
| 4 | `-m unittest tools.test_rename_upstream` | OK - Ran 37 |
| 5 | `-m unittest tools.test_check_pre75` + `tools/check_pre75.py` | OK - Ran 9 / exit 0, 167 sources |
| 6 | `-m unittest tools.test_hip_compat` + `tools/check_hip_compat.py` | OK - Ran 5 / exit 0 |
| 7 | `tools/run_qfn_serve_tests.py test_q36_config` | OK - Ran 4 |
| 8 | `tools/run_qfn_serve_tests.py test_family_name` | OK - Ran 3 |
| 9 | `tools/run_qfn_serve_tests.py test_model_card_sampling` | OK - Ran 6 |
| 10 | `tools/saguaro/extract_qfn_engine.py` | `serve/qfn_engine.py` byte-identical, `git status` clean |

The check_hip_compat `<string>:1: SyntaxWarning` reproduces here and is NOT from this diff: it is emitted by
the checker's own `eval` (`tools/check_hip_compat.py:156` under `ptx_in_hip`, which scans only the top-level
`src/` - a directory this diff never touches), as the report states.

## Left for the manager (GPU - not run here)

- Builds: sm_75 (CUDA 12.x; CUDA 13 lacks Pascal per P01), sm_61, HIP; `q36_engine.cu` compiles for the first
  time there (the two checkers above were the CPU screen). Run `ctest` there: `q36_serve_wire_test` and
  `qwen35_sampling_test` are registered for CUDA/HIP builds (`engines/qfn/CMakeLists.txt:1631-1640`).
- `tools/card_tests/pause.py CONFIG --mode answer` and `--mode read` - the P3 gate; `read` on a SOLO config
  (no `parallel`/`--batch`) until report open question 1 is briefed.
- `end_marker.py` + `health.sh` on the same config (READY grew two words; every read now leads with RESUME).
- `saguaro-qfn --families` + `tools/qwen35/q36_lgcmp.py` KL/top-1 before/after (wire-only change expected).
- Note (report open question 2): `tools/card_tests/cardrun.py:64` `family_of()` does not know the `q36` exe
  names; pause.py does not need it, later card tools might.
