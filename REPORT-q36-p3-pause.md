# REPORT - Q36-P3 (pause / priority mid-answer), q36 engine

Base: `saguaro/q1-q36-p01-text` (its head `ba4ba0aad`). Plan: `PLAN-q36-p3-pause.md`;
design: `ref/ROADMAP-qwen36-35b.md` §P3. Run unattended, CPU only, no GPU touched
(no CUDA/HIP binary run, no engine, no nvidia-smi), nothing downloaded. Everything
inside this worktree; temp files and command output under `scratch/`.

## Bottom line

The q36 driver took the pause wire the other engines use. Its serve loop now answers
`READY <ctx> stop pause keepread`, so the shared server's fair slices and R122
priority preemptions (serve/server.py `Service._sliced`) cut its requests on this
word: a `PAUSE` ends the request on the control lines where a STOP ends it - at the
next token of the answer, at the next chunk of a prompt read - and the state stays
with it (the answer at the token it wrote, the read at its last whole chunk), so a
paused low-priority answer resumes with the text it would have written (temperature
0) and a paused read keeps what it read; the read's own `RESUME <reused>` line carries
the figure the server logs in its "prompt read continued" line (P124b). `QUIT` ends
the engine after the request in flight (every driver's close writes STOP + QUIT; the
engine used to idle until the grace killed it). The card gate -
`tools/card_tests/pause.py --mode answer` and `--mode read` - is the manager's, on
a card.

How each driver reaches the cut (both verified by reading, one exercised on CPU):

* **line driver** (`serve/server.py`'s `StrataEngine` - the driver a `saguaro-q36`
  exe config gets, `engine_kind`: "line"): the READY words are the gate - `pause`
  sets `can_stop/can_pause` (`serve/server.py:1723-1724`), `keepread` sets
  `keeps_stopped_read` (`:1739-1741`, saguaro-ds4/hy4's P124u shape); the slices then
  write `PAUSE` / `PAUSE keep` (`:2739`). The engine's stdin reader intercepts the
  control lines out of band and arms the cut on the request holding the control
  lines. This is the path the P01 review left open ("RESUME answered with the verb
  PAUSE", finding 2) - the refusal is gone.
* **batch driver** (`serve/qfn_engine.py`'s `StrataEngine` under `QfnEngine`, a
  `saguaro-qfn` + q36-file config): `QfnEngine.pause()` is Flash-Next's no-op (slots
  admit and yield themselves), so answers cut by STOP / BSTOP as Flash-Next's do -
  q36's STOP already keeps the conversation at the token it reached and books the
  same figure the driver's `slot_held` computes (`prompt + out[:-1]`), and its
  `RESUME` line feeds the driver's `_control` (`engines/qfn/serve/server.py:2048`) so
  the continue line names the engine's real figure. Solo (`no --batch`) reads cut by
  the same STOP (`keeps_stopped_read and not batch`, `serve/server.py:6635-6640`).

Flash-Next's bits are untouched: no shared driver edit, no INFO word q36 cannot keep
(`layer_pause` / `slot_keepread` are still not said), and `serve/qfn_engine.py` was
re-extracted and is **byte-identical** (`engines/qfn/serve/server.py` unchanged, so
nothing was owed).

## What changed (commits, newest first)

1. `30088d203` **P3 test** - `serve/test_new_engines_ui.py`: `Q36PauseWords`, the
   ds4 parity test's shape: the READY printf, the reader's classify, the
   control-line-only arm, the `RESUME` line, the two paused notes and the wire's
   shapes asserted against the sources, plus the words driven through the real
   line-driver start loop (`stop pause keepread` -> `can_stop`/`can_pause`/
   `keeps_stopped_read`, `multi` 0; a bare `stop` line promises nothing).
2. `6c586adc6` **P3 docs** - `docs/DIVERGENCE.md`: entry 18 (what/why/where/switch/
   gain; entry 17's refusal list loses PAUSE/RESUME); `CHANGELOG.md` 1.2.9 note for
   the step (the family stays marked not-yet-offered-by-the-setup).
3. `7d88e2b42` **P3 engine** - `engines/qfn/src/qwen35/q36_engine.cu`: READY
   `stop pause keepread`; stdin reader classifies STOP / PAUSE [keep] [rid] / QUIT
   and arms them out of band (never queued, never answered on stdout - the P01
   review's out-of-step-ERR shape cannot come back); PAUSE cuts the control-line
   request at its next token / chunk and keeps the state, `DONE ... cancel` as a cut
   did, the paused note to stderr; every control-line read says `RESUME <reused>`
   before its first PP; QUIT ends the loop after the request or window in flight;
   the loop's PAUSE/RESUME refusal branch became a silent swallow (defensive).
4. `caf740982` **P3 engine 1/2** - `engines/qfn/src/qwen35/q36_serve_wire.hpp` (pure
   classification, `src/ds4/ds4_serve_wire.hpp`'s shape, host-only) +
   `q36_serve_wire_test.cpp` (CPU) + its `engines/qfn/CMakeLists.txt` registration
   beside `qwen35_sampling_test`.

## Files touched

- `engines/qfn/src/qwen35/q36_serve_wire.hpp`, `q36_serve_wire_test.cpp` (new)
- `engines/qfn/src/qwen35/q36_engine.cu` (serve loop only: READY words, stdin reader,
  `Serve::request`, `Serve::run`, three members, comments)
- `engines/qfn/CMakeLists.txt` (one CPU test registration)
- `serve/test_new_engines_ui.py` (new test class + docstring line)
- `docs/DIVERGENCE.md`, `CHANGELOG.md`

No file outside this worktree was read or written. `serve/qfn_engine.py` was **not**
touched by hand: `engines/qfn/serve/server.py` needed no change (its `_control`
already reads `RESUME`; its READY parse ignores extra words), and re-running
`tools/saguaro/extract_qfn_engine.py` reproduced `serve/qfn_engine.py` exactly (git
porcelain empty). `serve/server.py` (the shared server) needed no change either: the
pause machinery was there since R122 - it only ever refused q36 because the engine
said no words. Engine changes stay in the pause path (the dispatch, the reader, the
READY line) so P2's save/restore work merges cleanly; the SAVE/RESTORE/PARK/UNPARK
and ELASTIC refusals stand as P1 left them.

## Tests run (CPU only, one at a time) and results

| # | What | Command | Result |
| - | ---- | ------- | ------ |
| 1 | q36 control-line wire (new) | `g++ -std=c++20 -Wall engines/qfn/src/qwen35/q36_serve_wire_test.cpp` + run | all checks passed |
| 2 | engine CPU test (q36 sampler) | `g++ -std=c++17 -I engines/qfn/include ... sampling_test.cpp` + run | `269 checks passed` |
| 3 | pause-wire parity (new class) | `/opt/llm/saguaro/.venv/bin/python -m unittest serve.test_new_engines_ui` | OK (48, Q36PauseWords 2) |
| 4 | rename-layer check | `... -m unittest tools.test_rename_upstream` | OK (37) |
| 5 | Pascal (pre-75) check | `... -m unittest tools.test_check_pre75` + `tools/check_pre75.py` | OK (9) / 167 sources clean, exit 0 |
| 6 | HIP-compat check | `... -m unittest tools.test_hip_compat` + `tools/check_hip_compat.py` | OK (5) / clean, exit 0 |
| 7 | q36 serve config (family) | `... tools/run_qfn_serve_tests.py test_q36_config` | OK (4) |
| 8 | family -> API model name | `... tools/run_qfn_serve_tests.py test_family_name` | OK (3) |
| 9 | model-card sampling (family) | `... tools/run_qfn_serve_tests.py test_model_card_sampling` | OK (6) |
| 10 | qfn extraction still byte-identical | `/opt/llm/saguaro/.venv/bin/python tools/saguaro/extract_qfn_engine.py` | regenerated `serve/qfn_engine.py`, `git status` empty |

Extra CPU checks (not modules): the edited C++ hunks (reader branch, request guard,
RESUME/DONE lines, notes) compile clean under `g++ -std=c++20 -Wall -Wextra` in a
mock harness (`scratch/mock_reader.cpp` - no CUDA in them); `g++ -fsyntax-only` over
`q36_main.cpp` clean. The `check_hip_compat` SyntaxWarning (`<string>:1`) is
pre-existing - reproduced against a worktree of the pre-P3 base.

**Builds: not possible here.** This box has no CUDA toolkit at all (`nvcc` not on
PATH) and no ROCm - like the P01 lane ("no nvcc here" in its review). `q36_engine.cu`
therefore goes unbuilt to the manager's sm_75 / sm_61 / HIP checks below; the edits
are host-side C++ in the serve loop only (no kernels, no device intrinsics, no new
CUDA names - hence the two checkers above stand as the compile-risk screen).

## GPU / card tests for the manager (this lane ran none)

- **Builds**: sm_75 (CUDA 12.x - CUDA 13 also lacks Pascal per P01), sm_61, HIP
  (gfx906 stays guarded off the q36 path, `--families` says so).
- **`tools/card_tests/pause.py CONFIG --port ... --mode answer` and `--mode read`** -
  the roadmap's P3 gate. `read` mode needs a config whose reads the driver can cut:
  a solo config (no `parallel`/`--batch`) - see open question 1 for `--batch`.
- **`end_marker.py` + `health.sh`** on the same config (regression: the READY line
  grew two words and every read now carries a `RESUME` line first - both drivers
  parse them, but the round-trip deserves the card pass; the q36 card configs are
  still the manager's to write, P0/P1 note).
- `saguaro-qfn --families` + a `q36_lgcmp.py` KL/top-1 before/after (the engine is
  wire-only changed; the gate still belongs to the run).

## Open questions

1. **A `--batch` q36 read is still not cut early.** The batch driver only allows a
   read preemption under `layer_pause=1` (old-school reader leg) or `slot_keepread=1`
   (slot-admit `BRA ... kept=<n>`), words that describe Flash-Next mechanisms q36
   does not have, and the driver's `phase "admit"` exit path sends no STOP when the
   consumer leaves without cancelling. So under `parallel`, q36's control-line read
   runs to its end and the cut lands at the first token (the answer half is fine).
   Fixing it means a batch-driver change (`QfnEngine.pause` / the admit finally)
   that touches Flash-Next's leg - kept out of this lane on purpose; `pause.py
   --mode read` should run on a solo config until that follow-up is briefed.
2. **Standalone `saguaro-q36` configs are still unwired** (P0/P1 deferred):
   `engine_kind` reads the exe, so a `saguaro-q36` line config must keep `parallel`
   unset (the line driver cannot drive `--batch`), and `tools/card_tests/cardrun.py`
   `family_of()` does not know the `q36` exe names (falls back to `glm`) - pause.py
   does not use it, but later card tools might.
3. **Sampled requests**: a resumed continuation re-runs sampling from the request's
   seed with the written tokens as history; with penalties the resumed text can
   differ from an uncut run (every engine on this wire has the same property; the
   pause gate is temperature 0, which is exact).
4. **A pause landing inside a verified MTP draft stretch** leaves the state holding
   drafts the client never saw, so the resume re-reads the whole prompt instead of
   reusing (match_len's proper-start rule) - correct, same text, slower; identical
   to what a STOP cut does today.
5. **No switch on the words** (ds4 has `SAGUARO_DS4_KEEP_READ`): q36 says `pause
   keepread` unconditionally. A kill switch, if wanted, is a P7-shaped decision.
6. The P01 review's MED finding (the bare `ERR` for SAVE/RESTORE desyncing the
   session-file exchange) stands - it is P2's lane; the PAUSE half of it is gone
   because PAUSE is no longer answered at all.
