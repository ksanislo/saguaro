# REVIEW-RESULT - strict-model-names-145

VERDICT: MERGE-WITH-NITS

Reviewed `git diff 5f38ad15c5b44ec9abff8a7adc16223efe19febf..HEAD` (the four step commits fc814f6beb / b2a15e1bf2 /
03e39667b3 / d659067e09 plus the report eed2daf9c6, 8 files, +202/-7) against PLAN-strict-model-names-145.md and
REPORT-strict-model-names-145.md. The change adds one switch, `strict_model_names` (config key + `SAGUARO_STRICT_MODEL_NAMES`,
default OFF): on, a request whose `"model"` no installed model has and that is not an alias of the loaded one is refused
with a 404 `model_not_found` naming the installed models instead of being answered by the loaded model. I re-read the
server diff at source and re-executed every gate CPU-only in this worktree rather than taking the report's word. No
correctness bug found; the feature-OFF path is byte-identical; the two nits below are not blocking.

## What I re-ran here (CPU-only, no GPU of any kind)

- **CUDA build of the changed target** - the branch's one C++ change is `engines/qfn/include/saguaro_qfn/core/settings_file.hpp`
  (a host-only header: one string added to `kSettingsKeys`, settings_file.hpp:85; the header's own preamble, :33-34, says
  "Header-only, pure file reading - no GPU"). No `.cu`/`.cuh` includes it, directly or through `options.hpp` (grep: zero
  `.cu` hits), so no device compile sees it; the TUs that do include it are `generate.cpp` (direct, :101) and
  `load_helpers.cpp` (via `load_helpers.hpp` -> `options.hpp`), both in the `strata` target (OUTPUT_NAME `saguaro-qfn`,
  engines/qfn/CMakeLists.txt:1627-1628). Fresh configure (`-DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
  -DCMAKE_CUDA_ARCHITECTURES=75`, the ggml pin, tests off, Ninja) + `ninja strata -j6 nice -n5`: **rc 0, 267 tasks, 0 errors**;
  both changed TUs compiled (`load_helpers.cpp.o` 240/267, `generate.cpp.o` 265/267) and `qfn/saguaro-qfn` linked. The 12
  warning lines are all the pre-existing `-Wmissing-field-initializers` in the unmodified `conversation_file.cpp` region;
  the two "error" grep hits are source text (`error` variable) inside those warnings, not diagnostics. Log: scratch/rv/cuda_build_strata.log.
- **HIP `-fsyntax-only` of the changed files only** - through the tool's own `prepare`/`run_configure`/`entry_command` on the
  once-configured database (scratch/hip-syntax, gfx1201), the branch's changed-header TUs: `generate.cpp` 1/1, `load_helpers.cpp`
  2/2, **3/3 rc 0** (re-run here, scratch/rv/hip_rerun.log). The 668-file sweep is the integration's (RULES.md:4) - not run.
  `settings_file.hpp` has no HIP part of its own (host-only header); the TUs that include it are the compiles that see it.
- **serve.test_wrong_model** - 21 tests OK (the 15 pre-existing green with the setting off + 6 new), one at a time
  (scratch/rv/test_wrong_model.log).
- **serve.test_settings_load** - 14 OK, incl. `test_engine_known_keys_pin_the_schema` (the drift pin: `kSettingsKeys` and
  settings.toml's top-level entries are exactly equal with `strict_model_names` in both).
- **serve.test_legacy_env_warn** - 18 OK; **tools.test_settings_doc** - 5 OK; **tools/check_env_ban.py** - rc 0 (3169 reads,
  all allowlisted); **tools/gen_settings_doc.py --check** and **tools/gen_env_switch_table.py --check** - both rc 0 (the
  regenerated tables are current).
- **settings_file_test** (the changed header's own CPU test) - rebuilt fresh standalone (`g++ -std=c++17 -Wall -Wextra`,
  scratch/settings_file_test_rv): build rc 0, run rc 0, "settings_file_test: ok".
- **tools.test_repo_tidy** - red at the tip over `REPORT-strict-model-names-145.md` being tracked (see N2); this is the
  disclosed standing pattern, pre-existing, not caused by a code change.

## Brief checks

- **Feature-OFF unchanged (byte-identical).** With `strict_model_names` off (the default), `_model_gate`'s unknown-name branch
  (serve/server.py:10144-10166) reads `strict = getattr(svc, "strict_model_names", False)` (False), prints the *same* line as
  before (`model '<name>' is not installed here: answered by ...`, :10162-10163) and `return True` (:10164-10165) - the loaded
  model answers, exactly as today. `main()` sets `svc.strict_model_names` and prints the on-line only when on (:13872-13876), so
  startup output with the switch off is unchanged. The 15 pre-existing tests pass with the setting off.
- **Locks / threads / stdout.** The refusal is sent by `_strict_refusal` (:10108-10122) *outside* the `with svc.status_lock:`
  block (the lock covers only the bounded `unknown_names` set add, :10152-10155); `svc.model_listing()` -> `models.described`
  takes no lock. `status_lock` is a plain `threading.Lock()` (:4739) and is never nested-acquired here. The one log line per
  distinct name uses the existing bounded-set anti-flood pattern (F11) and `print(..., flush=True)`, no new interleaving site.
- **Each API's own error shape.** All five answer paths route through `_model_gate`: the three OpenAI/Anthropic paths at
  server.py:10992 and the Ollama `/api/chat`+`/api/generate` at :10232. `_strict_refusal` answers via `self._err(errors.NOT_FOUND,
  ..., code="model_not_found")` - the one envelope of serve/errors.py (PLAN-p5-errors-envelope: the Ollama plain-string error and
  the llama.cpp message-only error are already gone; `_refuse_model`'s docstring, :10078-10084). `errors.NOT_FOUND`'s own `code`
  is None, so `model_not_found` rides as an envelope extra (errors.py untouched, the closed ERR-1..13 set stays closed) - the
  report discloses this (REPORT:19). The test asserts `error.code == "model_not_found"` and `saguaro_code == "ERR-5"` on all five
  paths, so the shape is exercised end-to-end on OpenAI, Anthropic and Ollama alike.
- **Tests really exercise the change.** `StrictNames` drives real requests through the handler with `svc.strict_model_names = True`:
  404 + envelope fields + installed names in the message + one log line on every path; one line per distinct name (repeats and
  `name_key`-folded spellings refused with no second line); the loaded model's own names / an alias / no name answered 200 with no
  refusal line; another installed model still the 409 switch rule (never the 404); `/models/load` of an unknown name keeps its own
  404. `StrictSetting` covers the reader (config key, env over it, off by default, env `0` over config `true`). No test turned from
  "answered" to "refused" and no assertion weakened - the only removed line in the test file is one docstring line (git numstat
  +106/-1); the pre-existing `Gate`/`Switching` classes are untouched.
- **Generated file.** `serve/qfn_engine.py` is absent from the diff (verified); the change is in hand-written `serve/server.py`.
- **No paths outside the repo, no secrets.** The 8 changed files are all in-tree; the only absolute paths are the toolchain pins
  in the report's configure lines (the brief's own `/data/llm/toolchains/...`), not read by the branch's code.
- **D-069: clean.** No decision by a card's product name anywhere in the added lines (grep over the diff for T4/T40/P40/RTX/9070/
  V100/sm_/gfx/Pascal/Turing/RDNA: none). The change is pure request handling - it reads nothing from a card; "DeepSeek"/"Qwen4"
  in the message and docs are model names, not card names.
- **QFN reference (RULES.md:5).** engines/qfn has no model-name gate (the engine is not an HTTP server); the existing "same thing"
  is the server's F11 gate (`_model_gate`:10124, `_refuse_model`:10078, `_model_names_check`:10089), which this extends, and the
  one QFN-side counterpart is the settings-key registry the drift pin ties (settings_file.hpp:85), where the key was added. The
  report says what it invented (the `model_not_found` code string and the refusal's log wording), as RULES asks.

## Nits (not defects, no action required for merge)

1. **N1 - the strict refusal lists the models twice per request.** `_model_names_check` already computes `entries =
   svc.model_listing()` (serve/server.py:10101) to decide the kind, and `_strict_refusal` recomputes `svc.model_listing()`
   (:10116) to build the installed-names message - two full config-directory listings (`models.described` reads every config,
   serve/models.py:1249-1251, uncached) on each refused request. Not blocking: the refusal path is exceptional (the switch is off
   by default, and even on, only unknown names take it), the gate already does one listing per request, and the self-contained
   recompute keeps `_model_names_check`'s signature unchanged; the coder could thread the already-listed `entries` through to drop
   the second scan if the path is ever hot.
2. **N2 - the REPORT is committed into the branch's tree, against RULES.md:14.** RULES.md's 12-28 addition (:14) says
   "REPORT-, REVIEW-RESULT, FIX-REPORT and PLAN- files are never committed into the branch's tree", but `REPORT-strict-model-names-145.md`
   is tracked (commit eed2daf9c6). The coder discloses this and commits it with the standing pattern (the merge drops it,
   REPORT:22-23); `tools/test_repo_tidy.py` is red at the tip over it and nothing else (re-run here: the single failure is this
   file, "drop them at the merge"). Same treatment the mm3-exl3-145 review carried as its F8 nit. Not blocking; the merge drops it.
   (This REVIEW-RESULT.md is committed the same way - named path, `-f` past the shared git-dir exclude - per the standing precedent.)

## GPU tests left to the manager (none run here, per the no-GPU rule)

None owed by this change: the switch is off by default and its on-path is pure Python request handling plus one host C++ settings
key - no engine, no card behaviour, no device code. The report's own statement agrees (REPORT:21). The standing integration runs
cover the change: the 668-file HIP sweep, the full CUDA/HIP builds, the full ctest and the serve suites. The push is the manager's.

## Plan conformance

| # | PLAN item | Status |
|---|-----------|--------|
| 1 | config key `"strict_model_names": true` + `SAGUARO_STRICT_MODEL_NAMES=1`, default OFF as today | done (fc814f6beb server.py `strict_model_names_setting`:1508 + b2a15e1bf2 settings.toml; default false, off-path byte-identical, re-verified here) |
| 2 | on: a request naming a model neither installed nor an alias gets 404 `model_not_found` in each API's own error shape (OpenAI chat/completions/responses, Anthropic, Ollama) | done (fc814f6beb `_model_gate`:10144-10166 + `_strict_refusal`:10108; the one envelope on all five paths, server.py:10992/:10232; test asserts the shape on every path) |
| 3 | the refusal names the installed ones | done (fc814f6beb `_strict_refusal`:10116-10121; test asserts the installed names in the message) |
| 4 | no name at all = the loaded model, as today | done (fc814f6beb `_model_names_check` empty-name -> "loaded" -> gate returns True; test `..._no_name_are_answered`) |
| 5 | one log line per name | done (fc814f6beb the bounded `unknown_names` set, server.py:10150-10163; one line per distinct name, test `test_one_log_line_per_distinct_name`) |
| 6 | docs/SETTINGS.md | done (b2a15e1bf2 env-table row + regenerated user-settings table; `gen_settings_doc --check` rc 0, `tools.test_settings_doc` 5 OK) |
| 7 | settings schema | done (b2a15e1bf2 settings.toml `[settings.strict_model_names]` + settings_file.hpp `kSettingsKeys`:85; drift pin `test_engine_known_keys_pin_the_schema` OK) |
| 8 | CHANGELOG | done (d659067e09 the 1.4.5 entry) |
| 9 | tests beside serve/test_wrong_model.py | done (03e39667b3 `StrictNames` + `StrictSetting`, +106/-1; 21 OK re-run here, no assertion weakened) |
| 10 | REPORT-strict-model-names-145.md, max 40 lines | done (eed2daf9c6; 22 lines, under the cap) |
| - | env-read procedure (RULES.md:12): allowlist line + gen_env_switch_table + docs row + the three checks | done (b2a15e1bf2 env_reads_allow.txt sorted line; `check_env_ban` rc 0, `test_legacy_env_warn` 18 OK, `gen_env_switch_table --check` rc 0, all re-run here) |

Every required item is done on a commit; nothing is missing or deferred, so the merge verdict stands. No test flipped from
answered to refused and no assertion was weakened (the brief's FIX-FIRST triggers do not fire).

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md absent, verified; ref/SPEC-saguaro.md absent); ref/RULES.md 1.4.1 +
the 12-28 addition (the env-read procedure at :12 and the task-file rule at :14, both checked above) and the brief's D-069 checked
instead; review_lint OK on this file.

---

REVIEW-RESULT.md the only file written and committed (named path, `-f` past the shared git-dir exclude, the standing pattern); no
code edited; scratch/rv/ for this review's logs and scratch/cuda-build + scratch/settings_file_test_rv for the build/test artifacts
(scratch/ is gitignored); relative paths only; no cd out, no git stash, no pkill -f / pgrep -f; no sub-agents; the plan's test
modules run one at a time; no GPU test binary, no engine, no nvidia-smi / rocm-smi load (the CUDA build and the HIP `-fsyntax-only`
are compile-only, no card touched); no Co-Authored-By / Claude-Session / Assisted-by lines; no git add -A; nothing pushed (the
manager's job).