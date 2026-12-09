# REVIEW-RESULT - update-skip-sidecars

MERGE-WITH-NITS

## What was reviewed

The brief's `ec20e9978..HEAD` range carries the branch's fast-forward onto the plan's base - 387 commits of
already-merged history, other authors (1.3.4-dev up to 1.3.5-rc6). The work reviewed is the four commits on top of
the plan's base `4795aed28` (saguaro/release/1.3.5, v1.3.5-rc6): `25a3f254f` (the fix), `7348c76f9` (the unit
test), `d433167a6` (the CHANGELOG line), `f41ee698e` (the report) - `git diff 4795aed28..HEAD`: 13 files,
+224/-24. Read against PLAN-update-skip-sidecars.md and REPORT-update-skip-sidecars.md.

## The fix, in one paragraph

The reported bug - `--update` took the server's `<config>.conv-sessions.json` (serve/server.py:12495) for a config
and died on its missing `"exe"` - is fixed at the one place the plan names: `tools/config_names.py`'s
`list_configs` (:74-89) now keeps the files beside a config out twice over, by name (`SIDECAR_SUFFIXES` gains
`.conv-sessions.json`, :33) and by content (`_is_config_content`, :63-71: a json carrying neither `"exe"` nor
`"args"` is no config). Every Python caller goes through it (verified: saguaro.py:970 `configs()` - the update's
scan at :4102, the re-setup's prev at :7918, `--bench` at :7217 and the rest; saguaro.py:4099 `--configs-dir`;
serve/models.py:1015-1024 `config_paths` - the Models page, `leftovers` at :1734 and `model_api.find_config`
(serve/model_api.py:45-57) through it; serve/server.py:5029 `_model_path` via `is_config_name`;
tools/card_tests/stall_gate_run.py:195). The release gate's CFG block (tools/release_gate.py:366-380) now lists
through the install's own `config_names` instead of `ls -t ... | head -1`, mirroring the page step's browser-gate
idiom (:443-445); the four card-test shells gained the matching name filter. The sidecar's own content
(`{"sessions": ...}`, serve/server.py:6058-6059) carries no engine, so it is kept out by both rules; a missing
sidecar is harmless by the server's contract (serve/server.py:6072-6078).

## Findings

### Minor

1. **A fifth card-test script picks the newest config and was missed** - `tools/card_tests/amd_ds4mm3_rerun.sh:202-203`:
   `CFG_SRC=$(ls -t saguaro-$KIND*.json | head -1)` (and the `maya-$KIND*.json` fallback at :203). The plan asks
   for "every place that globs saguaro-*.json ... and every caller uses it", and the report itself took scope the
   four card-test shells that pick the newest config (REPORT:58-60) - this one is in neither the fix nor the
   report's left-as-is list. On any install whose server saved a conversation label (the task's own trigger), the
   sidecar - usually the newest file - is picked; the script's engine guard (:207-213, `exe = ...get("exe") or ""`)
   then reads "" from it and refuses ("refused: ... runs , not ds4"), skipping the arm instead of running it. No
   crash and no wrong-model run - the guard holds - but the same newest-pick bug class survives in a tools/ script,
   and the report's "the four card-test shells" completeness claim is wrong. One line closes it: the same
   `grep -v -e '\.conv-sessions\.json$' ...` idiom the other four carry (a shell cannot import the module; the
   guard makes this a skip-today bug, not a run-wrong bug). `bash -n` passes on the file as it stands.

### Nits

2. **A report citation is off by one even at the base**: REPORT:23 cites saguaro.py:4184 for "the update hit a
   bug"; the line is :4185 at `4795aed28` (:4188 at HEAD after the fix's +3 docstring lines). The other two
   citations (:3762 `cfg["exe"]`, :987 the rename's sidecar tuple) are exact at the base - the report cites base
   lines, which is fine; noted only for the record.

3. **stall_gate_run.py's comment is now half-stale**: tools/card_tests/stall_gate_run.py:191 says "the newest
   saguaro-<model>.json in the repo root", but `list_configs` (:195) also finds the old `maya-*.json` family
   (the old code globbed `saguaro-*.json` only). A harmless widening - both families are configs by the module's
   contract, and the page lists both - but the comment and the error message at :198 still say "saguaro-".

### Info - verified, nothing owed

- **The content rule drops no real config**: every config writer carries `"exe"` - setup (saguaro.py:5596) and
  `tools/saguaro/migrate_configs.py` ("exe names ... stay word for word", its docstring) - and
  `tools/test_update_cli.py`'s fixtures all carry one (:81, :197-198, :238, :320), so the update tests are
  unaffected (the report's open question 2 is accurate: the fixtures carry no sidecar, the bug is covered at the
  `list_configs` contract instead). `_is_config_content` is OSError/ValueError-safe (a vanished or unreadable
  file is no config, not a crash), and a config-named directory is excluded the same way.
- **The gate's new `.venv/bin/python` requirement** (tools/release_gate.py:377): disclosed (REPORT:123-125, open
  question 3) and consistent - the gate's other steps already hard-require it (:443-445 browser gate, :469, :478),
  and every step `cd "$BETA"` first (:340, :360, :432, :455), so the snippet's relative `"tools"` / `"."` resolve
  inside the install. The pick now also covers the old `maya-` family, which the old `ls -t saguaro-*.json` missed.
- **The rename does not carry `.conv-sessions.json` along** (saguaro.py:990's sidecar tuple, the `is_config_name`
  gate at :1035-1036): disclosed (REPORT:114-119, open questions 1/5) and harmless - a missing sidecar keeps the
  server's labels empty, never an error (serve/server.py:6072-6078). Left out of scope by the plan (the plan is
  the listing); the one-string follow-up the report offers is sound if the manager wants it.
- **The supervisor** (the plan's list): no in-repo glob site - llama-swap/systemd name configs explicitly, and
  `--config` / `--configs-dir` (saguaro.py:4093-4102) go through the fixed list. The report's claim holds.
- **The two `is_install_tree` checks** (tools/card_tests/p40_sweep.sh:218-222, p40_repeatability.py:236-238) left
  as they are: reasonable - a sidecar beside saguaro.py is evidence the folder IS an install, and refusing `--out`
  there is the safe direction (REPORT:64-67).
- **The four shells' filters** cover every sidecar name reachable from their `saguaro-*.json` globs (a `maya-`
  sidecar cannot match a `saguaro-` glob, so the missing `maya-bench.json` in the filter is unreachable); an
  empty result falls through to each script's "no config" message path. The shells' name-only mirroring is
  disclosed (REPORT:126-127, open question 4).
- **Generated file**: `serve/qfn_engine.py` and `engines/` are untouched by all four commits (`git diff
  4795aed28..HEAD` on both: empty) - the extractor rule is not engaged, nothing owed.
- **Locks / threads / stdout**: the change adds no lock, no thread and no stdout write of its own (pure path
  logic; the gate's snippet output is captured by `$( )`, the test's prints go to unittest's own streams).
  `stall_gate_run.py`'s `sys.path.insert(0, str(ROOT / "tools"))` (:49) shadows nothing: no tools/*.py name
  collides with a stdlib or already-imported module name (checked the full tools/ listing), and cardrun/stall_gate
  are imported before the insert.
- **Behaviour with the fix's equals-OFF analogue**: there is no switch - the fix is unconditional. For an install
  without sidecars the lists are unchanged (real configs carry `"exe"`, above); the only widening is the plan's own
  content rule for stray jsons, which is what the plan asked for ("anything without exe/args").
- **No paths outside the repo, no secrets** in any added line (the fixtures' `/b/...` paths are fake; the gate
  uses `$BETA`; the tests use tempdirs).
- **Commits**: linear, one concern each (fix / test / CHANGELOG / report), no Co-Authored-By / Claude-Session /
  Assisted-by trailers (7348c76f9's "Verified:" trailer is a test note); the REPORT was force-added past the
  shared info/exclude that names it and the PLAN stays uncommitted - the house way, as disclosed.

## What I ran and verified (CPU only, nothing that touches a GPU)

- `tools.test_config_names` - the plan's unit-test module, run here once: **23 tests OK** (the report's claim).
- The test really exercises the change, re-derived independently (scratch/review-checks.py): the base
  (`4795aed28`) `config_names.py` lists `saguaro-maya-m.conv-sessions.json` AND `saguaro-stray.json` as configs
  and `is_config_name` says True for the sidecar; the new one returns the config alone and says False - the
  new test would fail against the base code.
- The release gate's pin, verified by extracting the folded source constants (scratch/review-pin-check.py):
  the generator carries the new CFG block once (tools/release_gate.py:377-379), `tools/test_release_gate.py`
  pins it twice - monitor (:188-190) and page (:242-244), both exact - and the old `ls -t "$BETA"/saguaro-*.json`
  block is gone. `tools.test_release_gate` itself was NOT run here (the brief limits this review to the plan's
  named module); the coder ran it, 67 OK (REPORT:89-91).
- `bash -n` over the four edited shells and `amd_ds4mm3_rerun.sh`: all OK.
- py_compile was not re-run; the test module's import of saguaro.py, serve.models and serve.model_api exercised
  the changed Python's parse path.

## GPU / on-host tests - left to the manager (nothing here ran them)

This change touches no GPU code and builds nothing. The report's list (REPORT:98-110) stands, with one addition:

1. The reporter's scenario: on the Mac install with `saguaro-qwen4-35b-a3b-ud-iq3_xxs-metal.conv-sessions.json`,
   `./saguaro.sh --update` against a ref carrying this fix - expect "N/N configs current", exit 0. (A ref without
   the fix still hits the bug: `do_update` re-execs the target ref's own saguaro.py.)
2. The card-test scripts on a card box with an install that has a sidecar: stall_gate_run.py, park.sh,
   park_beside.sh, ik2_kv_start.sh, ds4_w4a8_kl.sh - and **amd_ds4mm3_rerun.sh** (finding 1: today it skips its
   arms with the "refused: ... runs , not ds4" line; after the one-line filter it should run them).
3. The release gate's monitor/page steps on a gate host (they start the install's server and load a model): the
   CFG block now runs the install's own `.venv/bin/python` (the gate's other steps already do).

## Open for the manager

- Finding 1: apply the same `grep -v` filter to `tools/card_tests/amd_ds4mm3_rerun.sh:202-203` (one line, the
  idiom the other four carry, plus a line in the report's shells list), or accept the guarded skip and note it.
  Neither the plan nor the report blocks the merge on it: the production paths are fixed and the site cannot run
  the wrong model.
- The report's open question 1 (the rename not carrying the sidecar) remains a harmless, disclosed, out-of-scope
  gap; the offered one-string follow-up is sound if wanted.