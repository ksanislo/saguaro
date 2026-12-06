# REVIEW-RESULT-t1b-restore-check-port

MERGE-WITH-NITS

Reviewed `git diff dc33ea4fbf87c9123e9835f04ceea38371c2e4f7..HEAD` (3 commits: c476f28df, 2da2bbdee cherry-picks of
t1's 5b6ea0fc2 / de2895d93, then 5e43986e4 the t1b work; plus the root report cc76842df) against
PLAN-t1b-restore-check-port.md and REPORT-t1b-restore-check-port.md. Read-only review; no code edited. The plan's
test command was re-run here (CPU only): 23 tests OK.

## Findings by severity

### Low (nits - none blocking)

1. **`beside`'s wait_saved can cross-match A's save for B (diagnostic only).**
   wait_saved (tools/qwen4/restore_check.py:205-218) attributes a save by token count alone and rescans
   `r.e.info` from `mark = 0` (:210), so an earlier conversation's event with a matching count satisfies a later
   wait. In `beside`, A and B are both `a.long + 9` tokens (:389-390), so whenever `len(a_ans) == len(b_ans)`
   (both answers capped at `--n`, or both stopping at the same length) B's wait at :414 matches A's earlier
   `turn_saved`/`wrote` and returns at once. Impact is limited to the NOTE at :415 ("B's turn never reached the
   session folder") being suppressed - no PASS criterion reads B's save (the restore reads A back on slot 0, :428).
   `many` is immune: its conversations' counts differ by >= 997 - 48 >> tol 8 (:521, :534). A one-line hardening
   would let callers pass the info mark taken before the turn.

2. **Chat's per-string refusal branch is untested.** test_chat_ids_from_the_model
   (tools/qwen4/test_restore_check.py:413-427) covers the ids-follow-the-file case (moves) and the no-tokenizer
   refusal, but not the "GGUF has a tokenizer but lacks one NEED string" SystemExit
   (tools/qwen4/restore_check.py:87-88) nor the non-int `eos_token_id` fallback (:94). Both are one-line branches;
   `write_model`'s `moves` machinery makes a missing-string fixture easy.

3. **Engine.quit() does not close the engine's stdin before waiting.**
   tools/qwen4/restore_check.py:138-147 sends STOP + QUIT and waits; serve/qfn_engine.py:3117 also closes stdin
   ("Windows' detached stdin reader must see EOF before shutdown"). On the Linux card hosts the tool targets, QUIT
   ends the engine without EOF, so this only matters if the tool is ever run on Windows.

### Observations (pre-existing or disclosed - not findings against this diff)

4. Run.line/admit still handle `T <id>` lines (tools/qwen4/restore_check.py:249, 268-269). The compiled engine
   prints `T` only on the solo GEN path (engines/qfn/src/program/generate.cpp:24467, 24948), never under `--batch`,
   so it is dead code inherited unchanged from the q36-era base (this diff touches only the `SC.Engine` -> `Engine`
   annotation in Run.__init__). Harmless.

5. The report's "no q36-era id is hard-coded anywhere" holds for behaviour: the only such id in the source is the
   illustrative comment at tools/qwen4/restore_check.py:519 ("[248045,...") describing the fixed rot() bug. No id
   drives the tool; Chat reads them all from the GGUF (:73-94).

6. The default `--work` path `/data/llm/logs/restore-check-*` (tools/qwen4/restore_check.py:380) is an absolute
   outside-the-repo path, but pre-existing (dc33ea4fb's restore_check.py:214, unchanged context in the diff) and it
   is the manager's runtime default for card runs, not something the branch introduces. The tests' own
   `tempfile.TemporaryDirectory` use is system-temp and cleaned up; the flow tests' work dirs are under the
   gitignored `scratch/`.

7. tools/release_gate.py:30, 268-269, 478, 493, tools/test_release_gate.py:258, 263 and docs/RELEASE-CHECKS.md:56
   still reference the deleted tools/qwen4/saves_check.py - stale dev-side since C6's deletion (320b30879),
   disclosed by the report's Open questions, and outside this diff (which touches only the two tool files).

## What was verified (with the evidence)

- **Diff scope / generated files.** dc33ea4fb..HEAD changes exactly 3 files: the root report (110 lines) and
  tools/qwen4/restore_check.py + tools/qwen4/test_restore_check.py (+793/-98 without the report - the report's
  "Files" claim matches the diffstat exactly). serve/qfn_engine.py, engines/qfn/serve/server.py and all product code
  are untouched; no generated file is involved - the tool drives `--serve` directly and never runs the generator.
- **Cherry-picks faithful.** `git range-diff` shows 5b6ea0fc2 = c476f28df and de2895d93 = 2da2bbdee (patch-identical).
- **No attribution lines.** grep over the three commit messages for Co-Authored-By / Claude / Assisted-by: none.
- **The saves_check dependency is gone.** No import or `SC.` use remains in tools/qwen4/restore_check.py; a
  tree-wide grep finds `saves_check` only in the test's pin list (test_restore_check.py:407) and the stale
  dev-side references (observation 7).
- **The Engine drives the real protocol.** READY / BGEN / BADM / BT / BDONE / BSTOP and STOP + QUIT mirror the
  reference driver serve/qfn_engine.py (close() at :3094-3135; the engine's prints: READY generate.cpp:13937, BT
  :15866, BADM :25475, BDONE :15427). The regexes match the engine's exact lines - sess_event
  (session_dir.cpp:1093), restored (generate.cpp:22144), parked (:11891), ctx_source (:22175), the cache budget
  line (:11221, both the pool-prefixed and plain forms the regex allows) - and test_engine_line_regexes pins them.
- **The plan's HTTP option was checked, not skipped.** serve/server.py:11497-11498: `--engine` takes only `mock`,
  so the report's conclusion (drive `--serve` directly, as t1 decided) holds; the plan allowed either option.
- **Token ids come from the model.** Chat (restore_check.py:73-94) reads `tokenizer.ggml.tokens` through detok's
  GGUFFile (engines/qfn/tools/gguf_reader.py:80-113) and looks the `stored()` form up in it; `stored()`/B2U
  (:65-70) invert detok.byte_decoder() (detok.py:14-22), consistent with detok.py's own decode (detok.py:36-39);
  EOS comes from `tokenizer.ggml.eos_token_id`. mtp_check_prompts.json verified to carry Qwen4's ids (im_end 248046
  present in all three prompts; the `user()` slice at :154-156 lands on [im_end, nl]); the coupling of the JSON's
  baked ids to the real GGUF is disclosed by the report's Open questions.
- **Feature-OFF unchanged.** The tool is standalone - nothing else in the tree imports restore_check (tree-wide
  grep) - so no product path can change. The q36 env (SAGUARO_Q36_*) is removed from the tool's child env by design
  (the port's point), and test_many_happy pins their absence from every engine launch (test_restore_check.py:330-332).
- **Locks, threads, stdout.** The tool takes no locks (queue + list append only; the pump thread's `info` append is
  GIL-atomic and every reader slices a copy, :212, :263). The fake engine's lock / read_lock / print_lock are never
  nested (folder_add holds `lock` across the lock-free save_folder; match copies under `lock` then iterates
  outside). PASS/FAIL/NOTE prints use flush=True (:175) and the engine's output goes through the pipe, never the
  tool's stdout, so lines cannot interleave mid-line. Threads are daemon (pump :109, GpuIdle :301); the fake's
  per-request handler threads are daemon too.
- **Tests exercise the change.** The plan's command re-run here:
  `/opt/llm/saguaro/.venv/bin/python -m unittest discover -s tools/qwen4 -p "test_*.py"` -> Ran 23 tests, OK
  (test_qwen4_tools' 9 + test_restore_check's 14: 9 flow + 5 pins), matching the report. The flow tests drive
  rc.main() end to end against the fake engine - beside, ram, beside-then-ram, alone, many happy/serialized/corrupt,
  --compare identical/differing - and test_chat_ids_from_the_model proves the ids follow the file (two ids moved in
  a second GGUF move with it; a tokenizer-less GGUF is refused). The two bugs t1's tests exposed are fixed in HEAD
  (the rot nesting at :517-522, the ram item's own folder at :455-457) and covered by test_many_happy and
  test_beside_then_ram. test_restore_check alone: Ran 14 tests, OK.
- **CPU only, no GPU touched.** The tests patch subprocess.run so nvidia-smi never runs and the fake engine is a
  python script; I ran no GPU binary, no engine, no nvidia-smi. The ResourceWarnings (unclosed stdout pipe at GC)
  reproduce and are pre-existing: the deleted saves_check.py's Engine (320b30879^, :54-80) has the identical
  open/pump/close shape - the report's claim verified.
- **No secrets; no outside-repo writes by the branch's code** beyond the observations above.
- **The report's line-number claims all check out:** Chat restore_check.py:73, Engine :97, stored :68, helpers
  :150-182, Chat built at :379, write_model test_restore_check.py:255, test_chat_ids_from_the_model :413,
  serve/server.py:11497.

## GPU verification left to the manager (the report's list; I ran none)

1. The real-model run of every item on a Qwen4 host (`--items beside,ram,alone,many`), expecting Chat to resolve
   the ids from the real GGUF and every item to PASS.
2. The id sanity check on the real shard (`tools/qwen4/detok.py --model <SHARD1.gguf> 248045 248046 74455 198 271
   248068 248069 248044`) - the mapping Chat looks up through.
3. `--compare` of the old build's answers.json against the new run's (the recall/identity check across builds).