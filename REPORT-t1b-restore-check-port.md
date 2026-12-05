# REPORT-t1b-restore-check-port - restore_check.py stands alone: its own driver, and the token ids from the model

Base: saguaro/dev (dc33ea4fb). Plan: PLAN-t1b-restore-check-port.md (t1b). Branch: saguaro/q1-t1b-restore-check-port.

t1 (saguaro/q1-t1-restore-check-qfn) passed review but was reverted on dev (9680d8feb): its port of
`tools/qwen4/restore_check.py` still did `import saves_check as SC` for Engine / turn_prompts / history / ok /
first_diff / EOS / IM_END / NL - and `saves_check.py` was deleted on dev (C6, 320b30879), so the import failed and
its Engine drove the removed q36 runtime protocol. This branch bases on saguaro/dev, cherry-picks t1's two code
commits, and finishes the port: the tool now has its own small driver of the compiled engine's --serve protocol and
its own helpers, and the chat-template token ids come from the model's own GGUF tokenizer - none hard-coded. Three
commits on top of dev:

- c476f28df  cherry-pick of 5b6ea0fc2 - the port itself (the q36 driver's protocol, env and flags out; the
             engine's own lines in: ctx_source= / sess_event=read|restored|parked|turn_saved|wrote, wait_saved,
             the throwaway seed for 'alone', the unbroken answers + restart + sends-at-once + recall for 'many').
- 2da2bbdee  cherry-pick of de2895d93 - the unit tests (the fake engine that speaks the engine's exact line
             formats, CPU only) and the two bugs they exposed, both fixed.
- 5e43986e4  t1b: the saves_check dependency gone (details below).

t1's report commit (8c290165f) was not cherry-picked (a report, not code; repo-root reports are dropped at merge,
ee4a813bb). No GPU runs were made (owner rule); everything below that was measured was measured on the CPU tests.
The card commands for the manager are at the end.

## What t1b changed

- **The import is gone.** `import saves_check as SC` and the `sys.path` insert that fed it are out of
  restore_check.py; nothing in the tree imports saves_check any more (it has not existed since 320b30879).
- **Its own driver.** `Engine` (restore_check.py:97) is the tool's small driver of the compiled engine's --serve
  batch protocol - the one `serve/qfn_engine.py` drives: the process (`--serve` + the tool's args, stderr to the
  engine log), the pump thread (INFO facts collected, everything else queued), the READY wait, `get`/`send`, and
  `quit` as STOP + QUIT (qfn_engine.py's close(): the engine saves its conversations and frees its memory itself).
  The q36 GEN/T/DONE/PAUSE protocol of saves_check's Engine is not carried over - nothing in the tool uses it; the
  items speak BGEN / BADM / BT / BDONE / BSTOP. The plan's other option - driving it through serve/server.py over
  HTTP - does not exist for the compiled engine: server.py's `--engine` takes only `mock` (serve/server.py:11497),
  the same conclusion t1's report reached. `serve/qfn_engine.py` and `engines/qfn/serve/server.py` are untouched.
- **The helpers moved in.** `turn_prompts`, `history`, `ok`, `first_diff` (restore_check.py:150-181) - they were
  saves_check's; same behaviour, now taking the ids from a `Chat`.
- **The token ids come from the model.** `Chat` (restore_check.py:73) reads the model's GGUF tokenizer with
  detok.py's own reader and byte map (`detok.byte_decoder()`, `detok.GGUFFile` - detok.py decodes the same metadata
  for the same model family) and looks the chat template's strings up in `tokenizer.ggml.tokens`:
  `<|im_start|>`, `<|im_end|>`, `assistant`, `\n`, `\n\n`, `<think>`, `</think>` (stored through GPT-2's byte map,
  so `\n` is stored as its mapped character - `stored()`, restore_check.py:68), and EOS is `{im_end}` plus the
  file's `tokenizer.ggml.eos_token_id`. No q36-era id (248045/248046/198/271/74455/248068/248069/248044) is
  hard-coded anywhere; the ids follow the model file. A GGUF without the tokenizer, or without one of the strings,
  is refused with a clear SystemExit. `turn_prompts`/`history`/`long_prompt`/`nxt` take the `Chat`; main() builds
  it once from `--model` (restore_check.py:379).
- **The tests follow.** test_restore_check.py's `write_model` (line 255) writes a metadata-only synthetic GGUF v3
  carrying the chat template's ids where Qwen4's vocab has them, so the tool's real tokenizer read runs in every
  flow test (no 35 GB model, no GPU). New `test_chat_ids_from_the_model` (line 413): Chat reads Qwen4's ids from
  the fixture, follows a second file when two ids are moved in it, and refuses a GGUF with no tokenizer. The port
  pins now also require `saves_check` gone from the source and `tokenizer.ggml.tokens` in it.

## Files

- tools/qwen4/restore_check.py - the port (cherry-picked) + t1b: Engine, Chat/stored/B2U, turn_prompts, history,
  ok, first_diff, PROMPTS; the saves_check import and the SC.* uses gone; the docstring says the ids come from the
  model's tokenizer.
- tools/qwen4/test_restore_check.py - the fake-engine module (cherry-picked) + t1b: write_model, the Chat test,
  the two added pins, the docstring.

Nothing else changed on the branch (git diff dev..HEAD: those two files, +793/-98).

## Tests run and their results (CPU only, no GPU, nvidia-smi never invoked)

    /opt/llm/saguaro/.venv/bin/python -m unittest tools.qwen4.test_restore_check -v
    -> Ran 14 tests in 30.772s - OK   (9 flow: many happy/serialized/corrupt, beside, ram, beside-then-ram,
       alone, compare identical/differing; 5 pins: port pins, engine line regexes, wait_saved, max_gap,
       chat ids from the model)

    /opt/llm/saguaro/.venv/bin/python -m unittest discover -s tools/qwen4 -p "test_*.py"   (the plan's command)
    -> Ran 23 tests in 29.894s - OK   (test_qwen4_tools' 9 + the 14 above)

Also: `python -m py_compile` on both files, and `restore_check.py --help` renders. The ResourceWarnings in the
output (an engine process's stdout pipe not explicitly closed at GC) pre-date t1b - saves_check's Engine had the
same open/close shape - and are warnings, not failures.

## GPU runs left to the manager

1. The real-model run of every item on a Qwen4 host (the CLI is unchanged from t1's):

       python tools/qwen4/restore_check.py --model <Qwen4-35B-A3B SHARD1.gguf> --exe build/saguaro-qfn \
           --gpu 0,1,2,3 --items beside,ram,alone,many --work <dir>

   Expect: Chat resolves the ids from the real GGUF (it SystemExits loudly if a string is missing), every item
   PASSes, answers.json written.
2. The id sanity check on the real shard (one command, detok.py's own decode - the mapping Chat looks up through):

       python tools/qwen4/detok.py --model <SHARD1.gguf> 248045 248046 74455 198 271 248068 248069 248044

   Expect the decoded line to read `<|im_start|><|im_end|>assistant` + newlines + `<think></think>` (i.e. the
   real vocab holds the chat template's strings at the ids mtp_check_prompts.json was tokenized with).
3. `--compare` old build's answers.json against the new run's (identical text: every answer, first difference) -
   the recall/identity check across builds, as t1's report listed.

## Open questions

- The stored-form mapping (GPT-2's byte map, `\n` stored as its mapped character) is detok.py's own convention and
  is pinned only against the synthetic fixture here; the real-GGUF confirmation is manager run 2 above.
- mtp_check_prompts.json's ids are baked in for Qwen4-35B-A3B (its header says so), and `turn_prompts` slices the
  JSON's turns at the GGUF-derived `im_end`: if the real GGUF's `<|im_end|>` were not the id llama-tokenize used
  (248046), the slice would ValueError. The tool is Qwen4-only by design (models.json: the compiled engine is
  built for Qwen4-35B-A3B's sizes alone), so the coupling is intentional - the card run confirms it.
- EOS: saves_check hard-coded `{248046, 248044}`; Chat takes `{im_end, tokenizer.ggml.eos_token_id}`. If the real
  GGUF's eos_token_id is not 248044, the set filtered out of answers differs slightly - the --compare run (3)
  would show it.
- Out of scope, dev-side: tools/release_gate.py (its restart-saves step), docs/RELEASE-CHECKS.md and
  tools/test_release_gate.py still reference the deleted tools/qwen4/saves_check.py - stale since C6's deletion
  (320b30879); someone should point the step at a surviving tool or drop it.
- The plan's HTTP option (serve/server.py over HTTP) does not exist for the compiled engine (`--engine` is
  `mock` only), so the tool drives --serve directly, as t1 decided and this branch keeps.