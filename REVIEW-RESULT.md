VERDICT: MERGE-WITH-NITS

# REVIEW-RESULT - nc-n1-5-server-family (NemoChonk N1.5: the server family), at 65f4336fd

Read-only review of `git diff c6823bbd27fa29cb0ed486c56b12f25f3c08cc26..HEAD` (six commits on
saguaro/q1-int-nc0: 12d4c9c7c the pin, d7e4e5f26 the Tekken tokenizer, 0f22fda0d the encoding module,
1c457155b the wiring, 5a40b0c21 the tests, 65f4336fd the report; 12 files, +1618/-27) against
PLAN-nc-n1-5-server-family.md (row N1.5 of ref/PLAN-nemochonk.md, read at :319) and
REPORT-nc-n1-5-server-family.md. Python only, no card: nothing under src/, engines/ or serve/qfn_engine.py
moves (git diff over those paths is empty - verified), so the generated engine file is untouched and the
engine surface is untouched. Commits: one per step, named paths, no attribution trailers (grepped over the
range), no push, clean tree. Every check the plan names that is runnable here was re-run by this review
first-hand (CPU-only); nothing that touches a GPU was run.

## The checks re-run first-hand (CPU-only)

1. **serve.test_mistral5_encoding** (the plan's template/parser/server tests) - `python -m unittest`, 27
   tests, OK: the pin's sha256; detection and the six other templates detected as themselves
   (serve/test_mistral5_encoding.py:161-170); the effort table through the server's map (:172-181); the
   port against the pinned jinja case for case - the 21-case PARITY table including the three refusals by
   message verbatim (:106-203); the streaming parser over the 11-case table fed whole and at every
   single-byte cut and two-piece cut (:248-266); a call cut off by max_tokens (:268-282); reasoning never
   reaching the answer (:284-293); the stops, the efforts through prepare(), the required-call prefills
   (named / any-tool / nothing-written), tool_choice none, the OpenAI and Anthropic round trips; and the
   fake engine end to end through /v1/chat/completions with a tool call (:398-420).
2. **tools.test_mistral5_tokenizer** (the plan's tokenizer round trips) - 9 tests, OK: the fixture from the
   published vocab header's shape through both sources the server uses (from_tekken - the file's own Split
   read as written, a file without tables refused - and from_gguf with tokenizer.ggml.pre = "tekken"),
   extract()'s tokenizer/ pack and from_dir, the v15 marks as CONTROL tokens (single tokens with
   parse_special, text without), the call line's round trip, the corpus round trips, and the 30K one-class
   runs (#27783).
3. **HIP syntax check** - the rule's exact command (python3 tools/hip_syntax_check.py --rocm
   /data/llm/toolchains/rocm-7.1-syntax --ggml /data/llm/toolchains/llama.cpp-3cf03257 --arch gfx1201
   -j 16): "src/ 101 of 101, engines/qfn 82 of 82 HIP compiles clean for gfx1201" - the report's figures
   to the digit. (This job has a zero C++ diff, so the check is the tree's; run anyway, never deferred.)
4. **CUDA build** - the plan names none ("Python only, no card") and the diff carries no C++ at all; there
   is nothing to build. Not run, per the plan.
5. **The Basalt #3201 edge probe** (the one rewriter edge the suite does not cover, N4 below) - probed
   direct through OutputParser(mistral5=True) at 1/3/1000-byte cuts: off-shape arguments after an announced
   call close the call empty and resync the stream, stable at every cut, no crash, no hang.
6. The regression modules the report lists as run on its own (glimmer/glm/inkling/qwen4 tokenizers,
   serve.test_families, ik2_streaming, inkling2_frontend, maya_quants x2) are not plan-named and were not
   re-run here (run-only-the-plan's-modules); the coder's record stands, and the plan-named modules
   exercise the shared paths they cover (the detection test, Family.test_maya_quants).

No card time was taken: no GPU test binary run, no engine run, no nvidia-smi or NVML load.

## The diff, checked against the brief's list

- **Correctness** - no bug found. The rewriter's scanner was read state by state (serve/mistral5_encoding.py:264-416):
  marks held while they may still be arriving (:457-465), the arguments' object read with its string state
  tracked so [TOOL_CALLS]/[ARGS] inside a JSON string is the argument's text (:395-414 - the plan's Basalt
  #3201 item), nested objects/arrays swallowed whole by raw_decode so their content never reaches the mark
  scanner (:383-394), the `_safe` defer rule byte-identical to Glimmer's (glimmer_encoding.py:422-432) and
  matched by OutputParser's own drop-and-reopen (frontend.py:2357-2358, 2438-2444), and a THINK_AGAIN
  deferred at the last feed is still read at finish (frontend.py:2578 feeds the rewriter's finish() output).
  The render branch follows the glimmer branch line for line (frontend.py:267-294), and the effort table
  through effort_kwargs (frontend.py:340-342) lands on the template's names at every client word (low,
  medium->high, high, xhigh/maximum->max, max, none/off -> low, auto -> the template's default high).
- **Feature OFF unchanged** - every shared-path change is gated: server.py's stops/prefill/thinking/parser
  and frontend.py's render branch all sit behind `getattr(template, "mistral5", False)` or a new keyword
  default; strata_tokenizer.py's changes are additive (a new pre name, an optional `pattern=None` -
  existing callers build the same regex as before); maya_quants.py adds a new dict key and a family_of
  branch over new names (maya-mistral5 / saguaro-mistral5 / installer family "mistral5" - no existing
  config carries them). Detection cannot fire on another template: "[TOOL_CALLS]" appears in no other
  .jinja in the tree (grepped; glimmer has "reasoning_effort_map" but not "[TOOL_CALLS]", and the glimmer
  check precedes mistral5's in render - frontend.py:267 vs 281), and test_other_templates_are_not pins
  the six shipped templates as not-mistral5.
- **Locks / threads / stdout** - the diff adds no lock, no thread and no print: the rewriter and the
  renderer are pure per-request state; the only new I/O is the tests' own.
- **Generated file** - serve/qfn_engine.py (and engines/, src/) untouched (diff empty over those paths);
  no hand-edit of a generated file.
- **Tests exercise the change** - yes: the port is checked against the jinja itself (21 cases, the three
  refusals verbatim), the parser is cut at every single byte, the server paths run through prepare()/run()
  and one request end to end through the real HTTP handler; the tokenizer fixture goes through both
  sources and the extract()/from_dir pack. No existing test file is touched by the diff - nothing turned
  from answered to refused, no assertion weakened.
- **Paths / secrets** - every path in the diff is in the repo; the test configs' "/saguaro/bin/..." and
  "/models/..." strings are fixtures, not real paths; no secrets.

## Findings, by severity

No correctness bug found; no required plan item outstanding; no weakened assertion. Five nits, all
cosmetic or edge-of-the-edge, none blocking:

- **N1** serve/families/mistral5.py:55 - no trailing newline at end of file (the only file in the diff
  without one).
- **N2** tools/strata_tokenizer.py:592-598 - extract()'s `pre_pattern_source` for pre="tekken" falls to
  the final else and ships ".ref/llama.cpp ... LLAMA_VOCAB_PRE_TYPE_QWEN35" as the pack's provenance,
  while TEKKEN_PATTERN is documented (:98-105) as the fixture's transcription of the GPT-4 family's shape
  until the release's tokenizer.json arrives. A documentation string in the shipped pack config only (the
  pattern itself is what the tests pin, and from_tekken reads the file's own Split); worth a tekken arm
  when the real file lands, or now.
- **N3** tools/strata_tokenizer.py:239-241 - the ValueError's "known:" list gains "tekken" here but still
  omits "bailingmoe2" (pre-existing omission; the line is touched by this diff).
- **N4** serve/mistral5_encoding.py:350-372 - in the arguments' scanner, a member key already consumed
  when the object goes off shape (acolon/aval -> `_break_call()` at :354, :359, :369) is dropped whole:
  its raw text reaches neither the call's arguments nor the answer text, while the class docstring
  (:215-217) says off-shape call text "goes out as the answer's as it is consumed". Probed (check 5
  above): `[TOOL_CALLS]f[ARGS]{"k" x}` yields the announced call closed empty plus "x}" as the answer's
  text, stable at every cut - no crash, no hang, the stream resyncs. Malformed-JSON-after-announced-call
  only; consider emitting the held raw key as the junk.
- **N5** REPORT-nc-n1-5-server-family.md:130 (and 5a40b0c21's message) say the parity suite is "19
  cases"; the PARITY table has 21 entries (counted by AST). Prose count only; the suite runs all 21.

Two notes for the manager (disclosures the coder's report already raises - the manager's calls, not
defects of the diff):

- **M1** (the template's provenance - the plan's "Mistral's v15 chat template from the model's jinja"):
  the model's own files are not in this worktree (verified: models/nemochonk/ref/ carries only
  fixture.hpp; no tekken.json or model jinja anywhere in the tree) and the worktree rule forbids
  fetching them, so the pin at tools/mistral5/chat_template.jinja is authored to the published spec -
  which is the sourcing ref/PLAN-nemochonk.md:319's own N1.5 row names (Basalt, llama.cpp, the model
  card) and matches the plan's own fixture direction for the tokenizer ("the tekken.json fixtures you
  write from the published vocab header"). Disclosed at tools/mistral5/README.md:9-18 and in the report;
  the re-check against the real jinja/tekken.json is N1.7's (the release download is not this plan's
  scope, which is why N1.5 "runs beside N0"). One thing the swap job should know: the pin's sha256 is
  pinned by the tests (serve/test_mistral5_encoding.py:35, :157-159, :425-427), so replacing the file
  fails those two tests until the constant is updated - a deliberate re-pin, not a regression.
- **M2** the fixture's SPECIALS ids (265-276) and TEKKEN_PATTERN are the fixture's until the release
  lands (the report's decisions); the server resolves the marks through the loaded tokenizer either way,
  so nothing in serve/ is keyed to them (families/mistral5.py:24-27 says so), and maya_quants' engine
  binary names (saguaro-mistral5 / maya-mistral5) assume N1.1's naming - both flagged in the report's
  open questions.

## Plan conformance

| # | PLAN-nc-n1-5-server-family.md requirement | status |
|---|---|---|
| 1 | families/mistral5.py, the shape gl1-4 did it (same registry, no second pattern) | done - 1c457155b: serve/families/mistral5.py mirrors serve/families/glimmer.py function for function (force_prefill / parser_kwargs / stops / sampling / effort_for / SPECIALS / TEMPLATE); the registry is the same mechanism glimmer uses (ChatTemplate source detection + the families module + the maya_quants row) - every glimmer registration point in server.py / frontend.py / families/__init__.py / maya_quants.py has a verified mistral5 parallel, and no second pattern is introduced |
| 2 | the Tekken tokenizer (tekken.json and the GGUF vocab; tiktoken-style) | done - d7e4e5f26: Tokenizer.from_tekken (tokens / merges / token_type / special_ids, the file's own Split read as written, a file without tables refused), from_gguf with tokenizer.ggml.pre = "tekken", TEKKEN_PATTERN, the Tokenizer(pattern=) override; merges by rank, no ignore_merges, no normalizer |
| 3 | Mistral's v15 chat template from the model's jinja | done - 12d4c9c7c + 0f22fda0d, with the provenance caveat disclosed: the model's own jinja is not in this worktree (verified) and the worktree rule forbids fetching, so the pin is authored to the published spec - the sourcing ref/PLAN-nemochonk.md:319's N1.5 row names and the plan's own fixture direction for the tokenizer; README.md:9-18 + the report say so; the re-check against the real file is N1.7's (note M1) |
| 4 | reasoning effort low / high / max | done - 0f22fda0d (EFFORT 1024/8192/32768, effort_for, the render branch's refusal in the template's own words) + 1c457155b (the frontend render branch: low/high/max by name, thinking off -> low, medium/xhigh via the server's map, nothing named -> the template's default high); the full client-word table tested (serve/test_mistral5_encoding.py:172-181) |
| 5 | the [TOOL_CALLS]/[ARGS] streaming tool-call parser incl. markers inside JSON strings (the Basalt #3201 bug) | done - 0f22fda0d: Mistral5Rewriter, the arguments' object scanned character by character with its string state tracked (serve/mistral5_encoding.py:395-414), nested content swallowed whole by raw_decode; tested with in-string markers at every nesting, fed whole and at every single-byte cut (:217-221, :248-266) |
| 6 | stops | done - 0f22fda0d (STOP_TOKENS = the EOS) + 1c457155b (server.py:4691-4694 adds them to stop_ids where the template is mistral5; the turn marks are already carried unconditionally at :4668); test_stop |
| 7 | sampling defaults temperature 1.0 / top_p 1.0 / min_p 0.005 | done - 0f22fda0d (SAMPLING) + 1c457155b (maya_quants MODEL_DEFAULTS' mistral5 row + family_of's branch); Family.test_the_numbers and test_maya_quants |
| 8 | Tests: tokenizer round trips vs the tekken.json fixtures written from the published vocab header | done - d7e4e5f26: tools/test_mistral5_tokenizer.py (the fixture from the header's shape through from_tekken and from_gguf, the extract()/from_dir pack, the marks as CONTROL tokens, the call line, the corpus, the 30K one-class runs); re-run by this review: 9 OK |
| 9 | Tests: the template renders vs the jinja | done - 5a40b0c21: the PARITY suite, the port against the pinned jinja case for case, the three refusals by message verbatim; re-run by this review: OK (21 cases - note N5 on the report's count) |
| 10 | Tests: the streaming parser on split chunks | done - 5a40b0c21: every single-byte cut and every two-piece cut of the 11-case table (serve/test_mistral5_encoding.py:248-266); re-run by this review: OK |
| 11 | Python only, no card | done - no engine/C++ code in the diff; git diff over src/, engines/, serve/qfn_engine.py is empty (verified); every test run by this review is CPU-only |
| 12 | Commits on the local branch (the manager pushes) | done - six commits 12d4c9c7c..65f4336fd on saguaro/q1-nc-n1-5-server-family, one per step, named paths, no attribution trailers; pushing is the manager's job per REVIEW-BRIEF (not a review concern) |

Rules checked: none touched (plans/arch-next/SPEC-saguaro.md is absent from this worktree; the diff adds no
runtime/engine/spec surface - a Python-only server family beside the existing ones).

## GPU / card work owed to the manager

Nothing in this review touched a GPU, and this plan owes no GPU test (Python only, no card - the plan's own
words). The manager's follow-up list stands as the report's five card-check items, re-read and confirmed
against the code: the real template (replace the pin, re-run the PARITY suite - note M1's hash re-pin), the
real tokenizer (the 262K vocab, the Split, the ids), the efforts on the real model, the parser against a
real model's stream, and the sampling on the card. The CUDA build the plan does not name was not run (no
C++ in the diff); the HIP syntax check was run first-hand and is clean (check 3 above).

## Run discipline

CPU only throughout: no GPU test binary run, no engine run, no nvidia-smi as a command, no NVML load. Stayed
inside the worktree; relative paths only, the rule's own toolchain paths and the venv python
(/opt/llm/saguaro/.venv/bin/python) as arguments to its commands, nothing read or listed outside them. No
temp files were needed (the one probe ran from stdin; scratch/ untouched). No cd, no git stash, no
pkill -f / pgrep -f; no sub-agents; no questions asked; named-path adds only (never git add -A); no
Co-Authored-By / Claude-Session / Assisted-by lines; no push. REVIEW-RESULT.md the only file written and
committed; no code edited; tools/review_lint.py run on this file.