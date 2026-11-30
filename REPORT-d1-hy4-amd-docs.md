# D1 - Hy4-Flash on AMD: the docs say it runs (Ken 11-30, plan `PLAN-d1-hy4-amd-docs.md`)

Every place that said Hy4-Flash "has not run / not yet run on an AMD GPU" now says it ran, with the mortar card's
measured facts (RX 9070 XT 16 GB, gfx1201, Ryzen 7 9800X3D, 96 GB RAM: Maya-S IQ2_S loaded and answered a 20K and a
78K-token read - **17.3 tok/s writing, 445 tok/s reading**; batches 16 + 18). Plain measured facts, no "experimental"
label. DeepSeek's and MiniMax's rows keep their "not yet run on an AMD GPU" wording untouched.
`HY4_AMD_RECOMMENDED` (saguaro.py:8940) is **unchanged, still False** - Hy4 is offered on AMD as a working choice,
the recommendation stays Qwen3.8-Flash-Next / Inkling 2 Mini. No engine code, no `serve/qfn_engine.py` and nothing
under `engines/qfn/` touched (so no extractor run), no build needed - docs, comments and three strings.

## What changed (one commit per step)

1. **c16f713a5 docs/AMD_SAGUARO.md** - only the Hy4 row: "builds and runs on an RX 9070 XT (gfx1201): Maya-S IQ2_S
   loaded and answered a 20K and a 78K-token prompt, 17.3 tok/s writing, 445 reading; the setup offers it (...), the
   engine's own card split at a 32K context, the vision tower's FP16 fallback ...; it stays offered as a choice, not
   the recommendation (`HY4_AMD_RECOMMENDED`...)". The DS4/MM3 rows untouched (the plan's explicit rule).
2. **6f6d17edc docs/MODELS.md** - the Hy4 row's AMD cell: "builds and runs there (the setup offers it; measured on an
   RX 9070 XT: 17.3 tokens/s writing, 445 reading, Maya-S IQ2_S)" (was "has not run ...; the setup does not offer it
   there" - the second half was stale already since G11 offered it). The Hy4 section's Maya-S "Runs on" line: "NVIDIA
   and AMD, Linux; ... 4x Tesla T4 ...; on an RX 9070 XT: 17.3 writing, 445 reading".
3. **79ffb9833 docs/SPEEDS.md** - the RX 9070 XT row's empty Hy4 cell: `**17.3** / 445` + `Maya-S IQ2_S` sub, the same
   cell format as its neighbours; no `~` (our own measurement, the page's `~` means "from the model's own page").
4. **9ea3c9c84 docs/BENCHMARKS.md** - no dedicated AMD table exists ("if it has an AMD table" -> it does not; the
   Measured-on-Saguaro table's machine rows are it), so the run joined that table as a `same` row under the RX 9070 XT
   machine: "Hy4-Flash Maya-S IQ2_S (Saguaro 1.2.5), one GPU, the engine's own card split | 17.3 tokens/s | 445
   tokens/s reading a 20K and a 78K-token prompt" (inline version, the way the M2 Max row carries 1.2.4 under the
   table's "Saguaro 1.2.1" header).
5. **7882f1165 serve/model_pull.py + serve/test_new_engines_ui.py** - the catalog's AMD fit line (the one
   test_new_engines_ui.py:352 pinned): now "This PC: Hy4-Flash runs on AMD (HIP): measured on an RX 9070 XT, Maya-S
   IQ2_S - 17.3 tok/s writing, 445 tok/s reading (the engine's own card split, a 32K context)". The test's docstring
   and the pin follow: it asserts the measured line, and that "has not run" is gone.
   Note: the plan says "serve/models.py's fit line" - there is no such line in serve/models.py (grep: no "This PC"
   fit strings, no "not run" strings); the pinned AMD fit line lives in serve/model_pull.py's `catalog()`. Updated
   there; the test is the one the plan names.
6. **a39a40c05 saguaro.py** - `hy4_about` (the setup's model row, the plan's "Hy4 'about' text on AMD if it says
   untested"): "...Linux, on NVIDIA and on AMD (HIP) - on an RX 9070 XT one card runs Maya-S with most experts in RAM
   at 17.3 tok/s writing, 445 reading. Made for four cards: on 4x Tesla T4 ... about 32 / about 590 ... (GPU clocks
   locked); fewer NVIDIA cards run it with most experts on the CPU, not measured there; ..." (the old flat "Fewer
   cards ... not measured" would now contradict the one-card 9070 XT run, so it is scoped to NVIDIA). The --help
   docstring line: "Hy4-Flash ...: NVIDIA and AMD (HIP) on Linux." The `NO_ENGINE` hip comment (G11: "has not run on
   an AMD card yet") and `set_up_hy4`'s docstring ("the PC (NVIDIA, Linux)") follow the card run. The
   `HY4_AMD_RECOMMENDED` / `family_fit` comments already said the run is in - left as they are, and the flag itself
   is untouched.
7. **6aca8db0c the remaining claims the plan's "every place" covers** (see open question 2):
   - docs/SETUP.md GPU-AMD row: "Hy4-Flash is not offered on AMD" -> "builds for HIP, is offered there and has run
     on an RX 9070 XT (Maya-S IQ2_S: 17.3 tokens/s writing, 445 reading)"; its Hy4 bullet: "NVIDIA, Linux" ->
     "NVIDIA and AMD, Linux".
   - README.md "Runs here on": Hy4 split off the DeepSeek·MiniMax line and gets a check under RX 9070 XT (the line
     DS4/MM3 stay NVIDIA-only). docs/AMD_SAGUARO.md:5 asks to keep that table, `NO_ENGINE` and the README in step.
   - docs/DIVERGENCE.md: the two notes that tracked the stale wording close ("the model list's row ... now says it
     ran"; the NO_ENGINE item - the hip list is empty since G11, line ref 771 -> 789).
   - tools/test_setup_amd.py: two stale G11 *comments* only (the hy4 row is still asserted "new", and
     `family_unavailable("hy4","hip")` still None) - no logic change.

## What was left alone (checked, on purpose)

- AMD_SAGUARO.md:11-12, MODELS.md:31-32, SETUP.md:12/93 and saguaro.py:12 - DeepSeek/MiniMax's "not yet run on an
  AMD GPU" claims (the plan's explicit rule).
- docs/HY4-FLASH.md's AMD bullet and the CHANGELOG 1.2.5 draft's "Offered on AMD now" bullet - G11/G12 already
  wrote the measured facts there ("about 445 tok/s read, 17.3 tok/s decode"); the new numbers match, nothing said
  twice now says differently (test_docs_new_engines' "measured ones" checks pass).
- `saguaro.py`'s `family_fit` and `HY4_AMD_RECOMMENDED` (still False), hy4_fit.py (no AMD MEASURED row added -
  test_docs_new_engines does not ask for one and the plan does not name the file).

## Tests (the four the plan names, one at a time, `.venv` python from /opt/llm/saguaro)

- `serve.test_new_engines_ui` - **Ran 39, OK** (with the updated rx9070XT pin; 38 at G11, the module grew since)
- `tools.test_docs_new_engines` - **Ran 7, OK**
- `tools.test_setup_amd` - **Ran 35, OK**
- `tools.test_setup_hy4` - **Ran 35, OK** (the `hy4_about` pins - "four cards", 32/590 tok/s, clocks locked, one
  conversation, LICENSE.hy4-flash - all survive the reworded line)

No other test module was run (the plan names these four; the only pinned strings touched are theirs).

## Open questions

1. **serve/models.py vs serve/model_pull.py** (step 5 note): the plan pins the fit line to serve/test_new_engines_ui
   ~352, which is true, but that text is produced in serve/model_pull.py's `catalog()`, not serve/models.py. Fixed
   where it lives; if Ken's "models.py" meant something else, the diff shows nothing was changed in serve/models.py.
2. **Edits beyond the plan's literal list** (step 7 + parts of step 6): SETUP.md's "Hy4-Flash is not offered on AMD"
   (false since G11, contradicts this card's decision), SETUP.md:72 and the saguaro.py --help "NVIDIA on Linux"
   lines, the README Runs-here table, two DIVERGENCE notes, three code comments. The plan's lead sentence says
   "update every place that still says Hy4 has not yet run on an AMD GPU" and AMD_SAGUARO.md:5 demands the README
   stay in step with that table; none of these are pinned by the four named tests. Easy to drop individually if the
   review wants the plan's list read strictly.
3. **SPEEDS.md footnote vs the Hy4 AMD cell**: the page's note says "Reading: an 8K-token prompt", but this 445 is
   from 20K and 78K-token reads (the card ran no 8K read - batches 16 + 18 are what they are). The plan asked for
   exactly this cell, so it went in as asked and BENCHMARKS spells the prompt sizes out; whether SPEEDS should say
   so too is a wording call.
4. **Context of the card run**: G11's card-test list has the setup writing the 32K-context plain layout, yet the
   run answered a 78K-token read, so it ran at a larger context than the shipped AMD config - the exact one is not
   in the record I can see. The BENCHMARKS row therefore states no context, and the fit line keeps the old "the
   engine's own card split, a 32K context" as a statement of what the setup writes, not of what the run used.
5. The AMD fit line and hy4_about name the **RX 9070 XT** on every AMD PC (a plain fact about where it was
   measured); a 7900 XT owner reads "measured on an RX 9070 XT", not a claim about their own card's speed. If a
   softer "measured on our RX 9070 XT" is wanted, both strings carry it in one place each.
