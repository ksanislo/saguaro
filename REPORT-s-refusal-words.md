# REPORT-s-refusal-words

Pinned the refusal texts the engine produces to the words `read_refusal()` matches
(PLAN-s-refusal-words.md, from the P124q review LOW 2).

## What changed

### Step 1 - d4a3a54bc: named constants, producers built from them
- `engines/qfn/include/strata/core/read_backing.hpp`: added four named constants for the fixed
  parts of the refusal texts - `kRefusalStagingHold` ("the K/V staging and the backed context hold"),
  `kRefusalLoanShort` ("its loan was laid out for a shorter read"), `kRefusalStagingEnds`
  ("the K/V staging ends at cell"), `kRefusalBackLimit` ("the read reaches past the cells this
  conversation can back") - and `read_refusal()` now matches on the constants instead of inline
  literals. Added `#include <string_view>`.
- `engines/qfn/src/prefill/prefill.cpp` (the K/V staging gate, ~line 3306): the refusal message is
  built from `kRefusalStagingHold` + `kRefusalLoanShort`.
- `engines/qfn/src/program/generate.cpp` (the read piece loop): the staging message (~21487) is built
  from `kRefusalStagingEnds`; the two backing messages (~21497, ~21513) from `kRefusalBackLimit`.
- The produced strings are byte-identical to before (verified with a scratch comparison program:
  rebuilt vs. old literals, "identical").

### Step 2 - e8c0f3244: the test pins the words
- `engines/qfn/src/core/read_backing_test.cpp`: new block builds each producer's message from the
  constants (same concatenation as the producer) and checks (a) `read_refusal()` matches it and
  (b) it equals the live card's refusal line word for word. A reworded constant now fails the test
  instead of silently turning a survivable refusal into ERR + exit.

## Files
- engines/qfn/include/strata/core/read_backing.hpp
- engines/qfn/src/prefill/prefill.cpp
- engines/qfn/src/program/generate.cpp
- engines/qfn/src/core/read_backing_test.cpp
- (scratch only: scratch/refusal_words_check.cpp, scratch/pinchk/ - not committed)

## Tests run (only the module the plan names; no engine build, no servers, no GPUs)
- `g++ -std=c++20 -O1 -I engines/qfn/include engines/qfn/src/core/read_backing_test.cpp` + run:
  **read_backing_test: 138 checks OK** (132 before + 6 new).
- Negative check (scratch copy of the header with `kRefusalLoanShort` reworded, engine untouched):
  the test **FAILS** with "S-refusal-words: the gate message is the live refusal line word for word"
  - the pin works.
- Scratch equality check of rebuilt vs. old message literals: "identical".

## Open questions
- The test pins the full message format by duplicating the producers' glue (" cells, the chunk
  reaches ", " (out of memory...)"); a producer that changes only its glue (not a constant) still
  drifts unnoticed. Pinning whole messages via helper functions in the header would close that,
  but is beyond this small task's scope.
- `src/core/session.cpp:238` quotes the old refusal line in a comment only - left as is.
- No other producers of these texts exist in the repo (grep over .py/.sh/.cpp/.hpp confirms only the
  three touched files plus the session.cpp comment).
