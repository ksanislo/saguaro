# BLOCKED-return-save2-144

BLOCKED: this review's FIX-FIRST ground is a scope decision only the manager can make - plan item 1's follow rule
is not enforced for pin-truncated session files (QFN), and closing the hole needs a write-side change to the pin
rule that an existing test pins as "unchanged".

## Why

PLAN-return-save2-144.md item 1 refuses the trade "any conversation that shares a prefix with a file takes the
file over at its next save ... That must not happen", and says "When the file does not tell where its last reply
starts: not followed." The branch's rule (session_dir.hpp:130 `session_last_reply_start`, :149
`session_file_followable`, used at generate.cpp:10801-10805) reads "the last reply's start" as the deepest
RECORDED checkpoint of the file. With SAGUARO_CKPT_SPREAD=0 (the default), a file written from a conversation
holding a pinned prefix (pin=N) records the pin ALONE - not the last reply's start: `session_deepest_checkpoint`
keeps the deepest PINNED checkpoint (engines/qfn/src/core/conversation_file.cpp:1418-1428), the floor is nullptr
(conversation_file.cpp:1430-1439), and conversation_file_test.cpp:455-459 pins that as "the pin rule, unchanged".
A chat sharing only the pinned opening matches at the pin (session_dir.cpp:956), takes the pin's tokens, and the
rule follows it - its first save replaces everything from the pin on, throwing the pinned conversation's saved
turns away: the plan's refused trade remains for pin=N conversations. The REPORT states the opposite ("The QFN
side has no such window", REPORT:173).

The hole is latent, not live: pin=N is the engine's shared-document cut but is unused end to end today - the
server-side resolver that would name it does not exist (docs/research/SHARED-OPENINGS.md:57-59; `Service.
resolve_prefix` has no definition in serve/), so only a client sending `pin=N` on the wire (parsed at
engines/qfn/src/program/generate.cpp:14816) reaches it. Against the branch's base (f352499b99 followed ANY
partial take) the branch is strictly safer; the pin case is unchanged from the base, not worsened. It becomes the
plan's core scenario the moment the SHARED-OPENINGS resolver lands and pin=N is the named cut.

Full analysis, with every citation re-verified at its line: REVIEW-RESULT.md finding F1.

## What I tried

- Read the rule and the file-recording path end to end: session_dir.hpp:130-155, generate.cpp:10781-10811,
  session_dir.cpp:75-77/951-967, conversation_file.cpp:1358-1439, conversation_cache.hpp:90-138, and the pin
  rule's own test (conversation_file_test.cpp:435-499).
- Looked for an in-scope fix the coder could have made and found none: the truncation is undetectable at read
  time (a pin-truncated {pin, root} set is structurally an ordinary recorded pair - the branch's own
  follow-partial case, turn_save_test.cpp:959-962, is that shape), and refusing single/low checkpoints would
  break the plan's tail-gone case (one checkpoint at the reply's start, followed by design). The pin mark is a
  run-time mark, never in the file.
- Checked reachability: pin=N parses from the wire request; the server never sends it today (no
  `Service.resolve_prefix` - verified in serve/); SAGUARO_CKPT_SPREAD defaults to 0 (config/names.csv:93).

## What would unblock it

The manager's choice, either course is a small follow-up:

- (a) Accept the residual for now: correct the REPORT:173 claim, state the pin-truncated exception in the code
  comment (session_dir.hpp:124-128) and/or pin the accepted behaviour with a test, and make closing it a named
  item of the SHARED-OPENINGS unit that wires pin=N end to end (before that resolver serves anything).
- (b) Widen this branch's scope: record the reply-start figure (or the true deepest checkpoint) in
  pin-truncated files too - a write-side change to `session_deepest_checkpoint`/`session_floor_checkpoint`
  (conversation_file.cpp:1418-1439), its test (conversation_file_test.cpp:455-459) and the read-cost booking
  (~118 MB per extra checkpoint at the Qwen3.8-Flash-Next geometry, SHARED-OPENINGS.md:11-13) - then re-review.

Until the manager decides, the branch stands as reviewed: everything else in it is done, tested and clean (the
review's verdict line and conformance table carry the rest).