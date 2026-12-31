# REPORT-wait-lines-145

While a streamed request waits for the engine, its stream says whether it has started: the three SSE APIs'
keep-alive comment becomes `: saguaro waiting started=false` (no prompt token read yet - another machine may
take the request) or `: saguaro waiting started=true` (the first prompt token read or the first answer token
written), every `SAGUARO_QUEUE_PING_S` (2 s as ever), then "; " and words for people; `: saguaro running` rides
once when it starts or goes on.  Branch saguaro/q1-wait-lines-145, five commits (steps 1-4, docs).  Python only
- no C++/HIP file changed, so no -fsyntax-only run was needed.

## What changed
- `_wait_beats(req)` (serve/server.py, beside `_cid_waited`): the keep-alive comment writer of ONE streamed
  request - the chat completions, messages and responses SSE loops; the Ollama streams (ndjson, no comments)
  keep none.  While the request waits (queued in the FIFO, a place given up and none held, or paused for a
  higher priority) the quiet beat IS the waiting line, throttled to `queue_ping_seconds()`; a beat that is not
  one writes the plain `: keep-alive`, byte for byte as before.  Returns (quiet, real): quiet() the None item's
  comment, real() what a real item's beat adds before it - `: saguaro running` once, when a wait the client has
  seen ends.
- `_request_started(stat)`: the started rule in one place - True from the first prompt token read or the first
  answer token written (request-facts-145 step 2's rule, same fields).  That branch is NOT merged here, and its
  version reads the stat off the request's cancel (`_saguaro_stat`, a field this branch does not have), so the
  rule is written once here taking the row the Monitor holds; when request-facts-145 merges, its method under
  the same name is the one and this goes with it.
- The three SSE writers call them at their keep-alive comments.  Nothing else changed: the web app's resume
  stream, the non-streaming collector and the background stream keep their framing.

## Files
serve/server.py; tests serve/test_wait_lines.py (new); docs/USING.md (the two sentences in the max_wait_s
paragraph), CHANGELOG.md (the one line under 1.4.5).

## Tests (named modules only, one at a time, CPU - no card here)
serve.test_wait_lines 9 OK: waiting/paused/resumed/never-waited/client-leaves on the chat, messages and
responses SSE streams (setUp: SAGUARO_QUEUE_PING_S=0.1, SAGUARO_WAIT_EVENT_S=0.3, SAGUARO_WAIT_SPACE_S=0.3,
the scripted engines of serve/test_fair.py), the Ollama /api/chat stream byte-unchanged, both wait settings
still padding, and a client that closes its connection leaving the FIFO at once (the line empty while the
engine is still the blocker's).  GPU on-card runs: left to the manager.

## Decisions and open questions
- The waiting line REPLACES the plain `: keep-alive` on the beat it fires (it is the keep-alive while it
  waits); a throttled beat while waiting writes nothing.  A request that never waits is framed byte for byte as
  before - pinned by test (no `: saguaro` line, every comment `: keep-alive`).
- The running line only for a wait the client has SEEN (a `seen` flag): a turn granted before the first beat
  says neither line.  A second pause says a second running line - one per wait ended.  It rides the next beat
  or the next real item, whichever comes first, so it always precedes the answer's first chunk.
- The request's cid is read per beat, not when the writer is built: the chat generator stamps `_cid` on the
  request when it first runs, after the writer exists (the bug the first draft had; the throwaway probes are
  in scratch/dbg1-5.py, untracked).
- The role chunk (`delta: {"role": "assistant", "content": ""}`) is the stream's first line, sent before the
  queue - as it always was; the waiting lines start at the first beat after it.  An empty padding event
  (SAGUARO_WAIT_EVENT_S) is a real item: when the turn has come it carries the running line, while the request
  still waits it does not.
- `started` reads the Monitor row's own fields (read_pos / first_token) - the same RequestStat object
  request-facts-145 reads off the cancel, so the two agree by construction once both are in.
- The plan's tests list (waiting, paused, resumed, never waited, client leaves; all three APIs with SSE) is
  served by the one module above; no existing test file was touched.