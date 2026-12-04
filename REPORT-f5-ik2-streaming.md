# F5 - Inkling (ik2) streaming "all at the end" through serve/server.py - REPORT

Branch saguaro/q1-f5-ik2-streaming, base dev (a1f739b83). Per the plan: nothing here touched a GPU - no engine
binary was run, no card test, no nvidia-smi/NVML load; every check ran on the host CPU against a fake engine
(serve/fake_ik2_stream_engine.py) that prints ik2-shaped lines with real delays. The card tests are listed for
the manager at the end.

## What the plan asked

"The Mac's saguaro-ik2-metal speaks the same --serve protocol as CUDA saguaro-ik2. Through serve/server.py a
streamed request delivers all content at the end instead of token by token. Find the cause on the server side
for the ik2 family ... Fix where the fault is (engine flush, or server parsing), keep both engines working. Test
with a fake engine printing ik2-shaped lines with delays: the streamed chunks must arrive spread out, not at the
end."

## What I found

**The reported symptom does not reproduce in the current tree's common path.** A streamed ik2 request with
thinking on (the default) delivers its chunks spread over the decode, one per engine step - verified three ways:

- the new regression test (serve/test_ik2_streaming.py) drives the server's real reader and answer pipeline over
  the fake engine: raw tokens, reasoning and content chunks all arrive spread (each spanning the engine's own
  ~2.6 s / ~1 s clock, not ~0);
- the same pipeline end to end over HTTP SSE (scratch/repro_http2.py, real serve() + POST stream:true):
  **23 content chunks over 5.00 s, first at 0.60 s**, then [DONE];
- the fake engine's protocol is the Metal engine's line for line (start lines, INFO engine_kind=ik2, READY, PP
  per chunk, one "T <id>" per delay, the 9-field DONE), so this is the shape saguaro-ik2-metal prints.

Every layer the plan named was read and checked; none of them collects a stream to the end:

- **Engine flush** - both engines print and flush each token: src/ik2/metal/ik2_metal_main.cpp:204-205
  (`std::printf("T %d\n", tok); std::fflush(stdout);`, the token emitted before its forward pass) and the CUDA
  serve loop in src/ik2/ik2_main.cu (same `T %d` + `std::fflush(stdout)`). The Metal `--serve` mode itself is
  new (9bb464fe1, 12-04 02:37 - the same day as the report) and is correct in source.
- **Server read** - StrataEngine._pump reads `for line in proc.stdout` (line by line, text mode, bufsize=1) into
  a queue; generate() yields each `T ` token the moment it is read (serve/server.py:1898, 2396-2402). No
  batching, no drain-before-yield.
- **Detokenizer** (serve/server.py:3434) - holds only an incomplete multi-byte UTF-8 character, never a run of
  tokens.
- **OutputParser / InklingRewriter** - hold only a partial segment mark or stop-marker prefix (bounded).
- **Loop guard** - holds a bounded tail (HOLD_MAX 64, serve/loop_guard.py:61); on the fake's answer it batches
  the first ~4 content characters, then tracks tokens 1:1. Bounded, intentional, not "all at the end".
- **HTTP/SSE** - flushed per chunk with TCP_NODELAY.

**The one place content is collected to the end is the thinking-off note-hold**, and it is a deliberate
tradeoff, not a read-path fault:

- InklingRewriter's `note` (serve/frontend.py:1286-1416, added by 71b77f7f1 on 11-29 - five days before the
  report) holds the first text segment of a **thinking-off** request (the prompt opened it with IK2_TEXT_PREFILL)
  while that segment may be a reasoning note the model writes before answering in a second message. It is let go
  by a line break, IK2_NOTE_MAX (1024) characters, another model message (then it is the reasoning), any other
  mark, or the answer's end.
- Confirmed with a fake engine writing a plain answer (scratch/repro_note.py): thinking off, a plain answer with
  no line break under 1024 characters arrives as **one content chunk at the end** (3.45 s, span 0.00 s) while
  the engine emitted it over 3 s.
- This only bites a **plain direct answer**. The recorded thinking-off answers (serve/test_inkling2_nothink.py,
  Inkling 2 Small) are all "a note, then a second message" - there the answer streams from the second message
  and the note-hold only defers the note (which goes to the reasoning field). The behaviour is pinned by
  test_a_short_answer_is_held_to_its_end and test_long_answers_stream_from_their_first_line.

So: if the reported request was thinking off and the model answered directly (no note, no line break), the
note-hold is what collected it to the end - by design, to keep the note out of the answer. If the request was
thinking on (the default), the current tree streams correctly and the observation would have to be
environment-specific (macOS + the real Metal binary + the real tokenizer) or from before a fix; the card tests
below are how to tell.

## What changed

One commit, tests only - **no server or engine source changed**, because the common path (thinking on) has no
fault to fix and the one hold that does collect a stream is the deliberate note-hold whose change would
reintroduce the note-leak it was written to fix (see Open questions for the options):

1. `add21dc45` - **serve/fake_ik2_stream_engine.py + serve/test_ik2_streaming.py.** The fake engine prints
   ik2-shaped lines with a real per-token delay, flushing each line as both real engines do; the test drives the
   real StrataEngine.generate and Service.run (thinking on) over it and asserts the raw tokens, the reasoning
   and the content chunks arrive spread over the decode, not collected to the end. This is the plan's acceptance
   test, and it locks the streaming in against a regression.

serve/qfn_engine.py (generated) was not touched; no engine source was edited, so no re-extraction was needed.

## Files

- serve/fake_ik2_stream_engine.py - new. The fake ik2 engine (start lines, INFO engine_kind=ik2, READY, PP per
  chunk, one "T <id>" per --delay seconds, the 9-field DONE), flushing each line; --plain writes the thinking-off
  shape (a plain answer, no THINK segment) for the note-hold cases.
- serve/test_ik2_streaming.py - new. ReadPath (raw tokens spread) and AnswerChunks (content and reasoning chunks
  spread, thinking on).

Investigation scratch (gitignored, not committed): scratch/fake_ik2_engine.py, scratch/repro_stream.py,
scratch/repro_http.py, scratch/repro_http2.py, scratch/repro_lag.py, scratch/repro_note.py.

## Tests run and their results

Run one at a time, CPU only, on /opt/llm/saguaro/.venv/bin/python:

- **serve.test_ik2_streaming** (new): **3 OK** - raw tokens, content chunks and reasoning chunks each arrive
  spread over the decode.
- **serve.test_inkling2_nothink**: **17 OK** - the thinking-off note-hold and the recorded answers, unchanged.
- **serve.test_inkling2_frontend**: **45 OK (1 skip)** - the template, parser and frontend, unchanged.

The fake engine and the three repro scripts were also run by hand (scratch/): the thinking-on path spreads over
HTTP SSE (23 chunks / 5 s) and the thinking-off plain answer collects to the end (the note-hold), as above.

## Card tests left for the manager (GPU)

1. **The plan's card test - stream a 300-token answer from ik2 on a T4.** Start a CUDA saguaro-ik2 config on the
   T4, then a streaming chat request (stream:true) with a prompt that draws a long answer (max_tokens >= 300,
   thinking on - the default). Watch the SSE chunks' arrival times: **the first content chunk must arrive long
   before the last** (roughly one chunk per decoded token, spread over the decode), not a single burst at the
   end. This is the end-to-end proof on real hardware that the read path, the engine flush and the SSE layer all
   stream.
2. **The same on the Mac (saguaro-ik2-metal).** The report came from the Mac, so the decisive check is there:
   stream a long answer from saguaro-ik2-metal on the Mac and confirm the first content chunk arrives long
   before the last. If it streams on the Mac, the reported symptom does not reproduce on the current tree and was
   either the thinking-off note-hold (item 3) or already gone.
3. **Isolate the note-hold.** On either card, send the same request with thinking off
   (`reasoning_effort: "none"` / `enable_thinking: false`) and a prompt the model answers **directly** (no note,
   a short single-line answer). Expect the answer to arrive as one chunk at the end - that is the note-hold, by
   design. Then send one that draws the recorded note shape (a note then a second message): the answer should
   stream from the second message. This tells the manager whether the reported request was thinking off.

## Open questions

1. **Which configuration did the reported request use?** The symptom reproduces only for a thinking-off plain
   direct answer (the note-hold). Thinking on streams. If the Mac's request was thinking on, the current tree has
   no fault to fix and the observation needs the Mac card test (item 2) to localise - it may be macOS-specific,
   a stale Metal binary, or already resolved.
2. **Is the note-hold's cost acceptable, or should it change?** It trades streaming for correctness on thinking-
   off plain answers. The options, all product decisions I did not take unilaterally:
   - keep it as is (correct notes; short plain answers arrive at once);
   - make it configurable (a run-config / per-request switch) so a streaming-first deployment can turn the hold
     off and accept the note going to the answer;
   - lower IK2_NOTE_MAX so longer answers stream sooner - but that releases long notes as the answer too (the
     recorded vault note is ~400 characters), so it trades one case for another;
   - revisit the prompt so a thinking-off request opens a thinking segment for the note - but 71b77f7f1 is
     explicit that "Prompts do not change", and the hold exists because the model reasons in the text segment
     anyway at effort 0.
   How often the model answers directly (vs. writing a note) at effort 0 is not known from the repo - the five
   recorded Small answers all write a note. If direct answers are the norm on the Mac's model (Mini?), the hold
   would collect most thinking-off answers, and option 2 (configurable) is the likely fix.
3. **The Metal --serve mode is a day old** (9bb464fe1, 12-04). It is correct in source and speaks the same
   protocol the fake and the CUDA engine do, but it has not run on a card here. Card test item 2 is its first
   real streaming check.
4. **No GPU was touched.** Everything above is CPU-only against a fake engine; the spread-out arrival is proven
   on the host, and the card tests are the hardware proof.

## Scratch (gitignored)

scratch/fake_ik2_engine.py and scratch/repro_*.py (the investigation's fake engine and the stream/HTTP/note
repros). Nothing was written outside the worktree; no path outside it was read, listed or written; no GPU, no
engine binary, no NVML load.