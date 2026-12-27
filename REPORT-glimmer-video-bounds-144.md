# REPORT-glimmer-video-bounds-144 - the server hunt's unproved list, settled

Base: saguaro/q1-hunt-serve-143 (tip 2bf632cf2a). CPU only, stand-in engines, nothing bound to a port. ref/RULES.md binds.
The plan: ref/REPORT-hunt-serve-143.md's "Second list", items 1-6 - for each, prove it with a failing test or show that it
cannot happen, then fix what is proved; item 1 first. Every fault below was proved by a test written against the unfixed
code first (each fails on the base, passes after the fix), then fixed. One line per item, then the detail.

## The six items, one line each

1. **`prepare_videos` runs unbounded and ignores a cancel** (serve/families/glimmer.py) - **proved and fixed** (643ffab304):
   a cancel now stops the work and removes its files; the limits (source size, decode time, frames, temporary disk) carry
   clear messages; two videos at once cannot fill the disk.
2. **A video-only request needs a tokenizer that names `<|patch|>`** (serve/families/glimmer.py `expand_ids`) - **proved and
   fixed** (808a277714): the image marker is named only when a picture is prepared, exactly as the video marker already was.
3. **`_apply_bdone` drops a malformed BDONE silently** (serve/qfn_engine.py) - **proved (the silence) and fixed**
   (faddcf734a): the old raise was not load-bearing; the drop stands and now says itself in the log.
4. **The EOS path is keyed on the engine's hard-coded default stops** (serve/qfn_engine.py) - **proved and fixed**
   (671c17ce3a): the driver reads the engine's own `--eos-ids` from the args it starts it with.
5. **Glimmer pictures over IMG1's MAX_SIDE are refused though the tower could read them** - **the report's example holds,
   its generality does not: proved and fixed** (ebe25c9d36): 9000 x 350 genuinely cannot be carried (the tower's own grid
   for it exceeds the bound - a bound, not a fault), but a picture like 8193 x 150 could be, and was refused; it is scaled
   to the tower's grid now, and what even that cannot carry is refused by name.
6. **`_resolve_name`'s shared-leaf rule changed one old case** - **not a fault**: the intended change (0c9fb5bcad, "a doubled
   tool name resolves only when its last part is one offered tool's leaf"), documented in the docstring and pinned by
   serve/test_glimmer_encoding.py:366; the module is green (38 tests), nothing to fix.

## Item 1 - the video step's bounds (serve/families/glimmer.py `prepare_videos`, serve/server.py)

What the hunt found, proved here: `prepare_videos` had no cancel parameter at all (the call sites never passed one, and on
the main chat paths no cancel event existed until after preparation finished), ffmpeg ran up to 300 s with no check
(`subprocess.run` blocks), a local source was read whole whatever its size (the URL path's body limit not applying to a
path), and every request decoded at once. The new tests failed on the base exactly so (TypeError on the cancel argument;
the over-limit file read whole; three concurrent videos all reaching ffmpeg).

- **A cancel stops the work and removes its files.** `prepare_videos` takes the request's `cancel`: checked before each
  video, while waiting for a slot (every 0.2 s), and inside the decode - `_run_ffmpeg` polls it and kills ffmpeg when it
  is set, then the `finally` unlinks the temporary file whatever happens (pinned: the file exists while the decode runs,
  is gone after, and ffmpeg was killed, not left to run on). The IMG1 blob is no file of the work at that point (it is
  written after preparation, and run()'s finally unlinks it - serve/server.py:7057's own rule).
- **The wiring.** On the main chat paths the cancel event was created after `prepare` returned, so a client that left
  during a decode was not even noticed until it finished: `_openai`, `_anthropic` and the Ollama handler now create the
  event and start `watch_client` before `prepare` and pass it; `Service.prepare`'s model-host branch checks it before the
  pictures and passes it to `prepare_videos`; the MCP loop's next round takes it too. The web app's `strata_resume`
  requests keep their by-design no-watch (the answer runs on if the connection drops).
- **The limits, named to the client.** Time: the 300 s decode bound stands ("the video could not be read (ffmpeg took
  longer than 300 s)"). Frames: the 600-frame cap stands (`-frames:v`, the tail dropped, not refused - the family's rule,
  unchanged). Temporary disk: new - a source over `video_max_bytes()` is refused before it is read, "the video is larger
  than 256 MiB (SAGUARO_MAX_BODY_MIB raises the limit)". The cap   is the server's media limit (`body_limit`, serve/
  server.py:9425) - the same cap a video over http(s) is already downloaded under (serve/server.py:3444-3457), so the
  same media from a local path meets the same limit; a local path is stat'd first (classified exactly as the loader
  classifies it, so a network share is never touched), and the length is checked again after the read for the race the
  stat cannot see. **The default refuses nothing that works today at a normal size**: the cap is 256 MiB (raised by
  SAGUARO_MAX_BODY_MIB, the operator's existing knob), and a local file under it decodes as before (pinned, real ffmpeg).
- **Two videos at once cannot fill the disk.** `VIDEO_PREP_AT_ONCE` (2) videos are extracted at a time (a
  BoundedSemaphore around each video's whole block), so the temporary disk the step holds is bounded - 2 x the cap, not
  every request's share of it - whoever asks; the wait for a slot ends with the cancel and needs no refusal of its own
  (whoever holds a slot ends within its bounds: the size cap's read and the 300 s decode). Pinned: three concurrent
  videos, two run with their two temp files, the third starts no ffmpeg, and cancelling it ends its wait; none is left
  behind.

Per RULES.md rule 7 (every change behind its own switch): these are the item's bounds, not a measured-against baseline
change - the cap reuses the operator's existing SAGUARO_MAX_BODY_MIB knob, the concurrency bound is a property the plan
names ("two videos at once must not fill the disk"), and the cancel path only acts when the client is gone. No switch.

## Item 2 - the eager image-marker check (serve/families/glimmer.py `expand_ids`)

Proved: the image marker was encoded and required even when `pics` was empty, while the video marker was named only when
a video was prepared - a pack naming `<|video|>` but not `<|patch|>` was refused a video-only request it could serve (the
new test: such a tokenizer, a video marker in the prompt, no pictures - refused by name on the base). The real Glimmer
pack names both, so this was a third-party-pack edge, as the hunt said. Fixed by making the two symmetric: each marker is
named only when its kind is prepared - the template writes each marker only for its own parts and user text's are escaped,
so a request without a kind carries no marker of it (the video side's own comment, now both). With pictures, the marker is
still required and refused by name (test_glimmer_pictures' refusal test still passes); the "more markers than pictures"
rule is unchanged.

## Item 3 - the silent malformed-BDONE drop (serve/qfn_engine.py `_apply_bdone`)

Was the old raise load-bearing? No: no test pinned it; the engine prints its BDONE with fixed printf forms
(`protocol_printf("BDONE %d %lld %s %.1f%s\n", ...)`, engines/qfn/src/program/generate.cpp:17685), so a broken one is
corruption in the line stream, not a state the engine reaches; the `nonfinite` end is read from the line's own word
(`f[3]`), not the parse; and the old raise failed a request after all its tokens were out - worse than keeping the
admission's figures. So the drop stands, and is no longer silent: one `[saguaro] a malformed BDONE line was ignored: ...`
line, the same stance tools/qfn/speed.py takes ("a malformed BDONE still ends the ask, but say so in the run record",
tools/qfn/speed.py:191-193). Proved by the new test: the figures stay the admission's and the log carries the line
(nothing on the base). "An error told as a success" is now an error said in the log.

## Item 4 - the EOS path's stop ids (serve/qfn_engine.py)

`EOS_IDS` was the hard-coded default pair {248044, 248046}; an engine started with `--eos-ids` (a real engine flag,
engines/qfn/src/program/generate.cpp:2364, its list rule `parse_i64_list` - commas or spaces) stops at those instead, and
a turn ended by one of them went unremembered when the consumer closed before the BDONE - the 142 fix's reach was
narrower than "the answer ended by itself". Proved by the new failing tests: a driver started with `--eos-ids 257`, an
answer ending 257, the consumer's break and close - the turn was not remembered on the base. Fixed: `StrataEngine` reads
`--eos-ids` from the args it starts the engine with (`_eos_ids_from_args`, the engine's own list rule; a value the engine
would refuse at its start leaves the driver on its defaults) and the finally's check reads that set. The other half is
pinned too: a token no stop names is not a stop, and its cut turn stays unremembered. `test_turn_metrics`'s patched
`EOS_IDS` still works (the engine reads the set at start, and the patch is up by then).

## Item 5 - the MAX_SIDE bound (serve/families/glimmer.py `prepare`, serve/img1.py)

The hunt's example holds: 9000 x 350 is inside the pixel budget, but the tower's grid for it is 12 x 321 - the target
8988 x 336, a side over IMG1's 8192 bound - so IMG1 genuinely cannot carry it, and the refusal is a bound, not a fault
(pinned: `grid_tokens(9000, 350) == (12, 321)`). The generality does not: the server scaled only over the pixel budget
(3,211,264), so a panorama like 8193 x 150 - inside the budget, side over the bound - passed through as it is and the
blob's bound refused it, though the tower's grid for it is 5 x 292, the target 8176 x 140, inside the bound: the tower
could read it and the request was refused a picture it could carry (proved by the new failing test). Fixed, following the
sibling family's own pattern (NemoChonk's prepare caps its sides, serve/families/nemochonk.py:104): `prepare` scales to
the tower's grid target over the budget OR over `img1.MAX_SIDE`, and refuses by name - naming the sides the request
carried, not a scaled picture the client never sent - when even the tower's grid is over the bound. Nothing that worked
is refused: a picture inside both bounds passes through as before, and an over-budget one scales as before.

## Item 6 - `_resolve_name`'s shared-leaf rule (serve/glimmer_encoding.py)

Not a fault. The change is 0c9fb5bcad's stated purpose ("a doubled tool name resolves only when its last part is one
offered tool's leaf" - never guess between two tools: with a bare "read" beside "files.read", "read.read" names neither),
it is documented in the function's docstring, and it is pinned by serve/test_glimmer_encoding.py:366
(`(READ + [FILES], "read.read", "read.read")`). The module ran green (38 tests). Listed by the hunt as a behaviour change
clients may notice; it stays one, by intent. No change here.

## Files changed

- serve/families/glimmer.py - items 1, 2, 5 (the video step's bounds and the marker symmetry; the picture's side bound)
- serve/server.py - item 1's wiring (the host branch's cancel; the three handlers' watch before prepare; the MCP round)
- serve/qfn_engine.py - items 3, 4 (the malformed-BDONE log line; the engine's own `--eos-ids`)
- serve/test_glimmer_video.py - items 1, 2's tests (BoundsTest, the marker test, the prepare-wiring test; the mocked
  ffmpeg moved from `subprocess.run` to `subprocess.Popen` - the mechanism changed for the cancel, the pinned command
  assertions are unchanged)
- serve/test_glimmer_pictures.py - item 5's tests
- serve/test_qfn_batch_stats.py - item 3's test
- serve/test_qfn_turn_reuse_stop.py - item 4's tests (`start_engine` grows an `extra_args`)

## Tests run and their results

One at a time, `/opt/llm/saguaro/.venv/bin/python -m unittest <module>` (the system python lacks jinja2), with
TMPDIR=scratch/tmp so every temporary file stays in the worktree:

- serve.test_glimmer_video - 24 OK (17 at the hunt + 7 new: 5 bounds, the marker, the wiring)
- serve.test_glimmer_pictures - 17 OK (15 + 2)
- serve.test_qfn_batch_stats - 14 OK (13 + 1)
- serve.test_qfn_turn_reuse_stop - 12 OK (9 + 3)
- serve.test_turn_metrics - 14 OK (the patched EOS_IDS still works)
- serve.test_glimmer_encoding - 38 OK (item 6's pin)
- serve.test_server - 253 OK (the real handler paths the cancel wiring moved through)
- serve.test_model_api - 28 OK (the Ollama path)
- serve.test_nemochonk_pictures - 20 OK (the shared host branch)

Each item's fault was proved first: the new tests fail on the base (the cancel TypeError, the whole read, the unbounded
concurrency, the refused video-only request, the silent drop, the unremembered custom stop, the refused-but-carryable
panorama) and pass after. No HIP file and no C/CUDA file changed - every change is Python - so there is no HIP syntax
check and no CUDA build to run, per the rules. Nothing was run on a card; no engine started.

## Left to the manager (card / built-host checks this job may not run)

None new. The hunt's three card items stand as they were (they concern the built host and the vision program, which this
job did not touch): test_model_host's HostEngineTest / HostPicturesTest (MODEL_HOST_TEST_TOY), the real host's Glimmer
picture and video requests (gl-pictures-141's card tests), and the `--vision-exe` keep on a freshly built host. When the
real video request is run on a card, what it must show is unchanged from gl-pictures-141: the video's frames come back at
the tower's grid, their spans in the prompt, the blob's records at their starts - this job only bounds what happens before
the encode (cancel, size, concurrency), and its defaults refuse nothing at a normal size.

## Open questions

- The size cap reuses SAGUARO_MAX_BODY_MIB rather than a video-only knob: one knob for "how much media a request may
  bring", consistent with the URL download path's existing cap. An operator with a larger media world raises it as today;
  a separate SAGUARO_VIDEO_MAX_MIB would split one decision over two names. (Decision, with the reason; easy to revisit.)
- The slot wait has no refusal of its own: a request behind two decodes waits (bounded by their 300 s caps, ended by its
  cancel) rather than being refused. The plan names the bound ("two videos at once"), not a queue policy; a refusal here
  would refuse what works.
- Item 3's stance - the drop stands and says itself - is the judgement call the hunt left open ("worth a look at whether
  the old raise was load-bearing"). It was not; if the manager wants the old fail-the-request behaviour, the log line
  names the site.
- The 600-frame cap still drops the tail without a message (the family's rule, "past it the tail is dropped, not
  refused", unchanged): a client asking for a 10-hour video gets its first 300 s. The hunt did not list it; noted because
  the plan asks for a clear message on the limits - the frame limit's message would be a refusal the family's rule forbids.