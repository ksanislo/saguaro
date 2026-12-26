# REPORT-host-logprobs-142 - logprobs from the model host

Item (ref/FOLLOWUPS-141.md): `Glimmer: "logprobs": true` is accepted but returns no entries and no error -
return them or refuse.  Done: the model host now writes, for every token of a request that asks, the token's
logprob and its row's top N - OpenAI's convention as src/ds4/ds4_logprobs.hpp defines it (the softmax over the
post-penalty logits at temperature 1, before top_k / top_p / min_p; QFN reports none, DS4 does, and its host
reference is what this ports).  A request that does not ask pays nothing and is bit-identical.  Six commits:
e49136aeaf (wire), 59c9c5b186 (sampler-side reference + unit test), 1c4a7daacb (host loop / engine server /
host_main), f3c52ec8ec (serve), a6c1fe235d (C++ tests), a8720448fc (Python tests).

## What changed (file:line)

**The wire** (e49136aeaf): `blp`, kind 76, engine->server (wire/schema.toml:1286-1300): `{slot: i32, lp: str}` -
the LP line's fields verbatim (`<id> <logprob> <id>:<logprob> ...`, -inf/nan as printf spells them, %.7g), so
the JSON frame carries no inf/nan number.  Generated: runtime/wire/wire_gen.hpp:635,758-759 (`Blp`,
`encode_blp`/`decode_blp`), wire_gen.cpp, serve/wire/wire_gen.py; docs/WIRE.md; the replay fixture re-recorded
(wire/fixtures/replay-exchange.frames, 527 bytes - the hello frames carry SCHEMA_HASH);
runtime/wire/tests/wire_gen_test.cpp gained the Blp ROUNDRIP block.  54 messages,
sha256:5bf24851cf3d58d82cea7b370beebfd33b1b0becb9a9e75dadbc5a6a2d292a2b; `tools/wire/gen.py --check` clean.

**The reference** (59c9c5b186): runtime/sample/include/saguaro/sample/logprobs.hpp - `kTopLogprobs` (:23),
`LogprobRow` (:27), `lp_before` (:36), `logprob_row` (:43, over the sampler's own `candidate_score`, the sum in
double, an all -inf row's chosen logprob NaN as the reference's), `lp_fields` (:76).  Port of
src/ds4/ds4_logprobs.hpp; its test is runtime/sample/tests/sample_logprobs_test.cpp (root CMakeLists.txt:722).

**The model host** (1c4a7daacb, f3c52ec8ec): runtime/sched/include/saguaro/sched/host_loop.hpp - `Submit.lp_top`
(:89: -1 asked none, 0..20 asked, 0 the token's logprob alone), `Events::token_lp` (:121, default: the token
itself), `lp_row_for` (:298), `lp_host_`/`lp_rows_` (:350-351).  runtime/sched/src/host_loop.cpp - `emit`
(:980: the row's token goes out as `token_lp`, else `token`), `lp_row_for` (:790: one cell to the host when the
memory is device-backed, then `logprob_row`), `read_ended` (:748-771: the first token's row before its token),
`finish_group` (:1281-1305: the step's rows 0..a computed **before** any token is emitted - a token never goes
out without its row; a copy that fails ends the request with an error, `end_lost` when the device is gone; each
cell's row over that cell's own penalty window, `picks[i].hist + t*h`).  runtime/serve: `EngineServer::token_lp`
(engine_server.hpp:74, engine_server.cpp:325: the blp, then the token's batch_token, in order under one lock);
the reader's `logprobs=<n>` (engine_server.cpp:242-250, clamped 0..20 at intake).  app/model_host/host_main.cpp:1043:
INFO `logprobs=20` - the server passes a request's logprobs through only to an engine that says it reports them,
and /health's capabilities say what it reports.

**The server and its driver** (f3c52ec8ec): serve/logprobs.py - split out of serve/server.py (TOP_LOGPROBS_MAX,
LOGPROB_FLOOR, logprobs_of, logprobs_asked, LpToken, parse_lp, lp_attach) so the engines' drivers and the server
share one definition; serve/server.py:1348-1353 re-exports every name (the QFN/DS4 LP-line path is untouched).
serve/model_host.py:202-209 - `_sampling_kv` sends `logprobs=<n>` when the request asks; :537-539, :566-586 -
`generate()`: the blp buffers the next token's row, the batch_token pairs it into an `LpToken`; a missing or
another token's row raises ValueError("the model host did not write the logprobs of a token it wrote") - the
clear refusal, never a missing entry.  An unasked request: no key, no blp expected, plain ints.

## Decisions

- **No feature switch, and why**: the request's own `logprobs` kv is the switch - finer than a load-time one
  (off for every request that does not ask, which is the overwhelming majority) and the wire's own pattern (as
  logit_bias, rank and prio ride the same table).  Unasked: bit-identical - one map find per bgen, no copy, no
  blp, no host pick forced, no row computed; there is nothing to say "is on" at load, the INFO line is the
  capability the server checks against.
- **lp_top = 0 is asked** ("logprobs": true, no top_logprobs): the token's logprob alone, no alternatives -
  the key's presence asks, its value says how many (hence the -1 default, not 0).
- **Drafted tokens**: a written token's row is the row of the state after every token before it, over that
  token's window - drafting changes no token and no row; the C++ test checks the drafted run's rows equal the
  plain run's.
- **The picker's last bit** (runtime/sample/include/saguaro/sample/picker.hpp:9-11): a row whose logprobs are
  reported is picked on the host (`card_can()` false - the card path cannot give the row's logits); the host and
  the card give the same token except at the last bit of a float, as picker.hpp documents.
- **Version skew**: a new server + an old host: INFO has no logprobs, `check_request` drops the keys (answered
  without them, as 1.4.0); an old server + a new host: the handshake's schema_hash refuses (ERR-12), one line.
- The build shows one pre-existing warning (engine_server.cpp:52, `str()` unused) - there before this change.

## Tests (counts)

- sample_logprobs_test (new): the port against a plain log-softmax in double, hand-known rows, the penalties
  over a window, the logit bias, k of 0/1/20/25/negative, ties (the lower id), -inf/NaN rows, the blp fields
  read back as serve/server.py's parse_lp reads them.  **ok**.
- host_loop_test lp_cases (host_loop_test.cpp:1550, oracle :1475), **both seats** (host + gpu::fake): the toy's
  known logits (`toy::write_logits`, exposed) against the test's own transcription of the penalties - k of
  0/1/3/20/25 (5 runs), drafted (draft=3, accepted > 0), penalties (last_n=4, repeat 1.3, freq 0.2, presence
  0.1) plain and drafted (the drafted run's tokens and rows equal the plain run's - the row-t index), a stop
  token (its row too), not asked (no rows).  10 runs x 2 seats, every written token's id, logprob, alternatives
  and the loop's own pick checked.  **OK**.
- serve/test_model_host.py: FakeHostTest (:498, a wire-3 stand-in host: the row pairing, the missing row and
  another token's row each refused with the clear sentence, the host goes on) **4 tests**;
  test_logprobs_of_every_written_token (:163, the real toy host at the driver: 12 tokens, drafted, each row
  against the toy's known logits in Python; unasked plain) **1**; test_logprobs_over_a_real_host (:852, the real
  server over the real host: whole and streamed entries, greedy consistency - the written token is the row's
  first and its logprob the row's, the list descends - top_logprobs 0, not asked none) **1**.  The class **60
  tests OK** (24 skipped: no fake-card run asked; while a card hold is live HostServerTest needs
  SAGUARO_HOLD_DIR pointed at an empty folder, as tests-ignore-card-hold prescribes - the toy host is CPU).
- serve/test_logprobs.py **19 OK** (the server's plumbing over its fake engine, unchanged; the re-export keeps
  its imports).  Wire: tools.test_wire_cpp_codec + serve.test_wire_codec + serve.test_wire_replay **18 OK**.
  scheduler_replay_test **OK (50 checks)**; host_pictures_test **OK**.
- A smoke check outside the tests (scratch/lp_smoke.py): the host's first-token logprob -0.0179034 against an
  independent Python computation of the toy's logits, -0.01790340358082787 - the wire path exact.

## HIP / CUDA

No HIP or CUDA translation unit changed: logprobs.hpp is host-only, the loop / engine server / host_main changes
are CPU C++, the drivers Python.  The device seat's tests run over gpu::fake (host memory underneath), so there
is no changed-file `-fsyntax-only` pass to run (the 668-file sweep is the integration's, per ref/RULES.md).

## What a card run must show

1. A real Glimmer and NemoChonk run on a card with `"logprobs": true`: the entries' values sane over real
   logits, and the device-backed row copy (lp_row_for's one cell per written token) correct and cheap - the
   speed asked vs not asked.
2. The unasked path bit-identical on a card: the same tokens, no blp, no rows (the CPU tests cover it; the card
   run confirms the device seat).
3. The picker's last-bit note observed, not fixed: with logprobs asked the rows are host-picked - tokens may
   swap where two close candidates differ at the last bit of a float (picker.hpp:9-11's documented case).
4. The standard card-run gate over the touched shared code (runtime/sched host_loop, runtime/serve): nothing
   else moves.