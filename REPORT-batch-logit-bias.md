# REPORT: batch-logit-bias

Batch slots now accept a request's `logit_bias` on CUDA/HIP and on Metal. Ken asked for this on 12-19 ("support them").

- Branch: saguaro/q1-mac-batch-logit-bias
- Base: int-14i 7dba61084
- Testing: Mac, CPU and the Metal build only. Live GPU tests have not run yet (listed below).
- CUDA/HIP builds: handed back to the manager, see BLOCKED.md.

## Commits

- **3bde78b71, engine**
  - `adm_parse` reads the `logit_bias=` key through `parse_slot_logit_bias` (`strata/core/logit_bias.hpp`), bounded at 1024 entries.
  - The slot's bias reaches the Verifier through `set_slot_logit_bias`.
  - CUDA/HIP `sample_rows` and Metal `metal_sample_rows` apply the bias.
  - New test: `tests/core/slot_logit_bias_test.cpp`.
- **5e1fa0b86, server**
  - The blanket batch refusal in `validate_request` is gone.
  - An engine without `logit_bias=1` is still refused.
  - Lists over `SLOT_BIAS_MAX = 1024` are answered 400 before anything is sent; nothing is truncated.
  - New test: `serve/test_batch_logit_bias.py`.
  - USING.md and SETTINGS.md now state the bound.
- **d15ffcc87, protocol doc**
  - `wire/schema.toml` documents the key on `bgen` / `bgeni`.
  - The generated files are regenerated with `tools/wire/gen.py`. The schema hash changes to `sha256:aab36e5d...`.
  - The replay fixture is re-recorded.

## Design

**Slot line.** There is no new wire format. The BGEN line already carried `logit_bias=<id>:<bias>,...`, built by `engine_key`: ids ascending, values `%.9g`, -100 meaning a ban. The server used to refuse before sending it; now it sends it.

**Engine parse.**
- Entries are counted before anything is allocated. A list longer than 1024 is refused with a message that names both numbers.
- The existing `parse_logit_bias` rules then apply:
  - ids must be inside the vocabulary, with no duplicates;
  - values must be between -100 and 100;
  - -100 becomes -inf (a ban);
  - banning every token is refused.
- A refused key is answered `BQ <slot> 0`, then `ERR logit_bias: <reason>`. The client receives that error; the driver does not retry it as a slot wait.
- `AdmReq.main_only` is replaced by a dense `bias` vector plus `bias_err`.
- All three admission sites set the slot's bias next to `set_slot_sampling`. An empty bias clears the previous request's, so a slot never inherits a bias.

**Verifier.**
- Each slot gets a dense host bias, a generation counter, and on CUDA a device copy allocated on first use.
- These are sized in `init_slots` and never resized while windows run.
- Only the last stage keeps the bias, because it is the one that samples.

**CUDA/HIP `sample_rows`.**
- A biased row, greedy ones included, is drawn again by `sample_tokens` on the device using `p.logit_bias`.
  - Greedy rows get the biased argmax.
  - Sampled rows apply the bias, then the penalties, then the filters and the temperature.
- The bias is uploaded once per request, and only when its generation changed.
  - It goes up on the window's thread after the window, never under a graph capture.
  - The device path was chosen over the host path because the host path would copy about 1 MB of logits per token.
- If the device copy cannot be made, the row is picked on the host by RowSampler. That is slower, but the request is never refused.

**Metal `metal_sample_rows`.**
- The slot's host bias is passed as `RowSampler::pick`'s bias argument, applied before the penalties.
- The greedy shortcut no longer skips a biased row.
- `b_out_`, the MTP verdict's input, holds the biased pick.
- The solo path `metal_sample` is unchanged.

**Unbiased rows.**
- Both backends now decide with `host_sampler::slot_row_redraw`, which redraws when `!greedy || penalised || biased`.
- Without a bias this is exactly the old test, so an unbiased row keeps the window's own pick, byte for byte. The CPU test pins this.

**MTP.**
- Drafts are still proposed without the bias and are verified against the biased pick.
- A banned draft is therefore rejected and never emitted.
- Heavily biased requests accept fewer drafts.

## Decisions to flag

1. **The 1024-entry bound refuses large ban lists.**
   - The old solo path took about 103K bans; `logit_bias_test` pins 103,215, and there is a 65,929-entry script ban.
   - Every QFN request is now a batch slot's, so those requests are refused with a clear 400.
   - The bound is cheap to raise: the bias is stored densely, so the cost per token doesn't grow with entry count.
   - To raise it, change `SLOT_BIAS_MAX` and `kSlotLogitBiasMax` together; a test pins them equal.
2. **Device memory.** A slot that has ever taken a bias keeps one n_vocab float buffer on CUDA: about 1 MB per slot.
3. **CUDA batch windows still apply no penalties.** That is unchanged. On CUDA, bias plus penalty means the bias only; on Metal both apply, bias first.
4. **Admission failure is logged, not refused.** If `set_slot_logit_bias` fails at admission, stderr says the bias was NOT applied. This should not happen, because the parse is sized from the same vocabulary.
5. **The solo GEN path still refuses.** Its "continuous batching is not supported" refusal is left alone; under `--serve`, GEN is only the measurement line.

## Tests (Mac, CPU only, no GPU taken)

**Metal build.**
- Configure and build both return 0, and `saguaro-qfn` links.
- Its ctest passes 3/3: runtime_hello, host_sampler_test and slot_logit_bias_test.
- CUDA's `sample_rows` is compiled here against the Metal CUDA-compat shim. That is a syntax check only.

**engines/qfn CPU build on arm64.**
- 121 of 144 tests passed, including logit_bias_test, slot_logit_bias_test, host_sampler_test and sampler_greedy_temp_test.
- 19 were not built: they use x86 AVX libraries.
- 4 failed, all on the Mac: sm75_series_test, arch_kernel_map_test, df2_head_q4_test and pipe_auto_test. Their sources don't include the changed headers.

**Serve modules, run one at a time.**

| module | result |
|---|---|
| test_batch_logit_bias | 10/10 |
| test_lone_in_main | 13 OK |
| test_logprobs | 19 OK |
| test_priority | 101 OK |
| test_hy4_frontend | 34 OK |
| test_inkling2_frontend | 46 OK |
| test_vision_elastic | 29 OK |
| test_delete_qe_refusals | 13 OK |
| test_batch_admit_fallback | 14 OK |
| test_dashboard | 109 OK |
| test_wire_codec | 11 OK |
| test_wire_replay | 6 OK |
| test_wire_handshake | 11 OK |
| test_server | 253 run, 1 failure |

- test_server's failure is `test_sse_sets_tcp_nodelay`: getsockopt returns 4 rather than 1 on macOS. It is unrelated to this change.

**Tools.**
- The wire `gen.py --check` and `record_replay.py --check` are in sync, and the wire C++ codec, fuzz, handshake and replay tests pass.
- `gen_region_map --check` and `check_env_ban` both return 0.
- test_settings_schema: 45 OK.
- The full tools suite on the Mac had 67 failures and 30 errors. None are in code this branch touches; most are Linux, CUDA or ROCm setup and build tests. The base was not run for comparison.

## Live Metal tests still to run (they need a GPU window)

Run on a spare port with `--batch 2`.

1. Ban: bias Paris -100 on one greedy slot. The answer changes and Paris never appears.
2. Force: bias " London" +100. London is picked.
3. Two slots at once, one biased and one not. The unbiased answer is byte-identical to the same request alone. Then a later request on the formerly biased slot comes out unbiased.
4. Bias plus penalty, with the same seed twice. The banned token never appears and both runs give the same text.
5. Sampled ban across 20 seeds. The banned token never appears.
6. With MTP drafts on, tests 1 and 2 still hold.
7. Greedy unbiased tok/s on 1 and 2 slots is within noise of the int-14i build.
8. The bound: 1025 entries gets a 400, and 1024 entries is answered.

## Left for the manager on Linux

See BLOCKED.md:
- the CUDA sm_75 build;
- the HIP syntax check;
- the CUDA ctest targets;
- sampler_parity on the GPU;
- the live list above on a CUDA card.

## Bound raised

The manager decided flag 1: the 1024 cap is gone (Ken: refuse only when nothing else can work). The slot's bias is dense, so it costs the same at any count. The 1024 lines above (decision 1, live test 8) are superseded by this section.

- **New bound: one entry per vocabulary id.** Only a list longer than the vocabulary, or one that fails the existing parse rules (id outside the vocabulary, duplicate, bad value, every id banned), is refused, as "N entries for a vocabulary of V - at most one per token id (the request is refused, not truncated)". Nothing is truncated.
  - Engine: `parse_slot_logit_bias` counts against `vocab`; `kSlotLogitBiasMax` is removed.
  - Server: `slot_bias_error(n, vocab)` in serve/logit_bias.py; `SLOT_BIAS_MAX` and `StrataEngine.logit_bias_max` are removed. `Service.check_request` takes the vocabulary from its tokenizer, the same one it checks ids against, so a valid list cannot exceed it; the count check stays for clarity. The QFN driver's `validate_request` gets no vocabulary and does no count check.
  - `test_the_bound_matches_the_engine` pins the two sides' check and wording.
- **Length limits on the path for a 100K-entry list (~1.09 MB of BGEN line).** None truncates or refuses, so the list stays on the slot line; no side file or separate frame is needed.
  - HTTP body: `body_limit()` is 256 MiB by default (`SAGUARO_MAX_BODY_MIB`). A 100K-entry JSON object is about 1.5 MB.
  - Driver writer: `EngineClient.send` and `legacy_driver.send` write the line whole under the write lock, with no cap.
  - Engine stdin reader: `getline_fd` in generate.cpp reads 4 KB chunks into an unbounded `std::string`. No fgets or line buffer is involved.
  - Wire-3 codec: `MAX_FRAME` / `kMaxFrame` is 256 MiB, and that codec does not carry this text line yet anyway.
- **Parse cost.**
  - Engine: 2.3–5.4 ms per parse of a 100,000-entry ban over the 248,320 vocabulary (Release, M2 Max, two runs of slot_logit_bias_test).
  - `adm_parse` now has a `want_bias` flag. The out-of-line scan, which re-parses already-taken lines whenever the queue changes, skips the key. Admission still parses it about 2–3 times, roughly 5–15 ms on the serve thread for each such request.
  - Server, for the same list: `logit_bias_of` 48 ms, `engine_key` 91 ms (cached for repeats), `validate_request` 0.8 ms.
- **Tests.**
  - slot_logit_bias_test: n_vocab entries are taken; n_vocab + 1 and a duplicate are refused; the 100K parse is timed. Metal ctest 3/3.
  - serve.test_batch_logit_bias: 10/10. This includes a 100,000-entry ban riding the BGEN line whole through the driver's real generate() against the fake engine, and every id once being taken by check_request.
  - Serve modules re-run: test_lone_in_main 13, test_logprobs 19, test_priority 101, test_hy4_frontend 34 (3 skipped), test_inkling2_frontend 46 (1 skipped), test_vision_elastic 29, test_delete_qe_refusals 13, test_batch_admit_fallback 14, test_wire_codec 11, test_wire_replay 6 — all OK. test_server: 253 run, the same single macOS failure as before (`test_sse_sets_tcp_nodelay`).
  - Wire tools: the 4 cpp tests are OK, and gen.py and record_replay.py `--check` are in sync (schema hash sha256:d467eb62...).
  - Checks: gen_region_map rc 0, check_env_ban rc 0.
  - The Metal build compiles and links.
- **Live test 8, replaced:** a 100K-entry standing ban is answered, the banned ids never appear, and admission adds only milliseconds.
- **Commits:** 732243ab9 (engine, test), abad47723 (server, tests, docs, wire).

## Live test 1

The first live Metal run (Qwen4 UD-Q4_K_XL, 2 slots, server at f78ae0c6f) showed that bias had no effect at all: bans, forces, a 100K-entry ban and ignore_eos were all ignored. The run raised no error.

- **Root cause.**
  - `Verifier::set_slot_logit_bias` only keeps the bias on the stage where `last_stage()` is true. The solo `set_logit_bias` has the same `le_ < n_layers` early return.
  - `last_stage()` tests `le_ == g_->n_layers`. The Metal window's verifier never sets `le_`: `Verifier::init` hands off to the Metal window before the CUDA code that turns -1 ("to the last layer") into `n_layers`.
  - So on Metal the call returned success without storing anything. `metal_sample_rows` never saw a bias, and every slot answered unbiased. ignore_eos sends its bans on the same key, so they were lost the same way.
  - CUDA was not affected: there `init` sets `le_`.
- **Fix (fd6fe958e).** Every bias site now asks `sampling_stage()` = `strata::core::slot_bias_stage(le_, n_layers)`, which is true for -1 or the last layer. `last_stage()` is unchanged, so no other caller is affected.
- **Permanent stderr lines, so the next live run shows what happened:**
  - At admission the bias is read back from the sampling stage, and stderr says either `saguaro batch: slot N takes a logit_bias of K entries (B bans)` or `... was NOT applied (<why>)`.
  - The verifier counts the rows each request had picked with its bias, on the CUDA device path, the CUDA host fallback and Metal.
  - At the slot's end: `slot N: its logit_bias applied to R rows`, or `WARNING its logit_bias applied to none of its P rows - a path that cannot apply it picked them`.
- **Tests.**
  - slot_logit_bias_test pins the stage rule: -1 and the last layer keep the bias, an earlier stage of a split passes it on.
  - test_batch_logit_bias.SamplingStage pins that `set_logit_bias`, `set_slot_logit_bias`, `slot_logit_bias` and `slot_bias_rows` call `sampling_stage()` and never `last_stage()`, and that the admission lines exist.
- **Duplicate ids (f56d2b3c0).** `{"5": -1, "05": -2}` is now refused with a 400: "logit_bias: token 5 is named twice". This matches the engine's parser and serve/logit_bias.py, which already refused duplicates.
- **Seeds not reproducing: not fixed, cause not found by reading.**
  - My code is not the cause. Bias was never stored on Metal, so every row took exactly int-14i's path.
  - The sampled pick is Philox(seed, position) on the window's logits, with the penalty history taken from the slot's own tokens. Nothing in int-14i's merges (slot-alone-speed-14 is CUDA-only; mu-2-mac-drain is memory pressure) changes that.
  - The likeliest cause is that the two runs had different logits. The second run reuses the first's prompt K/V from the slot cache, while the first read the prompt fresh, and the windows are shaped differently with MTP. A sampled pick flips at a near-tie even when greedy decoding stays the same.
  - Re-test 4 below settles it.
- **Solo greedy speed: not caused by this change.** For an unbiased row the only added work is one pointer test before the unchanged shortcut. There is no logits copy and no row read, and admission adds one vector compare. With the memory-pressure give-backs during that run, re-test 5 is needed.

### Live re-test list
1. The stderr on each request shows `takes a logit_bias of K entries` and, at its end, `applied to R rows`, with R > 0. No `NOT applied` or `WARNING` lines.
2. Ban {57590: -100}: the answer is not "Paris". Force {6924: 100}: the answer is " London" repeated. Repeat with 2 concurrent slots, one biased and one not; the unbiased one must be byte-identical to running alone. Then a reused slot with no bias must answer "Paris".
3. ignore_eos with max_tokens 30 runs to 30 tokens. The 100K-entry ban is answered and avoids every banned id.
4. Seeds: same prompt, temperature 0.7, seed 42, penalties as before, run 3 times. Note BRA reused= on each run. If runs 2 and 3 (both reused) match each other but not run 1, it is cache reuse, not seeding. Repeat with `"strata_checkpoint": false` and with --mtp removed.
5. Greedy unbiased tok/s on 1 slot, against beta.8, with no pressure give-backs in the log.
