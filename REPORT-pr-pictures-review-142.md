# pr-pictures-review-142 - picture chats: short turns without reading every picture again

Base: saguaro/q1-int-141l (HEAD 9cb6cab422). CPU only: no card run, no engine start, no GPU test binary.
Steps 1-5 done below; step 6 (card tests) named with pass rules, left to the manager.

## What was merged (step 1)

- `git merge --no-ff saguaro/pr-45` -> 2380cb7056 (clean, ort). One commit, authors' commits untouched.
- `git merge --no-ff saguaro/pr-47` -> 3f76ec0404 (clean, ort). Carries 0ffa2b2c40 (pr-46) then 7ada7cf12f.
- Diff vs base: 7 files, +269/-27: `serve/qfn_engine.py`, `serve/server.py`, `serve/test_vision_elastic.py`,
  `engines/qfn/include/saguaro_qfn/program/picture_keys.hpp`,
  `engines/qfn/include/saguaro_qfn/serve/read_beat.hpp`,
  `engines/qfn/src/program/admit_pics_test.cpp`, `engines/qfn/src/program/generate.cpp`.

## Verdicts

- **#45 (cache asked first, by the picture as it came) - TAKE.**
  `Vision.cached()`/`known()` (serve/qfn_engine.py:4165-4181) hash the raw bytes before normalize/scale;
  `_vision_encode_image` (serve/server.py:5487-5500) asks the cache before scaling and calls `up()` only on a
  miss; the `up()` closure in `prepare` starts an elastic encoder at most once per turn and `last_image_at`
  moves only when something actually encoded. A hit that has lost its file is dropped from the cache and
  re-encoded (correct, just slower). Two different raw inputs mapping to one entry would need the same
  sha256 digest - not a practical path. `sources` is FIFO-capped at 4096 and may evict entries still in the
  64-entry `cache`; that only falls back to `encode()`'s own normalized-data cache, never to a wrong answer.
- **#46 (img_keys: read only the pictures a turn goes over) - TAKE WITH OUR FIXES.**
  The engine half is sound: `adm_load_images` defers row reads when `count_pictures(f) == img_keys.size()`
  (engines/qfn/src/program/generate.cpp:20755) and `adm_load_rows` (generate.cpp:20825) reads only pictures
  with `start + n > resume` once the resume point is final (generate.cpp:21133). `count_pictures`
  (picture_keys.hpp:59-68) validates the magic and header fields and bounds every seek, so a cut-short or
  malformed file falls back to the old read-all path or a refusal. One fault found and fixed in our own
  commit (below): a client's own `strata_img_keys` could reach the engine.
  Saved chats of 1.4.1: confirmed by code. `ImgKey.hash` persisted in session files
  (engines/qfn/src/core/conversation_file.cpp:802-803, session_log.cpp:221-222) was
  `fnv(grid, embedding rows)`; with keys it is `fnv(grid, server key)`. A saved picture chat therefore
  matches nothing on its first turn after this change (re-read, as the PR says - "once"), and the re-read
  writes the new form. The fast lane is safe through the transition: `sl.pic_marks` from a row-hashed
  request never equals a key-hashed `marks`, so it refuses the lane.
- **#47 (fast lane takes a picture chat's short text turn) - TAKE.**
  `fl_take` (engines/qfn/include/saguaro_qfn/serve/read_beat.hpp:204-219) takes a picture request only when
  the slot is cached, the held ids are a strict prefix, the new tokens contain no `<|image_pad|>`, the
  server keys are present, the marks computed from the file equal `sl.pic_marks`, and the slot's
  `SlotRope.delta` equals the delta recomputed from the file headers (`read_picture_marks` delta,
  picture_keys.hpp:92). Every other mismatch refuses to the queued path; nothing is changed on refusal.
  A picture just before the new text is covered: the lane reads only cells >= held, which for text fall
  back to `cell + delta` in `SlotRope::at` (mrope.hpp:48-54), and a prompt ending in a picture is refused
  upstream (generate.cpp:20820), so held always ends in text. The new delta computation had no test;
  pinned in our commit. The header could not be compiled here (see Tests), so the lane's correctness rests
  on inspection plus the card tests below.

## Fault fixed (step 5, our commit a5984bb17a)

- **Client's own `img_keys` reached the engine.** `Service.run` (serve/server.py:8141) overwrote
  `sampling["strata_img_keys"]` only when `picture_keys` had an entry for the embeddings file. A request
  prepare left unrecorded - a video (keys deliberately not recorded, they would not line up with the
  file's records), or an encoder naming files non-hex - or a plain text request kept a client-supplied
  list, which `sampling_keys` (serve/qfn_engine.py:2155) sent to the engine. A matching count makes the
  engine take those values as the pictures' identity (`late` at generate.cpp:20755; marks at
  picture_keys.hpp:34), so a different picture of the same grid could be taken for the one a slot holds.
  The PR's test claimed "never a client's own" but asserted only the embeddings argument on the
  no-picture run.
  Fix: `prepare` now records `[]` for videos and non-hex stems; `run()` sets the keys only from that
  record, drops a supplied key when the record is `[]` or there are no pictures, and leaves files with no
  record at all (the model host's `.img1`, whose callers set the keys from prepare) untouched. The test
  now asserts the sampling key itself is gone in both cases.
- **Untested delta.** `admit_pics_test.cpp` gained 3 checks for `read_picture_marks`' delta
  (-4 for two 2x2 pictures, -1 for one 3x2 picture).

Residual, not fixed: a picture's identity with server keys is the first 8 bytes of the sha256 of the
normalized bytes plus its grid (serve/server.py:7304, engines/qfn/include/saguaro_qfn/program/picture_keys.hpp:34).
Two different pictures sharing those 64 bits and a grid would be taken for one; the same 64-bit limit is
already the host wire's (serve/server.py:7126-7131). The queued path is stricter than the lane here:
`adm_prepare` compares full embedding-row hashes (generate.cpp:20800) while `fl_take` compares 16 KiB
marks, so with server keys the lane trusts the 64-bit key alone - that is the #2228 design, recorded, not
changed.

## Tests (step 3)

CPU only, one module at a time:

- `python -m unittest serve.test_vision_elastic` - 33 tests, OK (incl. the 4 new PR-45/#46 cases and
  the strengthened keys test).
- `python -m unittest serve.test_vision_scale_server` - 31 tests, OK.
- `python -m unittest serve.test_picture_beside_answer` - 2 tests, OK.
- `python -m unittest serve.test_nemochonk_pictures` - 20 tests, OK.
- `python -m unittest serve.test_model_host.HostPicturesTest.test_the_picture_keys_decide_the_continuation` - skipped (needs the host binary; pre-existing).
- C++ host builds with `g++ -std=c++20 -I engines/qfn/include`:
  `admit_pics_test` 51 checks, `admit_text_parity_test` 61, `admit_reuse_test` 13,
  `admit_queue_test` 20, `conv_identity_test` 64 - all pass.

Take-it-out: reverting `serve/qfn_engine.py` + `serve/server.py` to base (tests kept) makes the 4 new
Python tests fail (3 failures + 1 error); reverting `picture_keys.hpp` to base makes `admit_pics_test`
fail to compile (`count_pictures` missing). Our fix commit: reverting `serve/server.py` to the merge
fails `test_the_engine_gets_the_pictures_keys` again.

Not built here: `engines/qfn/src/serve/read_beat.cpp` / `generate.cpp` need the full CMake include
setup and CUDA headers (first failure: `saguaro/mem/backend.hpp` not found without the build tree) -
they are GPU-gate targets, and the integration builds them once. No CUDA or HIP kernel file changed
(only host headers, host `generate.cpp`, and a host test), so there is no HIP part to syntax-check;
`picture_keys.hpp`'s `ftello`/`fseeko` and the `_ftelli64` Windows arms are host C, present on Linux,
Mac and Windows.

## Card tests for the manager (step 6, with pass rules)

1. **40-picture chat, short text turns** (2x P40, Qwen4-35B UD-Q6_K, `--kv-resident 32768`, elastic
   slots + encoder, as in the PRs): pass = TTFT for consecutive short turns in the 0.5-1.0 s band
   (vs 6.5-12.6 s on v1.4.0) and the log shows the lane taken; encoder starts for text-only turns = 0.
2. **Answer sameness through the lane**: 8 plain-colour pictures, 16 questions each about earlier
   pictures, lane on vs off: pass = 48/48 both, first-token probabilities differing no more than the
   text-chat lane/prompt difference on v1.4.0.
3. **Saved by 1.4.1**: restore a picture chat saved before this change: pass = first turn re-reads
   (reused 0), second turn reuses the slot state, answers correct.
4. **Spoofed keys**: send a picture chat with a client's `strata_img_keys` naming another picture of
   the same grid: pass = the engine does not reuse the other picture's state (reused 0 / full read).
5. **Resume with a new picture appended** (queued path): pass = only the appended picture's rows are
   read (timing in the `adm_load_rows` band, not the full-file band) and answers match a no-keys build.
6. **AMD gfx1201 (RX 9070 XT) and Mac**: pass = a picture chat's short text turn completes correctly
   (lane or queued path); no crash, no wrong-picture answer. No numbers claimed for either - the PRs
   measured P40 only.

## Open questions

- GPU builds (CUDA and HIP `strata`, Metal) of the merged `generate.cpp`/`read_beat.hpp` have not run
  here; the integration's full build is the check.
- The 3 s -> 0.4 s server-side figure for 40 pictures (PR-45) and the 6.5-12.6 s -> 0.5-1.0 s TTFT
  (PR-47) are the authors' P40 measurements, not reproduced; card test 1 above is the proof.
- Whether the 64-bit picture key should grow (e.g. two 64-bit halves on the wire) is a design call
  for the manager; the current limit is inherited from #2228 / the host wire.
