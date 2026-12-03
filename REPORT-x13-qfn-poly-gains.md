# REPORT-x13-qfn-poly-gains.md — X13: PolyStrata's shared-path gains into engines/qfn

Branch `saguaro/q1-x13-qfn-poly-gains`, base dev tip c13dfb561. No GPU touched: the box has no
nvcc/hipcc (same as X6/G14), so the GPU builds and every card test are the manager's list below;
everything CPU-side was compiled and run here. Everything read/written stayed in this worktree;
command logs are under `scratch/`.

## 1. What the plan asked, per gain (section 3 / section 4.2 of ref/ROADMAP-polystrata.md)

The snapshot (`ref/polystrata/engine/src/poly`, partial by design — open question 6 there) holds
PolyStrata's poly layer only: `gdn_mma.hpp` is an API wrapper whose kernel lives in
`strata/kernels/gdn_mma.hpp` (not seeded), `mmq.hpp` + `mmq.cu`/`mmq_own.cu` are complete,
`stage_copy.hpp` is complete, and the route-prior arrives as `--cache-bias` (the string
`STRATA_ROUTE_PRIOR` does not exist anywhere in the snapshot; `guesses.hpp` is the draft-window
policy, not a router prior). `Q8_KV.md`/`DETAILS.md` were not seeded either. `ref/PERF-LEDGER.md`
is cited all over `docs/DIVERGENCE.md` but is not in this worktree — its rows could not be read
here (X6 carried the same open question).

| Gain (PolyStrata) | What it does there | engines/qfn equivalent | Exact? | Decision |
|---|---|---|---|---|
| chunked GDN prefill on tensor cores (`gdn_mma*`, `STRATA_GDN_MMA`) | MMA chunked GDN prompt; sm_86/89/120/121 + a Volta m8n8k4 arm; **sm_75 not enabled**; KL-vs-stock median 0.00014, 1/20 prompts change top token → opt-in + KL gate there | **x6**: `SAGUARO_GDN_CHUNKED_SM75`, the chunked recurrence ported to our tc_sm75 FP16 m16n8k8 series — branch `saguaro/q1-x6-qfn-gdn-chunk-sm75`, T4 kernel 1.74–2.0x, KL 0.0061 / top-1 96.78 % (docs/DIVERGENCE.md item 11); not in base dev yet | no (upstream's is answer-changing too, hence its own opt-in) | **compared, not ported** (plan: do not duplicate x6; and the kernel source is not in the snapshot — only the poly-side wrapper/control) |
| `--kv q8_0` for qwen35moe | halves long-context K/V on 16 GB cards (Metal auto-on for qwen35moe; CUDA a flag) | none — q36 stores K/V FP32 and feeds attention FP16 operands (k_kv_f16); Q8 KV never shipped anywhere in qfn (the ik2 Q8_32 precedent: PR-#1208-LATER) | no (cache format changes rounding) | **not ported**: kernels not in snapshot (strata/kernels), no Q8_KV.md, and it is a feature (cache format + both attention shapes + session formats + elastic), not a sweep item. Recorded as needing its own plan |
| `STRATA_POLY_STAGED_TILES` — size-class MMQ launches for staged experts | the prompt's grouped MMQ launch split per row-count class; a launch's tile is as wide as its class's largest expert; results the single launch's to the bit except where llama.cpp stream-k splits a tile's sum (`Mmq::split_exact`) | main chain: the *idea* exists as row-count-ordered 16-expert groups (`SAGUARO_MMQ_RESIDENT_SORT_NE` / `SAGUARO_MMQ_GROUP_SORT`, prefill.cpp:4625) — compared, not duplicated; **q36 had nothing**: one launch over all 256 experts, tile width from the layer's hottest expert | exact where `whole_tiles()` holds (same no-stream-k claim, our own predicate — the one the GROUP_SORT rule uses) | **ported** as `SAGUARO_Q36_STAGED_TILES` (default off) |
| `STRATA_ROUTE_PRIOR` (0.2.7; the snapshot ships it as `--cache-bias F`, 0..16, `route_cached()`, qwen35moe + inkling only) | router scores get +F for VRAM-resident experts, picks biased on-card, weights re-softmaxed from the unbiased scores; upstream's own note: +15 %/+37 % answers on a 12 GB card, answer wording changes → gate | none (turbo-skip and residency tables change *what runs where*, never the router scores) | **no** — changes which experts compute a token | **not ported**: not exact, and no KL measurement exists in the snapshot; the engine's own floor is a live-x-live 0.0064 with a 1.5x bar (DIVERGENCE:165), and its measured answer-changing comparisons (tail-skip 0.0110, select-TC 0.0059) sit right at/over it — a routing change of this class can only be admitted by a card KL run, which we cannot do here. Carried as an open question |
| `STRATA_POLY_STREAM_STAGE` — SSE2 staging copies | non-temporal CPU stores into upload-only expert staging buffers, sfence before completion is published | none — the stager's ring copies were plain memcpy; q36's own staging has **no CPU copy** (pinned arena → DMA), so no app site there | exact (same bytes by construction; PolyStrata's header says so and only allows upload-only destinations) | **ported** as `SAGUARO_STREAM_STAGE` (default off) |

Expected gains on our fleet (stated, not measured — no card here):
- **Staged tiles** — q36 prompt/read speed wherever the MMQ prompt path runs with a row-count skew
  (hybrid layers streaming experts are the poly case itself): T4 yes (int8 MMQ on Turing),
  P40 only where MMQ runs at all (K-quant products are `SAGUARO_MMQ_KQUANTS`-build opt-ins),
  RX 9070 XT: `whole_tiles()` refuses CDNA stream-k, so the switch self-refuses there — the right
  answer with no card data. Upstream evidence is an RX 5700 XT fill-rate figure (median 15-row
  experts → 43 % useful columns); a T4 number needs the A/B.
- **Stream stage** — host staging wall time on the T4 boxes (the measured 8192-token chunk once
  spent 1.5 s of its 3.9 s on host staging, prefill.cpp's own comment); old-Xeon AVX1 boxes have
  SSE2, so they are the expected winners; ARM (DGX Spark) builds take the documented memcpy
  fallback and say so.
- Both are the exact kind the roadmap wants taken through the sweep; exact-but-break-even
  verdicts after the card A/Bs belong in `logs/strata/FUTURE-IMPROVEMENTS.md` — the manager's
  file, not created here (the plan says so). Candidate line, if the A/Bs come back flat:
  "SAGUARO_Q36_STAGED_TILES / SAGUARO_STREAM_STAGE: exact, flat on the T4 — may win on other
  cards (upstream: RX 5700 XT fill rate / its staging CPU)".

## 2. What changed (commits)

1. `7eed2f5d3` — **SAGUARO_Q36_STAGED_TILES** (q36 prompt MMQ size classes).
   `engines/qfn/include/strata/prefill/mmq_staged_tiles.hpp` (new; host-only rules, MIT-attributed:
   poly's parse incl. its `< 100000` bound, ≤ 7 counts and trailing-comma acceptance, its `tile_of`,
   per-class bounds tables over the whole expert range — members get their rows, every other expert
   an empty range — and the class-packed cursor layout the rows follow);
   `engines/qfn/src/qwen35/q36_engine.cu`: load-time gate (`whole_tiles` per layer type pair —
   refused once, said once), pinned/count buffers, `INFO q36_staged_tiles=<spec>`, and the split in
   `moe()`: rows land class-after-class (scatter cursors seeded from the same layout — the scatter
   kernel itself untouched), one `mctx->run` per non-empty class per product with the class's own
   bounds and `max_rows`; the first chunk prints "staged tiles ran: N size classes" (the ran-proof).
   Off is byte-identical behaviour: same scan, same `rbounds`/`maxr`, one launch (re-ordered only
   in stream order, same GPU order). `engines/qfn/CMakeLists.txt`: test registration.
2. `f95fa719c` — **SAGUARO_STREAM_STAGE** (streaming staging copies).
   `engines/qfn/include/strata/core/stage_copy.hpp` (new; PolyStrata's `stage_copy_streaming`
   verbatim, MIT-attributed, + the availability/switch/counter helpers); the prompt Stager's ring
   copies (`prefill.cpp`) and `FileExpertSource`'s upload path (`copy_blobs_upload` virtual on the
   base defaulting to `copy_blobs`; impl plumbing with an `upload` answer to the three host memcpys
   in `copy_from_files`/`copy_blob_impl`; the unbuffered `read_direct` batches are untouched —
   pread writes the destination itself). Gate line when the switch is read (streaming vs
   "unsupported CPU build; stock copies", poly's wording), `INFO stream_stage=1` + streamed
   job/byte counters printed once by `Stager::finish()`. `expert_source.hpp/cpp` carry it;
   CMake test registration.
3. `4f4e4ecc8` — `NOTICE.md` PolyStrata MIT paragraph; `docs/DIVERGENCE.md` QFN items 17–18
   (both switches: where, default, exactness and its gate, gains left "not yet measured — with the
   card tests" instead of invented).

`engines/qfn/serve/server.py` is not in the diff, so `serve/qfn_engine.py` owes no re-extraction
(git diff c13dfb561..HEAD touches no serve/ file); the new `INFO q36_staged_tiles=` /
`INFO stream_stage=` lines land in server.py's generic `INFO key=value` facts dict (server.py:1277),
which tolerates unknown keys — no serve change was needed or made.

## 3. Runs (CPU only, one at a time; logs in scratch/)

- `g++ -std=c++20 -Wall -Wextra -Werror` build + run of `tests/prefill/mmq_staged_tiles_test.cpp`:
  **ok, 0 failures**; same file at `-std=c++17`: **ok** (`scratch/x13-test-mmq_staged_tiles.log`).
- `g++ -std=c++20 -Wall -Wextra -Werror` build + run of `tests/prefill/stage_copy_test.cpp`:
  **ok, 0 failures** (streaming available on this x86-64 box; c++17 `-fsyntax-only` also clean;
  `scratch/x13-test-stage_copy.log`).
- `tools/check_hip_compat.py`: **rc 0** — "every CUDA name ... has a mapping, no inline PTX, no
  void* arithmetic" (`scratch/x13-check_hip_compat.log`, run before and after all commits).
- `tools/check_pre75.py`: **rc 0** — 167 Pascal-tier sources, every sm_70+ intrinsic guarded
  (`scratch/x13-check_pre75.log`; the two new headers are host-only, the q36 edit adds no intrinsics).
- No nvcc/hipcc on this box: the changed CUDA/HIP translation units (q36_engine.cu, prefill.cpp,
  expert_source.cpp) were **not** compiled here — the manager's builds are the gate (same situation
  as X6's kernels.cu). No GPU, no card, no nvidia-smi; `ref/` and `scratch/` only elsewhere.

## 4. Left to the manager (GPU list)

1. CUDA sm_75 build + the HIP syntax check / gfx1201-gfx1100 build (both switches compiled
   default-off first: off must be byte-identical to today's binaries' behaviour).
2. q36 on a T4 with `SAGUARO_Q36_STAGED_TILES=8,16,32`: expect `INFO q36_staged_tiles=8,16,32`
   + the "staged tiles ran" line; greedy-token **identity** vs off (the exactness claim — if the
   T4's configs stream-k the switch should instead print its refusal and stay on one launch);
   read/prefill A/B on prompt-heavy requests (2K/8K reads; the hybrid streamed layers are the
   upstream case) and decode-flatness. Same smoke on a P40 (MMQ availability there follows
   `fits()`/the K-quant build) and a 9070 XT (expect the documented stream-k refusal under HIP).
   A parity harness worth reusing: compare a layer's `mq_gu`/`eparts` rows on/off at one chunk.
3. `SAGUARO_STREAM_STAGE=1` on the T4 box (old Xeon): `INFO stream_stage=1 ...` proof line, token
   identity vs off (bit-exact copy), stager wall time / long-read tok/s A/B; a refusal smoke on
   any ARM host (unsupported-CPU line, tokens identical).
4. Full CPU ctest (picks up `mmq_staged_tiles_test`, `stage_copy_test`; expect the same two
   box-environment `pool_*` NUMA failures X6 recorded on this container).
5. GDN: nothing owed here — x6 owns the chunked-recurrence card list; its branch is unmerged.

## 5. Open questions

1. `ref/PERF-LEDGER.md` and `logs/strata/FUTURE-IMPROVEMENTS.md` are outside this worktree — the
   manager records the break-even lines there (candidate wording above) after the A/Bs.
2. x6 (`SAGUARO_GDN_CHUNKED_SM75`) is still a branch; the T4 read A/B for staged tiles should run
   on a build that also carries x6, or the two read-path wins will contaminate each other's
   baselines.
3. Route-prior/`--cache-bias`: do we ever want it as a KL-measured opt-in (bias sweep on a 12–16 GB
   card, KL vs the 0.0064/1.5x floor, `+15 %/+37 %` reproduced here or not)? Snapshot gives no bias
   default; unmeasurable without a card.
4. `--kv q8_0` for q36: needs its own feature plan (kernels absent from the snapshot; session and
   elastic-KV interactions).
5. Should `SAGUARO_Q36_STAGED_TILES` ship a default class list (poly defaults its cached experts to
   {32,128})? Left fully off per the plan ("default OFF until the card test").
6. The peer/remote expert path (`RemotePrefillSource::copy_blobs`) keeps stock copies (upload
   default delegates); reconsider if profiled.
7. New INFO keys are logged-only today; add `q36_staged_tiles`/`stream_stage` to the Monitor tab if
   wanted.
