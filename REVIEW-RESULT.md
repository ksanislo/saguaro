# REVIEW-RESULT.md — X13 (QFN PolyStrata shared-path gains), read-only review

Verdict: **MERGE-WITH-NITS**

Reviewed `git diff c13dfb56108862064c95b5e97d7993a464574da8..HEAD` against
`PLAN-x13-qfn-poly-gains.md` / `REPORT-x13-qfn-poly-gains.md`. No GPU touched: the two named CPU
test modules were compiled and run, and the two read-only compliance checkers were run; the CUDA/HIP
builds and every card test stay with the manager (§Runs, §Left to the manager). No blocking
correctness defect found; the switch-off data paths are byte-identical and the exactness design rests
on an existing, already-gated invariant. Findings are all nits, listed below by impact.

## 1. Correctness of the ports (no bugs found)

**Staged tiles (`SAGUARO_Q36_STAGED_TILES`).** The class rules are correct and the port is exact
wherever the gate admits it:
- `staged_tiles_parse` (`mmq_staged_tiles.hpp:44-58`) matches PolyStrata's parse to the letter: the
  `<100000` bound, strict ascending, the 7-count cap (`out.size() < kStagedTilesMax-1`, cap enforced
  *before* the unconditional `push_back`, then `out.clear()` on failure), and trailing-comma
  acceptance (the comma is consumed by `end+1`, so `"8,"`→`{8}`, `"1..7,"`→size 7, `"1..8"`→refused
  whole). `mmq_staged_tiles_test.cpp` pins every one of these.
- `staged_class_bounds` / `staged_class_layout` (`mmq_staged_tiles.hpp:78-116`) tile `[0,total)` with
  no gap/overlap: a member of class k takes exactly `cnt[e]` rows, every other expert an empty range,
  classes laid side-by-side, and `cur[e]` seeds from `e`'s **own** class table
  (`tab[staged_tile_class(cnt[e])*(n+1)+e]`, `mmq_staged_tiles.hpp:113-114`) — the test verifies the
  partition, the per-class `most[]`, and the cursor identity.
- The engine wiring is consistent: rows go to `xq` class-after-class via the scatter cursors
  (`q36_engine.cu:2084`, `2095`), each product runs one launch per non-empty class with that class's
  absolute bounds (`d_ctab + k*(ne+1)`) and its own `max_rows=most[k]` (`q36_engine.cu:2106-2116`,
  `2120-2130`). `gu.n=ne` and `gu.total_rows=n_ent` are unchanged and correct: the MMQ grid is
  `nty * n_experts * ntx` with `ntx` from **max_rows** (`moe_mmq.cu:563`, comment `:668`), bounds are
  absolute into the single `mq_x`, and each launch touches only its class's rows; the non-member
  experts keep their pre-existing 0-row early-return behaviour. The union of non-empty class segments
  is `[0,n_ent)`, so `mq_gu`/`eparts` get no uninitialised rows before `swiglu`/`quantize` (which run
  over all `n_ent` rows, `q36_engine.cu:2117-2118`).
- Row products are the single launch's to the bit because `whole_tiles()` gates it
  (`moe_mmq.hpp:160-164`, same predicate `SAGUARO_MMQ_GROUP_SORT` already relies on at
  `prefill.cpp:1422`). It is checked per layer **and** the MTP at load with the exact runtime shapes
  — `(gu_type, 2*n_ff, ne)` and `(d_type, n_embd, ne)` (`q36_engine.cu:1417-1420`) — refused once,
  said once, staying on the one launch otherwise (`q36_engine.cu:1421-1425`). Because
  `whole_tiles` checks all `ntx` for the launch's `n_experts` (=ne=256), it is robust to the smaller
  per-class `max_rows` at run time.
- Scatter/combine are layout-agnostic: `k_route_scatter` keys `dst/src/inv` off the seeded `cur`
  (`q36_engine.cu:490-498`), the combine reads through `inv` (`q36_engine.cu:2157`, kernel
  `q36_engine.cu:161-162`), so reordering rows into classes moves neither which expert computes a
  row nor where the combine finds it.

**Stream stage (`SAGUARO_STREAM_STAGE`).** `stage_copy_streaming`
(`stage_copy.hpp:39-96`) is PolyStrata's routine: head ordinary stores to the 64-byte boundary
(`:48-49`), whole 64-byte lines streamed (never a partial line), ordinary-store tail, `_mm_sfence()`
before completion (`:92`). SSE2 alignment is satisfied (destination is 64-byte aligned after the
head). The `stage_copy_test.cpp` canaries confirm nothing is written outside `[dst,dst+n)` for every
size/alignment, and switch-on bytes == memcpy bytes.

## 2. Feature OFF ⇒ behaviour unchanged

- **Staged tiles off** (`staged_tiles_` empty): `staged_tiles_on=false` → one launch with the old
  `rbounds`/`maxr` and the untouched id-order scan (`q36_engine.cu:2073`, `2092-2093`, `2111-2113`,
  `2125-2127`); no INFO, no "ran" line. Results byte-identical.
- **Stream stage off** (env unset): `stream_stage_enabled()` returns the cached `false` **before** any
  print (`stage_copy.hpp:107-108`), so no gate line and no `stream_stage` INFO when off;
  `stage_copy_to` takes `std::memcpy` (`stage_copy.hpp:141-147`) — same bytes as the old stager copy.
  `copy_blobs_upload` defaults to `copy_blobs` (`expert_source.hpp`), and `FileExpertSource`'s
  `copy_blobs_impl(upload=…)` is the old `copy_blobs` body with `copy_blob`→`copy_blob_impl` and the
  `n<=1`/non-direct branch reimplemented as the base loop (`expert_source.cpp:3425-3443`) — verified
  equivalent to `ExpertSource::copy_blobs` (`expert_source.cpp:1691-1695`, a plain `copy_blob` loop;
  `FileExpertSource::copy_blob` is the only override). No new stdout/stderr when off.

## 3. Locks / threads / stdout line interleaving

No new mutex is introduced; every new cross-thread quantity is a function-local-`static`
`std::atomic` (thread-safe init, relaxed `fetch_add`): `staged_ran_said` (`q36_engine.cu:1200`),
`stream_stage_{jobs,bytes,plain_jobs}` (`stage_copy.hpp:116-131`), and `finish()`'s `stage_said`
(`prefill.cpp:745-752`). No nested acquire of a non-reentrant lock is possible (none taken).
`stream_stage_enabled()`'s gate print runs exactly once inside its magic-static initialiser
(`stage_copy.hpp:105-112`), so concurrent first callers are safe.

## 4. Generated file, attribution, paths, secrets

- `git diff` in range touches **no `serve/` file** (verified), so the generated `serve/qfn_engine.py`
  owes no re-extraction. The one new **stdout** key `INFO q36_staged_tiles=8,16,32` is tolerated by
  the unchanged generic parser — `serve/server.py:1709-1714` stores unknown `k=v` and skips
  non-`=` tokens, no crash. The `stream_stage` line is on **stderr** prefixed `saguaro prefill:` so it
  is not parsed as facts at all (human log / ran-proof only).
- MIT attribution present in both new file headers (`stage_copy.hpp:1-10`,
  `mmq_staged_tiles.hpp:1-22`) and `NOTICE.md`; `docs/DIVERGENCE.md` items 17–18 leave the gains
  "not yet measured" rather than invented.
- No path outside the repo and no secrets: the only new environment reads are the two switches
  (`stage_copy.hpp:109`, `mmq_staged_tiles.hpp:62`); every `ref/…` occurrence is a comment citation,
  not a code path. No `fopen`/`system`/absolute path in the changed code.

## 5. Nits (fix at author's discretion; none block merge)

1. **q36 off-path GPU sequencing changed.** `k_route_scatter` now runs *after* the per-chunk
   `cudaStreamSynchronize` (`q36_engine.cu:2095` vs sync `:2075`), and the `h_cnt`/`rmax` DtoH copies
   moved (`:2071-2074`). Outputs are byte-identical — `k_route_scan` reads `rcnt` but never writes it
   (`q36_engine.cu:478-489`), so the reordered `h_cnt` snapshot is unchanged — but the default (off)
   build no longer issues the identical stream order (scatter can no longer overlap the DtoH copies,
   a small serialisation on every prompt chunk). Consider keeping the original scatter-before-sync
   order under the `!staged_tiles_on` branch so the off build is unchanged in sequencing too.
2. **Load INFO built across three `printf` calls** (`q36_engine.cu:1432-1435`). It is single-threaded
   today (the stdin reader thread spawns only in `run()`, `q36_engine.cu:3751`, after `init`), so no
   interleave occurs; but it is a latent split-line risk the moment another stdout writer exists. One
   `snprintf` buffer (cf. the single-call `INFO batch_slots` at `:3748`) matches the house style.
3. **Dead value.** In the staged branch `maxr` is computed (`q36_engine.cu:2083-2085`) but never read
   (the loops use `most[k]`). Harmless; drop or use it.
4. **Stray whitespace.** `docs/DIVERGENCE.md:588-589` picked up an extra leading space on two
   pre-existing lines unrelated to items 17–18 — revert to the surrounding indentation.
5. **Counter semantics.** `stage_copy_streaming` returns `true` (and `stage_copy_to` counts it as a
   streamed job) on the sub-cache-line early-return path that actually used `memcpy`
   (`stage_copy.hpp:51-54`, `:140-147`). The real stager copies are ~2 MB, so the ran-proof counters
   are accurate in practice; only synthetic tiny copies over-count. `stage_copy_to` also does an atomic
   `fetch_add` on `plain_jobs` even when off (`:149`) — negligible against a 2 MB copy.
6. **Test coverage of the wiring.** `mmq_staged_tiles_test.cpp` and `stage_copy_test.cpp` exercise the
   extracted host rules and the copy kernel thoroughly, but **not** the call-site integration (the
   `moe()` split/seeding and the `prefill.cpp`/`expert_source.*` `copy_blobs_upload` plumbing) — those
   are CUDA/GPU-side and can only be covered by the manager's card parity runs. Expected for a no-GPU
   box; called out so the gap is explicit.

## 6. Runs performed here (CPU only, one at a time; logs under `scratch/`)

- `g++ -std=c++20 -Wall -Wextra -Werror -I engines/qfn/include engines/qfn/tests/prefill/mmq_staged_tiles_test.cpp`
  → build rc 0, run **ok (0 failures)** (`scratch/x13-review-{build,run}-mmq.log`).
- `g++ -std=c++20 -Wall -Wextra -Werror -I engines/qfn/include engines/qfn/tests/prefill/stage_copy_test.cpp`
  → build rc 0, run **ok (0 failures)** (SSE2 box; gate line printed) (`scratch/x13-review-{build,run}-stage.log`).
- `tools/check_hip_compat.py` → **rc 0** (`scratch/x13-review-hip.log`).
- `tools/check_pre75.py` → **rc 0** (167 Pascal-tier sources) (`scratch/x13-review-pre75.log`).
- Static (non-compile) checks on `q36_engine.cu`: all symbols/includes the new code needs are present
  (`<algorithm>`,`<atomic>`,`<cstdio>`,`<cstdlib>`,`<vector>` at `:41-62`; `MMQ` alias `:67`;
  `dalloc_t<int32_t>` `:1133`; `m->has_mtp`/`m->mtp` `:870-871`; `g`, `L.L.gu_type/d_type` in scope).

## 7. Left to the manager (not runnable here — no nvcc/hipcc, no GPU)

Same list the REPORT carries, confirmed appropriate for a no-card box: (1) CUDA sm_75 + HIP
gfx1201/gfx1100 builds, **default-off first** (off must be byte-identical to today's binaries — cf.
nit 1); (2) q36 on T4 with `SAGUARO_Q36_STAGED_TILES=8,16,32` — expect the INFO + "ran" line and
greedy-token **identity** vs off (else the `whole_tiles` refusal + one launch), read/prefill A/B and
decode-flatness, smoke on P40 and 9070 XT (expect the HIP stream-k refusal); (3)
`SAGUARO_STREAM_STAGE=1` on an old-Xeon T4 host — proof line, token identity vs off, stager wall-time
A/B, ARM refusal smoke; (4) full CPU ctest (picks up the two new tests); (5) GDN — nothing owed (x6
owns it). The exactness claims above are asserted by `whole_tiles()`/bit-exact copy and can only be
*observed* on those card runs.
