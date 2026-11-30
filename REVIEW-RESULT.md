# REVIEW - S5 maya new_read=/read_ms= (PLAN-s5-maya-new-read.md, REPORT-s5-maya-new-read.md)

MERGE-WITH-NITS

Reviewed `git diff 7feb95cf6..HEAD` (6 commits, 6 files: src/program/generate.cpp, src/ds4/ds4_main.cpp,
src/mm3/mm3_main.cpp, serve/server.py, serve/test_server.py, REPORT). No code edited during this review.

## What checks out

- **Fields appended, order kept.** All eight PP prints append `new_read=<n> read_ms=<ms>` as `key=value`
  AFTER the last positional field, and every format string was re-checked argument-by-argument
  (generate.cpp:2128, 2187, 3551, 3636; ds4_main.cpp:1771, 1883; mm3_main.cpp:723, 1463) - the positional
  fields and their order are untouched, so an old server's PP parse (serve/server.py:2254-2269 solo,
  :2516-2524 multi) reads them exactly as before. Only the three touched engines emit `new_read`
  (grep over src/: exactly generate.cpp, ds4_main.cpp, mm3_main.cpp) - Hy4/Inkling print nothing new.
- **new_read semantics = QFN's.** Each `new_read` is the line's position minus its own reuse base, i.e. the
  same expression the line's own tok/s mean already divided by the same `read_ms` clock (GLM
  generate.cpp:2129/2188/3550/3637; DS4 ds4_main.cpp:1769/1882 against P.read_ms accumulated only around
  prompt runs at ds4_main.cpp:1822/1841; MM3 mm3_main.cpp:723/1464). No new subtraction was introduced, so
  no new `size_t` underflow path: every one of these expressions already existed before this diff.
- **Behaviour with the feature OFF / engine before the fields is unchanged.** Non-serve engine paths print
  nothing (`!o.serve`, untouched). On the server, the fallback branch
  (serve/server.py:2281-2284 solo, :2533-2536 multi) is the old code verbatim (`own_pp = (progress,
  prefill_tok_s_mean)`, `cb(progress[0] - progress[2], prefill_tok_s_mean)`); the new
  `_pp_read_fields` (serve/server.py:1976-1993) is a pure parse with (None, None) for a line without the
  fields. `progress` / `progress_reuse` / the stream's `prompt_progress` are computed from the positional
  fields only and are untouched.
- **Server semantics match the QFN driver.** `own = new / (rms / 1000.0) if new and rms and rms > 0 else
  prefill_tok_s_mean` and `cb(new, own, False, False, rms or None)` (serve/server.py:2275-2280, 2527-2532)
  are character-for-character the QFN pattern (serve/server.py:10527-10531, generated from
  engines/qfn/serve/server.py's PP handling). Field-window offsets verified against each engine's actual
  line shapes: solo `f[5:]` over "PP pos total ms tok reuse ..." and multi `f[7:]` over the rid-tagged
  "PP rid pos total ms tok reuse ..." (GLM rtag = rid + " ", generate.cpp:3542; DS4 tag = " <rid>",
  ds4_main.cpp:1494; MM3 prints `%d rid` first, mm3_main.cpp:1463).
- **Generated file rule respected.** The diff touches neither `serve/qfn_engine.py` nor
  `engines/qfn/serve/server.py`; the QFN source had nothing to change, so the extractor had nothing to
  re-run - consistent and compliant.
- **Locks / threads / stdout.** No new lock anywhere: `_pp_read_fields` takes none, cb and `_tls` writes
  happen exactly where they did before. On the engine side no new print site was added - the batched GLM
  line stays a single printf under the pre-existing `pp_mu` (generate.cpp:2184-2187), the Reader line stays a
  single printf+fflush from the Reader thread (generate.cpp:3551-3554); no nested acquire, no new
  interleaving surface.
- **Tests really exercise the change.** `MayaOwnReadFields` (serve/test_server.py:1472-1607, 6 tests) drives
  the real `StrataEngine.generate` solo and `_generate_multi` paths with canned lines of each engine's real
  shape (incl. the rid-tagged MiniMax line and a DS4 restore where `pos - reuse` would be wrong), plus the
  Service-level `_note_read` pairing; both the take-the-fields and the fallback cases are covered per path.
  Ran the plan's module: `python -m unittest serve.test_server` -> **Ran 203 tests, OK** (reproduces the
  report's log; 196 `def test_` at base + 6 new). `tools/check_hip_compat.py` -> OK. The build claim is
  consistent with the kept logs: scratch/build-sm75.log ends 161/161 with no errors and
  scratch/b-sm75/build.ninja carries compute_75/sm_75.
- No paths outside the repo and no secrets anywhere in the diff.

## Findings

**Medium**

1. **Plan step "HIP syntax check" was not run** (plan line 12; REPORT open question 1).
   `tools/hip_syntax_check.py` needs a ROCm clang this box lacks; it was honestly reported and is mitigated
   (the check scans only `*.cu`, and no `.cu` file is in the diff; `check_hip_compat.py` passes; the three
   touched files are host `.cpp` that compiled clean for sm_75). The AMD compile claim is however still
   unverified by any compiler here - close it on a ROCm box or CI before trusting the HIP build.

**Low / nits**

2. **No monotonic belt in the new maya branch, unlike the QFN driver.** QFN guards its per-request
   callbacks with `if new > seen` (serve/server.py:10529); the new code calls `cb(new, ...)` on every PP
   line (serve/server.py:2277-2280, 2529-2532). Harmless here - `new_read` never decreases inside a read of
   these engines, and `_note_read` already handles non-increasing steps (serve/server.py:5014 restart
   branch, :5067 `if d <= 0: return`) exactly as the old pos-reuse fallback relied on - but the asymmetry
   with QFN is worth knowing; a belt would cost nothing.
3. **`_pp_read_fields` catches only ValueError** (serve/server.py:1984-1991): an absurd value like
   `read_ms=1e400` would raise `OverflowError` from `int(float(v))` uncaught on the line-reading thread.
   Same shape as QFN's own `_pp_new` (engines/qfn/serve/server.py:1758-1774), and the engines print `%zu` /
   `%.1f`, so unreachable in practice; noted only because the QFN code comments that exact hazard
   elsewhere (engines/qfn/serve/server.py:1842-1844, the RHB int() rule).
4. **MM3 solo `read_ms=` charges picture encode to the read** (mm3_main.cpp:696-700: t0 is after the slot
   restore - parity 2 as commented - but `picture_rows` runs after it, and `cands_for` at :730 runs inside
   the chunk loop before the PP line). GLM subtracts decode gaps and MM3 --parallel subtracts `gap_ms`
   (mm3_main.cpp:1461), so only the MM3 solo image-prompt rate is slightly diluted. It repeats the engine's
   pre-existing third positional clock, which the report states as the deliberate approach, so this is the
   engine's known clock, not a regression; a future stage_ms-style field would fix it (QFN P124v).
5. **Pre-existing test-runner quirk (not introduced here, affects verification commands):**
   `if __name__ == "__main__": unittest.main()` sits at serve/test_server.py:3705, BEFORE two test classes
   (AllowNetworks :3709, NetworkSettings :3752), so `python -m serve.test_server` runs only 189 of the 203
   tests. The report's "203, OK" is real (verified with module-import discovery), and the same quirk exists
   at the base commit (lines 3569/3573), but anyone re-running this task's tests should use
   `python -m unittest serve.test_server` to get all 203.

## Report accuracy

The report's per-engine descriptions match the diff, including its own disclosed deviation (the fourth GLM
print at generate.cpp:3636, beyond the plan's line list - a good call, it keeps every PP line of these
engines consistent) and the untouched QFN driver / `serve/qfn_engine.py`. Commit sequence matches the plan's
"commit each engine" (07367ef69 GLM, 4e1014576 DS4, fc002158f MM3, e50fd6d64 server, af31850fa tests).
