MERGE-WITH-NITS

## Plan conformance

| Item | Status |
|---|---|
| 1. long_ctx_check: plain-fact needle, print+save answer/history on a miss, one live retry and one fresh-server retry, refusal vs lost context in the FAIL line, miss stays a FAIL | done (314fb8da11) |
| 2. release_gate old-compiler step: 20 GB free-space check of docker's data folder before building, skip with a clear line when short, switch to leave the step out, skip shown as SKIPPED never PASS | done (fcc4fbd8ca) |
| 3. release_gate / p3_exit on a full disk: "disk full" with the path, not "the cards are held" or "does not build on an old PC" | done (37784dbf09) |
| Report: REPORT-gates-small-141.md, short, per point cause/fix/test, suites run with counts | done (e06f5915ad) |

Rules checked: none touched (ref/SPEC-saguaro.md is absent from this worktree; no SPEC rule is implemented or changed by the diff; D-069 checked manually - no card product name decides anything in the diff)

## Findings

### High

None.

### Medium

None.

### Low / nits

1. `tools/qwen4/long_ctx_check.py:373` - `REFUSAL_RE` treats "don't know" as a refusal, while the test fixture "I do not know." (`tools/qwen4/test_long_ctx_check.py:497`) does not match and is classified as lost context. The apostrophe form is a common lost-context answer, so the refusal/lost-context naming can flip on punctuation alone. FAIL behaviour is unaffected (the miss still FAILs either way); consider dropping "don't know" from the refusal pattern.
2. `tools/qwen4/long_ctx_check.py:773` - the fresh-server retry in `grow_item` fires when `live_why is not None`, which also covers a live-retry `finish=length` verdict (not a needle-gone miss), and does not fire when the live retry errored (`live_why` is `None` on a transport error, `needle_turn` line 361). Diagnosis-only; a miss still FAILs.
3. Fresh-server retry scope (`tools/qwen4/long_ctx_check.py:798,858,895`): the fresh-server ask runs only for the grow items. The restore item's first ask is already on the restarted server and the pair shares one server across two threads, so both rationales are sound; the ctx-file item gets the live retry only. Acceptable as scoped, but the plan sentence is unqualified.
4. `tools/qwen4/long_ctx_check.py:394` - `save_needle_miss` prints the answer with a single `print()` and writes tag-distinct files (`grow-{tag}`, `needle-miss-{safe}.json`), so the pair's two threads cannot collide on a file; only cosmetic stdout interleaving is possible. No locks were added and none are nested.
5. `tools/qwen4/long_ctx_check.py:440` - `needle_turn_with_live_retry` returns `err=None` after a live-retry transport error, relying on `diag["classification"]` to carry it. Callers handle the FAIL correctly via `why`/`diag`; this is a readability nit only.

## Checks

- Diff `057406de07a7ef09f4601e0b441f429724892943..HEAD`: 10 files, Python gate/test code only. No C++/CUDA/HIP file, and `serve/qfn_engine.py` is untouched, so no CUDA/HIP build or syntax check applies to this change (the plan names none; the coder's HIP timeout cannot be affected by a Python-only diff).
- Feature-off behaviour: `--skip-old-compiler` / `--skip` default off (`tools/release_gate.py:2986`, `tools/old_compiler_check.py:294`); the docker room check runs only before building a missing image (`tools/old_compiler_check.py:131`); `_prod_wrap` (`tools/release_gate.py:646`) only moves the room check ahead of the hold/card-hold blocks, so a host with room runs the same blocks.
- No paths outside the repo and no secrets in the diff; no card product-name decisions (D-069).
- No weakened assertions: existing tests were adapted only to the new needle wording and to `needle_turn_with_live_retry`; new tests exercise the plant, save+print+retry, refusal/lost-context classification, finish=length non-retry, fresh-server refinement, room/skip/disk-full exits, and disk-full wording/order.
- Suites re-run by the reviewer, one at a time, CPU-only, all OK with the reported counts: `tools.qwen4.test_long_ctx_check` 43, `tools.test_old_compiler_check` 16, `tools.test_release_gate` 221, `tools.test_p3_exit` 95.

## Left to the manager (GPU / live-host only)

- A real needle miss on a live server: print/save, live retry, fresh-server retry, and refusal vs lost-context FAIL naming.
- The old-compiler room check and `--skip` against a real docker daemon (tests use a fake docker).
