MERGE-WITH-NITS

# Review: turn-reuse-stop-142 (9cb6cab422..HEAD)

Rules checked: none touched

## Plan conformance

| # | Item | Status |
|---|------|--------|
| 1 | Prove or disprove with a test: streaming and not, end by stop token, by max_tokens, by a tool call, by a client that leaves | done (ff64cdd2ec, cea0c4e4ef) - 8 tests in step 1, 9 total; stop streaming/collected, max_tokens, tool-call, client-leaves x2, engine-direct break-on-EOS |
| 2 | Say what is lost (does the next turn read the answer again? how many tokens?) with a test on the fake engine that counts reused tokens | done (cea0c4e4ef) - `LossCounting` in serve/test_qfn_turn_reuse_stop.py:300-337: unspliced common prefix stops at `len(ids1)`, spliced `reused == len(ids1) + len(seq) - 1` |
| 3 | Fix it with the smallest change; the rule which answer may be put back must not change | done (2291560100) - `StrataEngine._remember_turn` at serve/qfn_engine.py:2727 extracts the BDONE branch verbatim; called from the BDONE branch at :3123 and the finally EOS path at :3161-3166; `TurnReuse.remember`/`splice` untouched |
| Finish | REPORT-turn-reuse-stop-142.md: what changed (file:line), tests with counts, what still needs a card | done (b7fcb3dace) - card items listed at REPORT-turn-reuse-stop-142.md:69-80 |

Pre-fix failure counts (REPORT-turn-reuse-stop-142.md:23, 35, 64) were not re-run by me; the post-fix suites pass and the diff shows `remember()` previously ran only in the BDONE branch, which the close-before-BDONE path skipped.

## Findings

### Correctness

- No double-remember: the finally EOS path at serve/qfn_engine.py:3156 is guarded by `phase == "slot"`, and the BDONE branch sets `phase = "none"` at :3106 before returning, so a drained answer reaches only one site. The `nonfinite` skip at :3164 matches the BDONE branch, which raises before remembering at :3115-3118.
- Feature-off / unchanged paths: `_remember_turn` returns early on `cancel.is_set()` or a missing `_turn` exactly as the inlined code did; the BDONE branch is otherwise byte-for-byte the old logic (hist derivation at serve/qfn_engine.py:2739-2741). No switch was added, and none was needed.
- Locks / threads / stdout: `remember()` takes only `TurnReuse.lock` (serve/qfn_engine.py:992), never nested - both call sites hold no lock. No new threads or prints.
- Generated file: `serve/qfn_engine.py` was edited directly, as the task brief states its generator is gone since 12-05.
- No paths outside the repo, no secrets, no card-product-name decisions (D-069).

### Nits

1. Non-EOS stop ids are still lost: the finally guard uses `EOS_IDS` (serve/qfn_engine.py:723, 3156), but `Service.stop_ids` also includes `< |user|>`, `< |observation|>`, DeepSeek/MiniMax/Hy/ERNIE/Ling/Inkling turn-end tokens (serve/server.py:4770-4793). A consumer breaking on one of those before BDONE still reaches neither `remember()` site. The report discloses the `EOS_IDS` limit at REPORT-turn-reuse-stop-142.md:87-89 but frames it only as a template question; worth a follow-up item, not a blocker for this Qwen-scoped fix.
2. The "streaming" test at serve/test_qfn_turn_reuse_stop.py:223-231 drains all chunks via `list(chunks)[:None]` (`_ask` at :217) rather than pulling incrementally and closing early. The engine-direct break-and-close test at :164-176 covers that path, so coverage is adequate, but the name overstates it.
3. `LossCounting`'s docstring (serve/test_qfn_turn_reuse_stop.py:295-296) says the unspliced prefix stops at `len(ids1) - gen_tail`, while the test correctly asserts `common == len(ids1)` at :329. Cosmetic only.

## Verification run by reviewer (CPU only)

- `serve.test_qfn_turn_reuse_stop` - 9 tests, OK
- `serve.test_qfn_turn_reuse` - 28 tests, OK
- `serve.test_qfn_finish_slot` - 2 tests, OK
- `py_compile` of the three changed Python files - OK
- CUDA/HIP: not run - the change is Python only (serve/qfn_engine.py, serve/server.py, one test); no CUDA/HIP/C++ files were touched, so there are no changed targets to build and no HIP files to syntax-check.
- GPU tests: none run, per instructions; the four card items in REPORT-turn-reuse-stop-142.md:69-80 remain for the manager.
