# L2 FIX-REPORT - round 1 (review of the pause/stack/saved-conversations round, 79c236a23..e5e36ad7c)

Fixes for `REVIEW-RESULT.md` (verdict FIX-FIRST) on the L2 branch. Each finding: what changed (or
why not), which commit, how it was checked. The record this replaces is `0c0350a5f:FIX-REPORT.md`
(the L0 round's report, kept whole in git); `FIX-REPORT-u84b.md` and this round's `REVIEW-RESULT.md`
are left exactly as they are. Steps ran one at a time; nothing GPU was run - the
sm_75 engine and the test binaries were only compiled in `scratch/l2-cfg`. `serve/server.py`,
`serve/qfn_engine.py` and `engines/` were not touched (nothing to extract: the fixes are setup-side
and engine-side, not wire-side).

## 1. HIGH "the diff breaks tools/test_setup_ling.py" - fixed (3e8659bfd)

Chose the review's second option: `keep_args` (saguaro.py:4353-4371) now keeps the LAST occurrence
of a kept flag instead of the first. That is what the engine already runs with - its argument loop
(ling_main.cu:1708) assigns every occurrence over the previous one, so in a duplicated config the
appended user value is the effective one - and it keeps `test_a_setup_again_keeps_the_users_choices`
as the real-world scenario (a user appending their own pair) instead of rewriting the test toward
the in-place-edit case. With the setup now writing `--restore-dir` by default, the user's `/r`
replaces the default in place (no second pair in the new config).

Checked by replaying the module's exact lists against the real `keep_args` source -
`scratch/fix-keep-args-check.py` rc=0 (before the fix the same replay gives the review's FAIL:
`/r` dropped, :532 would fail), plus single-occurrence cases unchanged (unchanged default not
"kept", hand-set value wins). `py_compile` clean. The module itself is not plan-named, so the run
stays the manager's - now expected 33 OK (1 skip) again; it is added to the report's card list
(item 7) and open question 1 was corrected. No other keep_args caller sees duplicate flags (the
hy4/qfn tests append single pairs).

## 2. MEDIUM "the budget counts no MLA-row bytes" - fixed (b2d54b510)

Chose the review's "cap by bytes" option (sizing the count on the MLA term is impossible up front -
a snapshot's rows grow with the prompt, the 1M-context house rule). serve_loop keeps its slot count
as measured (KDA-only, `kda_snapshot_bytes`) and now also holds the whole cache within the measured
budget (`snap_budget` = (avail - headroom)/20, 2 GiB top): every snapshot's real host bytes counted
by the new pure helper `ling::sys::restore_snapshot_ram_bytes` (ling_restore.hpp:704 - KDA state +
convs + per-token MLA lat/kpe + the token/pics index), the disk-loaded points counted in at startup
(ling_main.cu:1003), the oldest evicted first when a push would pass the budget (:1038-1059), and a
snapshot deeper than the whole budget not held in memory at all - it stays on disk where it was just
written, said once on stderr. The `avail_after == 0` fallback keeps the old count-only rule (nothing
was measured there to budget against). Disk paths (the 2 GiB folder cap, validation) unchanged;
READY words unchanged - `keepread` still says only what a cut read really keeps (a shallower point,
or a clean start). Results unaffected (host RAM only), as the review said.

Checked: sm_75 rebuild rc=0 (scratch/fix2-engine-build.log); the helper's arithmetic unit-tested
(finding 5); the eviction loop is serve_loop-inline - a card run of item 3 in the card list,
watching RSS and the new `ling restore: a ... snapshot exceeds ...` line, is the manager's.

## 3. LOW "deepest_prefix_snap picks the OLDEST of a tie" - fixed (8fa425b70)

`pics_match_prefix` and the deepest-prefix scan moved from serve_loop's two lambdas into
ling_restore.hpp (:715, :727) with the reuse loop's rule - `< best_len` skip, so the LAST of two
equal-depth matches wins - and both call sites (reuse :1153, cut-read keep :1282) now use the one
function: the rule cannot drift again, and the cut read stands at the newer snapshot exactly where
the next request would have restored it. Token content of a tie stays forced equal by the prefix
match; nothing else about the scan changed.

Checked: the new unit test's tie cases (finding 5) pass at HEAD and FAIL against the pre-fix `<=`
rule put back into a scratch copy of the header (scratch/nontaut/ - non-tautology, like L0's
mv_heads check); sm_75 rebuild rc=0.

## 4. LOW "pause_keep is parsed, stored and reset, never read" - not changed

As the review itself concluded: deliberate, documented wire parity (the ServeLines comment says
`PAUSE keep`'s set-the-prompt-aside lands as the snapshot every full read already takes), matching
what the report wrote, and QFN/GLM keep the same shape. Deleting the flag would only make the
parse-site comment the lone record; the review accepted it ("Acceptable as documented"). No change.

## 5. LOW "no automated test exercises any of the new engine paths" - fixed (3d9018f57)

tests/ling_unit_test.cpp (the plan's CPU module) gains the two tests the review named:
`test_default_restore_dir` (folder beside the model, deep and bare gguf paths, and the two segments
`saguaro-ling` + `restore-points` that write_config_ling writes - the cross-language pin the review's
"engine default == config folder" check rests on) and `test_prefix_snap_rule_and_ram_bytes`
(strict prefix / deepest / non-match / whole-prompt cases, the pics filter over the kept part, the
newest-wins tie of finding 3, and the RAM byte count with its MLA term). 14 PASS lines, was 12; ALL
ling_unit_test PASSED rc=0 (scratch/fix-unit-test.log, ...-final.log). The finding's deeper point -
that `serve_loop` itself has no driver - stands as the review left it for a future round; the two
pure paths are now pinned. The finding's "also the gap that let finding 1 through" is answered by
the keep_args replay script plus the manager's tools.test_setup_ling run.

## 6. INFO "fatal handler unconditional; keep-path restore can throw" - not changed

No action requested and none taken: the review verified both as existing precedent (QFN identical;
the base reuse path has the same throw exposure, disk points validated at load). Still true at HEAD.

## 7. NIT "the report's file:line references drifted" - fixed (88171c589)

REPORT-l2-ling-server-parity.md re-anchored to HEAD - every reference the review listed, plus the
ones the fix commits themselves shifted (ServeLines :618/:651-656, resets :1090-1093, keep :1277-1299,
cut-mark push :1237-1245, answer :1558-1572, full-read snap :1309, struct comment :624-630, READY
:994/usage :996, trace :43-62 + :1594-1597, ling_restore.hpp :691-699 + :343, main :1708/:1745-1751,
skip logs :1002/:1032-1037, saguaro.py :10161/:10090-10092/:4353-4371/:8488). The report also gained
a review-round-1 section (the four fixes - including the RAM growth finding 2 says it never
mentioned - and its re-ran CPU modules), open question 1 corrected (keep_args fixed; 33 OK expected),
and card-list item 7.

## What this round ran (CPU only, one module at a time; logs under scratch/)

| what | result | log |
| --- | --- | --- |
| keep_args replay (test's exact lists + single-occurrence cases) | OK, rc=0 | `scratch/fix-keep-args-check.py` |
| `ninja saguaro-ling` sm_75 (after each C++ step; again at HEAD) | rc=0, 0 errors | `scratch/fix3-engine-build.log`, `scratch/fix2-engine-build.log`, `scratch/fix-final-build.log` |
| the six ling test targets built (kernels/mixed_gu/mv_heads_parity for the card, NOT run) | rc=0 | `scratch/fix-final-build.log` |
| `ling_unit_test` | 14 PASS, ALL PASSED, rc=0 | `scratch/fix-unit-test.log`, `scratch/fix-unit-test-final.log` |
| non-tautology: same test vs pre-fix `<=` header copy | FAILS on the tie case, as it must | `scratch/nontaut/` |
| `ling_mv_heads_test` | ALL PASSED, rc=0 | `scratch/fix-mv-heads-test.log` |
| `ling_gu_clamp_test` | 480 cases, 0 differ, rc=0 | `scratch/fix-gu-clamp-test.log` |
| `python -m unittest serve.test_server` | Ran 197, OK, rc=0 | `scratch/fix-test-server.log` |
| `tools/check_hip_compat.py` (changed sources) | rc=0 | `scratch/fix-hip-compat.log` |

## Left for the manager (touch a card, the ROCm copy this box lacks, or are not plan-named)

All of REPORT-l2-ling-server-parity.md "What a card test must check" 1-6: the end-to-end pause
(`READY ... stop pause keepread`, the `ling pause:` lines, no `ERR unsupported command`,
continuation `reused` > 0), the keep point bit-identical to an uncut run (and losing below the
first mark), the default restore points (folder fills, restart reuses, 2 GiB cap, `""` writes
nothing - now also watch RSS against the headroom and the new budget log line of finding 2), the
`kill -SEGV` trace with the exit code intact, L0's owed `ling_mv_heads_parity_test` (first) /
`ling_kernels_test` / `ling_mixed_gu_test` / end-to-end generation, the two-card cut-and-continue;
plus CPU: `python -m unittest tools.test_setup_ling` (expect 33 OK 1 skip - the finding-1 fix), and
the HIP syntax check on gfx1100/gfx1201 with `--ggml` passed explicitly. This round ran no card
test, no engine, no nvidia-smi; the CUDA binaries were compiled only.
