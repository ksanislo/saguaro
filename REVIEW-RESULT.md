# REVIEW-RESULT - C2: the draft 1.2.5 CHANGELOG section refreshed with dev's merges since c1

MERGE-WITH-NITS - the diff is CHANGELOG.md only (71 insertions, 1 deletion) plus the report; fourteen
bullets, one per merge in `ref/merges-since-c1.txt`, every switch name and all but one number trace to
the merge or its branch report; two wording/consistency fixes inside the draft (an unsourced 9% and an
unmarked answer-changer) should be made before this draft is released, neither blocks the merge.

## Scope and hygiene (clean)

- `git diff 74e9466f1..HEAD` touches exactly `CHANGELOG.md` (71/1) and `REPORT-c2-changelog-refresh.md`
  (new). No code, no `serve/qfn_engine.py`, no generated file, so the extractor owed nothing.
- Every hunk is inside the 1.2.5 draft (offsets 21-27, 43, 55, 87, 109, 165); 1.2.4 and below, the
  upstream intake sections and *Known issues* are untouched, as the plan and report say.
- 14 bullets (`+- **` count) for the 14 merges, none skipped, none doubled; the plan's must-includes
  (saguaro top, the P40 sm_61 switches off by default, the v1.1.79-84 intake as one line + headline
  items pointing at the intake section the merge itself added at CHANGELOG.md:316) are all there, and
  no mangonel-hardware note appears.
- Switch names in the new lines are all real and documented: `SAGUARO_SM61_DEFAULTS` /
  `SAGUARO_ATTN_V3` / `SAGUARO_ARGMAX_ROWS_SM61` / `SAGUARO_SM61_Q8ROWS1` (docs/SETTINGS.md:2176-2179),
  `HY4_KV_HOST_ELASTIC` / `HY4_KV_VRAM_ELASTIC`, `DS4_ELASTIC_CONV`, `SAGUARO_DS4_SLOT_KEEP`,
  `SAGUARO_MM3_ELASTIC` / `SAGUARO_MM3_KV_HOST_ELASTIC`.
- Numbers verified against the sources: 6638/6659 (merge d7a133c64 message), 210/191/3 ms/138 ms
  (REPORT-p125v, quoted in 91f4ee06e), 5-8% (REPORT-pr-take-1:58 "upstream saw +5..8% on an asymmetric
  no-P2P pair"), 32768 (the g7 SETTINGS row), 256 MiB (REPORT-ds4-elastic:67), 1048576 (g4/g7), 0 MiB
  pinned at the load (de8328816), `stop pause keepread` (2242e4741's hy4_main.cpp), `slot_keepread=1` /
  `BRA <slot> 0 cancel kept=<n>` (d7a133c64's generate.cpp), `0 parked` vs `- parked ×-` (37de21a4a's
  view.py), `kv_bytes_token` (be7742c2c).
- No trailing whitespace, no tabs, longest new line 118 cols (the draft's own max is 120); the only
  non-ASCII added is the `×` at CHANGELOG.md:175, which quotes view.py's old output.
- Commits f5b79b3f5 + f77c4f574: no `Co-Authored-By` / `Claude-Session` / `Assisted-by` trailers, no
  secrets, no out-of-repo paths.
- Locks / threads / stdout interleaving and the feature-OFF byte-identity checks: not applicable - the
  diff is prose. The plan names no test modules and none was run, which matches the brief.

## Medium

1. **CHANGELOG.md:179 - the intake headline's "about 9%" is not in any source.** "Hy4-Flash decodes
   about 9% faster on NVIDIA" appears in no merge message, in REPORT-u84a-merge.md, or in the intake
   section the line points at (CHANGELOG.md:318-322, which says only "Faster matrix-vector kernels
   (#1292 - #1315), the same answers"). The only Hy4 NVIDIA decode figure in the intake's commits is
   89284b752 (#1292): "Hy4-Flash Maya-S decode 44.5 -> 48.0 tok/s" on one V100 = +7.9%; the later PRs
   in the set report ~0.2-1.5% each (c7c41845a 61.1 -> 61.4, 4a30362f9 61.29 -> 61.39, 5c7ea112e
   61.6 -> 62.5). The plan says "with numbers where the merge message has them" - this one it does not
   have, and REPORT-c2-changelog-refresh.md:44-45 claims every number used "comes from the merge
   messages or the branch REPORTs", which is false for this one. Say "about 8%" (or quote 44.5 -> 48.0
   tok/s on a V100), or drop the figure.

2. **CHANGELOG.md:24-25 vs :46-50 - the new #1335 item is an answer-changer and is not marked.** The
   draft still says "Nothing here changes what a model answers, except the one item marked as such",
   and the only marked item is the first Reliability bullet (:35-36). #1335 changes what a GLM
   conversation starts from where the leak hit (a conversation could start from another conversation's
   cancelled prompt) - exactly the case the draft's own convention marks. The coder saw this
   (REPORT-c2-changelog-refresh.md:53-56) but shipped the line unmarked. Either add the
   "(changes answers where the bug hit: ...)" tail to :46-50 or qualify the sentence at :24-25.

## Low

3. **CHANGELOG.md:171 - "keys for the sections" is wrong.** The live keys are `q` quit, `c` colour
   level, `g` graph mode, `p` pause, `?` help (tools/saguaro_top/keys.py:24-40, docs/MONITOR.md's Keys
   table); sections drop by terminal width, not by keys. Say "keys for colour, graphs and the pause".

4. **CHANGELOG.md:42-50 - "Reliability (every engine)" now holds three engine-specific fixes.** #1335 is
   GLM's, #1371's landed half is saguaro-hy4's `--tp`, #1256 is the mm3/ik2 GPU-link pick. The heading
   (pre-existing, c1) reads as whole-server behaviour. Retitle the bullet's lead ("Three upstream fixes
   taken in" already does most of this) or move the three under their engines.

5. **CHANGELOG.md:140-144 - the MM3 line's `--max-context 1048576` example is un-hedged.** The claim is
   about load cost (supported: SETTINGS's "the start costs one step of RAM, not `--max-context`'s GB"),
   but REPORT-g7-mm3-elastic.md:158-159 says 1M on MM3 "has never been *loaded* on a card", while the
   sibling Hy4 1M line (:120-123) carries a "not tested yet" caveat. One clause would make the two
   consistent.

6. **REPORT-c2-changelog-refresh.md:36-37 - "four new subsection headings" undercounts: the diff adds
   six** (`**Faster follow-ups**`, `**Pascal (Qwen3.8-Flash-Next)**`, `**Hy4-Flash**`,
   `**DeepSeek-V4.1-Flash**`, `**MiniMax-M3.1-Flash**`, `**Upstream (Project Maya v1.1.79 - v1.1.84)**`).
   Commit f5b79b3f5's message has the same four-name undercount. Report-only; the draft itself is right.

## Info

7. **CHANGELOG.md:180-181** - "a `--tp` pair of identical GPUs pairs even when the boot card reports a
   few MiB less" is DeepSeek's #1276 (CHANGELOG.md:326); the headline states it unattributed. Fine as a
   pointer, worth an engine word if the line is touched.

8. **#1371 landed in two pieces** - pr-take-1 took only the `hy4_tp.cpp` half (a17693f5d), the rest rode
   in with the u84a intake. The changelog's "#1371" is not wrong, but a reader cannot see the split.

9. **The 1.2.4 known issue at CHANGELOG.md:198** ("Under `--batch`, a follow-up ... read again in full")
   staying under *Still open from 1.2.4* is defensible - the p125v report keeps the parked-cache and
   session-dir rungs out and says gain-scaled deep cases still go the old way - but a "(partly answered
   in this draft: ...)" qualifier would tell users what p125v + g10 did change.

10. **The one repo test that reads the changed file** is tools/test_docs_new_engines.py:19,45-47 (it
    pins the hy4/ik2 measured-speed strings inside CHANGELOG.md). This diff does not touch those
    strings, so it is unaffected; the plan named no modules, so running nothing was correct.
