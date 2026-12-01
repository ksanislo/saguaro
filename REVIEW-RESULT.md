# REVIEW RESULT - R8 "the CHANGELOG's 1.2.5 section covers every merge since v1.2.4" (REVIEW-BRIEF.md)

**Verdict: MERGE**

Scope reviewed: `git diff 2947026865bd59eaa0bef627a8f03a08e0cb42ca..HEAD` (commits `a8c1f63f6`, `a857f0404`,
`90091b8aa`). Docs only: `CHANGELOG.md` (+47), `docs/release-notes-1.2.5.md` (+3/-2), `REPORT-r8-changelog-final.md`.
No code, no generated file, no GPU anything. The report's claims were re-verified against the tree, not taken on
trust. No blocking findings; the lows below are housekeeping the manager can act on at the cut.

## What was verified (all pass)

- **Docs-only scope**: `git diff --name-only` over the range lists exactly the three files above; the brief's
  code-side classes (feature-OFF byte-identity, non-reentrant lock nesting, thread/stdout interleaving) have no
  code touched by this diff. The off-path claims made in the *text* were checked against the merges instead
  (g14 below, #1382/#1381 "same bytes").
- **Merge accounting**: `git log --first-parent v1.2.4..HEAD --merges` = 77; every one of the 77 hashes appears in
  REPORT-r8-changelog-final.md:32-50 (script-checked, zero missing). R1's split re-derived independently:
  3d430a95b is after v1.2.4 and `3d430a95b..HEAD` holds exactly the eleven merges the report names (r1, u85, ci2,
  ci3, t3-P40, u87, w2, r2, u88, r3, g14), so 66 + 11 = 77 adds up.
- **Not-yet-merged claim** (REPORT:48-50): `saguaro/q1-pr-take-3`, `q1-r4-troubleshooting-audit`,
  `q1-r5-models-setup-audit`, `q1-r6-api-doc-audit`, `q1-r7-server-security-review` all fail
  `git merge-base --is-ancestor ... HEAD` - correctly deferred to the next pass.
- **Each new line vs its merge's own code** (the plan step 1 "read the merge's diff"):
  - t3 `097e5758b`: the parenthesisation in serve/server.py's `token_only_end` really is an operator-precedence fix
    (before, `deepseek-template or (kinds and think_end_id!=None)` let deepseek bypass the `think_end_id` guard);
    CHANGELOG.md:291-297 says exactly that and "packs that name the token behave as before" is the right
    not-answer-changing call (the model's tokens never changed; the server's reasoning/answer split did).
  - g14 `6b44ce5d0`: 66048 B kkt tile vs sm_6x `cudaDevAttrMaxSharedMemoryPerBlockOptin` = 49152, gate prints one
    "SAGUARO_GDN_CHUNK is not available on ...: ignored" line and the recurrence runs; CHANGELOG.md:140-144 matches,
    and its "Off, or on a card that can run it, nothing changes" holds (the refactor only shares the geometry
    constants; the gate consults the device, not a cc table).
  - g13 `a3ac6bf39`: saguaro.py `QFN_METAL_CONTEXTS` max = 262144 with the plain-table/no-YaRN rationale;
    CHANGELOG.md:118-123 matches; "recommendation ... stays 32768" is gated by tools/test_setup_qfn.py:2251.
  - ci2 `f5a1fee43`: `failed_seen.set()` moved after `self._json(503, body)`; CHANGELOG.md:304-308 matches.
  - w2 `eb16f5657`: the `if (!s) return;` guard in serve/web/chat-view.js `onScroll`; CHANGELOG.md:301-303 matches;
    keeping it as a line (not internal with the page_check/tools half) is a defensible call (REPORT:97-98).
  - ci1 `ff0480345`: nv_defaults.cpp now reads `SAGUARO_SM60_PERF`; "the setup never wrote it" re-verified via
    ref/REPORT-r1-release-125-ready.md:96-97 (`git show v1.2.4:saguaro.py`: no SM60_PERF); CHANGELOG.md:137-139.
  - pr-take-2 `d3b0d484e`: #1382 wait order fixed in src/ds4/ds4_model.cu (host `cudaEventSynchronize` before the
    ring-reuse `cudaStreamWaitEvent`); #1381 runs `two_setup` before the pin pass and adds `g_two.own[]` to `nopin`
    in src/ik2/ik2_main.cu; #1386 accepts a single `.gguf` and replaces existing engram tables in
    tools/ds4/pack_gguf.py; #1241 (CMake) and #1355 (opt-in HY4_PP lane lock, no symptom) judged internal - both
    judgements match the merge's own report. CHANGELOG.md:191-197 (DeepSeek) and 228-231 (Inkling 2).
  - s5 `5c2c6948e`: `new_read=`/`read_ms=` printed by src/ds4, src/mm3 and src/program/generate.cpp (the GLM
    `maya` binary only - CMakeLists.txt:667), consumed in serve/server.py:2071-2080 with the position-fields
    fallback kept; "Hy4-Flash and Inkling 2 print no such fields" verified (hy4_main/ik2_main print none).
    CHANGELOG.md:286-290.
- **The section placements** the report claims are where the lines landed: Apple Silicon (CHANGELOG.md:100/118),
  Pascal (125/137/140), DeepSeek (178/191), Inkling 2 Mini (216/228), Server-Monitor-tools (237/286/291/301/304),
  upstream v1.1.87 (370/391).
- **The answer-change claim stays true**: the 1.2.5 section's opening claim (CHANGELOG.md:24-25) is backed by
  exactly three `changes answers` markers in the section (lines 35, 235, 394) plus the #1347 parenthetical (~333);
  the new #1395 marker (CHANGELOG.md:394-395) is per pr-take-2's own "yes, on purpose". No new line changes an
  answer (verified per merge above). #1335 left unmarked - see LOW-2.
- **Numbers discipline**: only 66 KB / 48 KB / 0 tokens and 262144 / 32768 are quoted, both from the merges' own
  reports (66048/49152 constants in the g14 diff; 262144 in QFN_METAL_CONTEXTS).
- **Headings/facts re-checked**: "Based on Project Maya v1.1.88" (v1.1.88 is an ancestor of HEAD); Docs line
  "448 -> 147 lines" (wc -l README.md = 147); the release-notes mirror is the single macOS clause
  docs/release-notes-1.2.5.md:50-51 - correctly the only headline-worthy new item.
- **Generated file rule**: `serve/qfn_engine.py` is untouched in the range; `engines/qfn/serve/server.py` last
  changed before the u88 review, which verified the extraction byte-identical (9838d30fe); nothing here needed a
  re-extract. (The extractor has no out-of-place mode, so it was deliberately not re-run - running it would edit
  the tracked generated file.)
- **Voice / hygiene**: no task names in the new CHANGELOG or release-notes text (grep for t3/s5/g13/g14/ci*/w2/
  p125*/pr-take in the section finds only the report, never the changelog); the only paths cited are
  repo-relative doc names; no secrets, no absolute paths outside the repo in the changed docs.
- **Tests run by this review (CPU only, one at a time)**: the three rename gates the report claims green -
  `tools/saguaro/rename_env.py --check`, `rename_internal_maya.py --check`, `rename_upstream.py --check` - all
  rc 0 (scratch/review-rename-{env,internal,upstream}.log); and g14's CPU gate test compiled and run:
  `g++ -std=c++17 -Iengines/qfn/include engines/qfn/tests/prefill/gdn_chunk_arch_gate_test.cpp` ->
  "gdn_chunk_arch_gate_test: ok", which directly exercises the CHANGELOG.md:140 claim (scratch/gdn_gate_test).
  No GPU binary, no engine, no nvidia-smi was run.

## Low (housekeeping, none blocking)

1. docs/release-notes-1.2.5.md is **81 lines** against the plan's "keep it under ~80"
   (docs/release-notes-1.2.5.md:1-81). Self-declared at REPORT-r8-changelog-final.md:96 with the exact trim
   (the ROCm-allowlist sentence). Drop it at the cut or accept "81 ≈ 80".
2. The unmarked answer-change calls are judgment calls, consistently applied but worth a look: #1335
   (CHANGELOG.md:53-57, slot-leak restore) and t3 (CHANGELOG.md:291-297) left unmarked as bug-side fixes. Both
   readings are tabled in REPORT:92-95; a parenthetical on #1335 is one edit away if the manager reads it as
   answer-changing (the line already tells users to clear the GLM slot folder).
3. CHANGELOG.md:122-123 says `docs/METAL.md` "says why" for the menu cap and cites the 32768 recommendation;
   docs/METAL.md:12-15 carries the cap and reason but not the "32 GB Mac recommends 32768" figure (that is held by
   tools/test_setup_qfn.py:2251). True, just split across two places.
4. Report/log naming drift: the report lists `scratch/r8-rename-*.log` (REPORT:87), this review wrote
   `scratch/review-rename-*.log`. Scratch is gitignored; irrelevant to the merge.

## GPU / card tests left to the manager (reproduced from REPORT:73-81, none run here)

- g14: CUDA-12.x sm_61 build; P40 `SAGUARO_GDN_CHUNK=1/2` rerun (one refusal line + a normal answer, KL row an
  identity); V100 gdn_chunk_parity + bench; p40_sweep rerun.
- pr-take-2: #1382 long-prefill CPU-lane card test; #1381 `--gpus 2` load (pinned-expert line drops by GPU 1's
  share); #1371 repeated `--tp 4` starts; #1395 two-call round through the Inkling GGUF's own template.
- ci2: one eyeball of a card-side failed load under llama-swap. w2: the per-machine live page line.
- g13: the Mac follow-up card step (1M start etc.) belongs to the YaRN work, not to this line.
- Plus the standing release-night GPU half from R1 (maya_changed benches, goldens, refresh_prices, page_check).
- CPU-side but not run here (the plan names no test modules; belong to tests.yml): `serve.test_starting`
  (ci2's isolation half), `test_setup_qfn` (g13's menu gate), `test_ds4_pack_gguf` (#1386),
  `test_inkling2_frontend` (#1395), `serve.test_server` (s5).

## Note on the worktree's shared exclude

`.git/info/exclude` carries `REPORT-*.md`, `REVIEW-BRIEF.md` and `REVIEW-RESULT.md`; `git check-ignore` confirms
this result file is excluded, so it is left uncommitted on purpose (the brief forbids committing anything but the
result, and the coder force-added its own REPORT at REPORT:12 by the house way - force-add this file too only if
the collector wants it tracked).
