# REPORT - R8: the CHANGELOG's 1.2.5 section covers every merge since v1.2.4 (PLAN-r8-changelog-final.md)

Run on branch `saguaro/q1-r8-changelog-final` (HEAD before this work `294702686`, dev `saguaro/qfn-first`). Docs only,
no GPU: no CUDA/HIP test binary, no engine, no nvidia-smi. Python `/opt/llm/saguaro/.venv/bin/python`.
`git log --first-parent v1.2.4..HEAD --merges` -> 77 merges (R1's 66 at its base `3d430a95b` + eleven since:
r1, u85, ci2, ci3, t3/P40, u87, w2, r2, u88, r3, g14). Every one is tabled below: line (which) or "internal".

## Commits this run

- `a8c1f63f6` CHANGELOG 1.2.5: the nine missing lines + the SM60_PERF sentence + the #1395 answer-change marker.
- `a857f0404` release notes 1.2.5: the Mac context-menu clause (the only headline-worthy of the new items).
- this report (force-added past the shared `REPORT-*.md` exclude, the house way).

## The lines added, and why

| merge | gap check -> new line (section) |
|---|---|
| `097e5758b` t3 (serve end-of-thinking) | line, **Server, Monitor and tools**: "The end-of-thinking rule needs the end-of-thinking token" (an operator-precedence slip dropped deepseek from the `think_end_id` guard; a tokenizer with no `</think>` token got an answer swallowed into the reasoning). Not marked answer-changing: the model's tokens are unchanged - the server's split of reasoning vs answer was broken; the merge's own report: real packs name the token and behave exactly as before. |
| `5c2c6948e` s5 | line, Server section: "GLM, DeepSeek and MiniMax now report the request's own read progress" (`new_read=` / `read_ms=`, the server takes them, position-fields fallback kept). |
| `a3ac6bf39` g13 | line, **Apple Silicon**: "The Qwen context menu on the Mac stops at the trained 262144" (Metal K/V lazy but no YaRN - its own plain cos/sin table, the args would change no angle; recommendation stays 32768). Mirrored into docs/release-notes-1.2.5.md. |
| `d3b0d484e` pr-take-2 #1382 | line, **DeepSeek**: "Fix: the prompt stream waits the previous staging copy before reusing the ring" (CPU-lane wait order; same bytes). |
| " #1386 | line, DeepSeek: "`pack_gguf --engram` takes a single file, and can replace the tables" (Maya-S trunk + smaller IQ4_NL Engram GGUF). |
| " #1381 | line, **Inkling 2 Mini**: "Fix: the two-GPU split stops pinning the other card's experts" (pin pass plans `--gpus 2` first; same bytes, same answers). |
| " #1241 | **internal**: CMake CUDA-arch default before `enable_language(CUDA)` - build-time only (the merge's own report: "build-time-only"). No line. |
| " #1355 | **internal**: lane lock over streamed_pipe copies under the opt-in HY4_PP - no visible symptom, the report's answer-change table says "no"; #1371's fix already has its line ("Three upstream fixes taken in (#1335, #1256, #1371)"). |
| " #1395 | line already existed (v1.1.87 section); **marked answer-changing** this run - pr-take-2's report: "yes, on purpose: tool-loop turns get a different prompt", so the "except the items marked as such" claim needs the marker. |
| `f5a1fee43` ci2 | line, Server section: "A model that fails to load now tells the supervisor why" (failed page set failure-seen before writing /health, llama-swap's stop tore it mid-write). The test_isolation half of the merge is internal. |
| `eb16f5657` w2 | line, Server section: "The web page's chat view no longer throws on a late scroll" (chat-view.js onScroll null ref after a view switch - shipped page code, not CI/tools). The page_check widening (all four pages) and RELEASE-CHECKS line are tools/docs: internal. |
| `ff0480345` ci1 | rest internal (CI steps, test fixes, rename gates); its one engine fix gets a sentence on the existing Pascal `SAGUARO_*` item: the engine reads `SAGUARO_SM60_PERF` and no longer `STRATA_SM60_PERF` (R1's finding M1; the setup never wrote it). |
| `6b44ce5d0` g14 | line, **Pascal**: "`SAGUARO_GDN_CHUNK` on a card that cannot launch the chunked kernels is ignored, not fatal" (forced it asked a Pascal for 66 KB dynamic smem past its 48 KB per-block ceiling - launch refused, request died at 0 tokens; now one line + the default recurrence). Not answer-changing: off is byte-identical, and on those cards the forced path never produced an answer at all. |

## Every first-parent merge v1.2.4..HEAD (77) - line or internal

Already covered (line in the 1.2.5 section / upstream section named; re-checked this run, plus R1's
`ref/REPORT-r1-release-125-ready.md` verification of the same section at its base):

- `294702686`/`ce477cc48`/`4729e7c84` are plain commits, not merges (the #1347 measurements, release-notes base, #1347 marker).
- `272b35610` u88 -> "Upstream (Project Maya v1.1.88)" section (the #1347 line carries the answer-change marker); "Based on Project Maya v1.1.88" verified: v1.1.88 is an ancestor of HEAD.
- `ec560a762` u87 -> v1.1.87 section (#1395 line now marked).
- `6441c0771` u85 -> v1.1.85-86 "Taken in" line + section below.
- `c581e882b` u84a, `fba6d7e02` u84c -> v1.1.79-84 "Taken in" line + section below.
- `793cd4b8f` pr-take-1 -> "Three upstream fixes taken in (#1335, #1256, #1371)".
- `33d8e74f5` s13 -> "The terminal Monitor's columns never shift". `97c1727eb` s12 -> the dashboard info-box + priority-wording lines. `dd0986913` s10 -> "The console screens wear our desert colours...". `0e25e33bf` s11 -> Pascal "build options are `SAGUARO_*`" (extended with the ci1 sentence). `fab4eee60` s6, `6e935ba63` top chain, `37de21a4a` s3 -> the terminal-Monitor lines. `5e5ca2ada` s9 -> "A key can give its requests a priority". `998bbb4d5` m1..f1 -> "The web Monitor is rebuilt".
- `91569c168` a2, `6a0170155` g11, `e4bd70e19` d1 -> the AMD lines. `48a1293b0` mp2 -> "refused with one warning, not crash-looped". `a3ac6bf39` g13 -> new line (above). `d53055f4f` w1 -> "Opening or reloading the web page no longer wakes...". `81066f3b4` b1 -> "`--bench --compare` works for QFN again". `3af39f49d` p125z2, `1eae94030` p125z -> the host-K/V line (incl. the FATAL ring). `6f6026c78` s7 -> the MiniMax background park. `624274f03` g12 -> "The elastic K/V works on AMD and on a single GPU too". `74e9466f1` s4 -> "Conversations show their cache size". `7feb95cf6` p40a -> the Pascal bit-exact line (`6b44ce5d0` g14's line is the new one, above).
- `d7a133c64` g10 -> "A stopped Qwen3.8 batch read keeps what it read". `549edd0ea` g4, `7ccb87ff7` g3 -> the Hy4 1M / elastic lines. `2242e4741` g5 -> "Hy4-Flash answers step aside mid-answer". `9bfd862ad` g7 -> MiniMax "Elastic by default". `994102d52` g8 -> "A displaced conversation is kept by default". `27173e866` ds4-elastic -> "The caches grow with the conversation, by default". `8b8080f43` p125v -> the Faster follow-ups line. `dd31fd072` p125u -> "The cache grows past that start step". `8793e2a8d` g9 -> the keepread-word line. `b0d0c6981` g6 -> the GLM 1M line. `be7655d70` g2, `d30060e2b` p125y, `bdf1204ed` p125x-resume-keep (the first Reliability line), `363ffd72d` g1, `f12afa618` p125w, `35d8bc8ae` P125Q, `463c09b26` P125s, `52bfdf3f4` mac-sessions tip, `361368e33` P125T, `a065bb515` allow-networks, `0d2ab4afd` s1-settings-network, `ed3d1fa61` / `3c4ec4697` README -> their lines (Reliability / Small machines / Apple Silicon / Inkling / Docs sections).
- Internal (no line - CI / tests / card-tools / changelog-only / log wording): `61c304316` r3 (SETTINGS.md + `test_settings_doc` + CI row only), `b48fcafa2` r2 (the release-notes draft itself), `7725d4a8f` t3-P40 and `b1c13472d` t4b, `1f6666192` t4, `34cffe05c` t1, `4674b6a86` t2 (tools/card_tests only), `5887cb4c0` ci3 and `50582ac95` t5 and `ff0480345` ci1-tests-half (test expectations/CI), `eb73fc5e3` mp3 (a CI job), `9635cbd31` s-reload-wording (one restart log line's wording), `860782b52` s-refusal-words (named constants + test, strings unchanged), `15a262bc8` c3, `5847ec19e` c4, `cb401fcf0` c2, `774a279c2` c1 (changelog drafts), `3be7c3e8a` r1 (two doc-link fixes), `ab28e4d4a` (1.2.4 into dev).
- New-line merges: t3, s5, g13, g14, ci2, w2 (page half), ci1 (engine half), pr-take-2 (#1381/#1382/#1386 + the #1395 marker) - table above.
- **Not merged at run time**: `saguaro/q1-pr-take-3`, `q1-r4-troubleshooting-audit`, `q1-r5-models-setup-audit`,
  `q1-r6-api-doc-audit`, `q1-r7-server-security-review` exist as remote tips but are not ancestors of HEAD
  (`git merge-base --is-ancestor` says no for all five). Their lines are owed to the next pass when they merge.

## Voice / claim checks

- "Nothing here changes what a model answers, except the items marked as such": none of the new lines changes an
  answer (t3 and ci2 fix what the server delivers, not what the model says; s5/g13/w2 display/log/menu only; g14 was
  fatal-not-wrong before; #1381/#1382 move the same bytes; #1386 only packs). #1395 - the one answer-changer among
  the unmarked items - is now marked (per pr-take-2's own "yes, on purpose").
- Numbers in the new lines come only from the merges' own reports: 66 KB / 48 KB / 0 tokens (g14), 262144 / 32768
  (g13), nothing else measured is quoted.
- Heading "Based on Project Maya v1.1.88": verified (tag ancestor of HEAD). Docs line "448 -> 147 lines": verified
  (`wc -l README.md` = 147).

## Tests run

The plan names no test modules ("Docs only"), so none was run; the three rename gates ran, rc 0 - they check that
no old `MAYA_*` / `STRATA_*` / file names enter the tree (CHANGELOG.md is in the rename layer's SKIP_NAMES, so the
new `STRATA_SM60_PERF` mention there is the register naming both sides, as intended):
`tools/saguaro/rename_env.py --check`, `rename_internal_maya.py --check`, `rename_upstream.py --check`
(CHANGELOG.md is in the rename layer's SKIP_NAMES). CHANGELOG-pinning test modules (`serve.test_update`'s version
heading, `tools/test_docs_new_engines`'s speed figures) were not touched by the edits - nothing removed, only
added; a full pass of those belongs to the cut's tests.yml run.

## GPU left to the manager (none owed by this docs run; the merges whose lines were written owed these per their own reports)

- g14: the CUDA-12.x sm_61 build; the P40 `SAGUARO_GDN_CHUNK=1/2` rerun (one refusal line + a normal answer, the
  KL row now an identity); V100 gdn_chunk_parity + bench; the p40_sweep rerun.
- pr-take-2: #1382 long-prefill CPU-lane card test; #1381 `--gpus 2` load (the pinned-expert line drops by GPU 1's
  share); #1371 repeated `--tp 4` starts; #1395 two-call round through the Inkling GGUF's own template.
- ci2: one eyeball of a card-side failed load under llama-swap. w2: the per-machine live page line.
- g13: the Mac follow-up card step (1M start etc.) belongs to the YaRN work, not to this line.
- Plus the standing release-night GPU half (maya_changed benches, goldens, refresh_prices, page_check) from R1.

## Files

- Changed: `CHANGELOG.md` (9 new lines + 1 sentence + 1 marker), `docs/release-notes-1.2.5.md` (81 lines - the
  macOS line gained the 262144 clause; "under ~80" - see open question 3).
- Scratch: scratch/r8-rename-{env,internal,upstream}.log.

## Open questions

1. #1355 was judged internal (no visible symptom, opt-in path, no answer change); if the manager wants every upstream
   number named, it rides the Hy4 section.
2. The "Three upstream fixes" line's #1335: pr-take-1's report says it "changes behaviour only for a conversation
   that had leaked" - a leak fix. Left unmarked (bug-side change only, like t3); a parenthetical is one edit away if
   the manager reads it as answer-changing.
3. release-notes-1.2.5.md is 81 lines after the mirror; trimming the ROCm-allowlist sentence returns it to 80.
4. Whether w2's console-error fix deserves its line (shipped page code, invisible to users) or counts internal with
   the tool half - kept it as a line; easy to drop.
5. pr-take-3 / r4 / r5 / r6 / r7 merged after this run need their gap check at the next pass (they may be
   docs-audit fixes that need no lines, or user-visible fixes that do).
