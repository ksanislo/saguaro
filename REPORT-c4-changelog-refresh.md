# REPORT - C4: bring the draft 1.2.5 CHANGELOG section up to date with dev's merges since the c3 refresh

Plan: `PLAN-c4-changelog-refresh.md`. CHANGELOG.md only. The c3 refresh is merge
`15a262bc85ea06d3b004739a488ea98e555947f3`; the merges since it are `ref/merges-since-c3.txt` (11 merges +
1 docs commit). For each I read the merge commit (`git show --stat`, full message) and, where it was in git
history, the branch's REPORT (`REPORT-p125z2-qfn-host-kv-race.md`, `REPORT-s7-mm3-park-offthread.md`,
`REPORT-a2-amd-ds4-mm3-land.md`, `REPORT-w1-web-no-wake.md`, `REPORT-mp2-metal-batch-refusal.md`,
`REPORT-d1-hy4-amd-docs.md`, `REPORT-b1-bench-compare-qfn.md`), then added one user-facing line to the right
subsection of the 1.2.5 draft in the existing style. No other section touched.

## What changed (CHANGELOG.md, 1.2.5 draft only - 39 insertions, 0 deletions, 8 new bullets)

1. **Reliability (Qwen3.8-Flash-Next)** - **p125z2** (`3af39f49d`): the host K/V race closed - writer/give-back
   per-pool gating, a moved base is dropped and recaptured instead of replayed, a routine grow/trim no longer
   stops the engine, and a fatal fault leaves the silent 512-entry ring in the log (SIGUSR1 on a live engine).
   Number from the merge message: the 11-29 fault of a 181K-token conversation. The card's A/B
   (decode 47.8 vs 47.8) is evidence of no cost, not a user number, so it is not quoted.
2. **Apple Silicon (Qwen3.8-Flash-Next)** - **mp2** (`48a1293b0`): `--batch` / `--parallel` refused with one
   warning, one conversation at a time, no crash-loop; setup no longer writes `--parallel` into a Metal config.
3. **Hy4-Flash** - **d1** (`e4bd70e19`): offered on AMD as a choice, not the recommendation; the setup text, the
   Models-page line and the docs now say it ran (RX 9070 XT, Maya-S IQ2_S: 17.3 writing / 445 reading).
   Placed after c3's "Offered on AMD now" bullet (that one is g11's offer itself; d1 is the wording change).
4. **DeepSeek-V4.1-Flash** - **a2** (`91569c168`), first half: runs on AMD - RX 9070 XT, GSQ-RCO IQ2_XS at 64K:
   160 / 619 / 1097 tok/s at 2K / 8K / 32K (was 118 / 210 / 200), answers 14-31; setup writes `--ssd-cache auto`
   for GGUFs on AMD Linux; NVIDIA unchanged.
5. **MiniMax-M3.1-Flash** - **s7** (`6f6026c78`): parks in the background - pooled background park (up to 32 GB,
   under half the free RAM, touched once at open), the log says every park's path, inline stays the fallback;
   card numbers 14.5 s -> 7.5 s worst pause at 100K and 100033 tokens reused. And **a2** second half: runs on
   AMD - Maya-S 16K: 69 / 118 (was 45 / 45), answers 5.5 (was ~4.1), no swap; NVIDIA unchanged. a2's two engine
   halves follow the house pattern of Hy4's own AMD bullet (one line per engine subsection, one merge).
6. **Server, Monitor and tools** - **w1** (`d53055f4f`): the web page no longer wakes an unloaded model behind
   llama-swap (the Models page reads llama-swap's own list now, load/timer requests gated on the model being
   up); **b1** (`81066f3b4`): `--bench --compare` works for QFN again - the other commit's engine builds where
   it really lives with this build's settings, one command builder for both A/B sides (the -25.9 % fake pair
   named in the merge message is cited as what it can no longer do).
7. **Docs** - the docs commit `6118d904e` (ref line 12): our own `--bench` figures in `docs/SPEEDS.md` /
   `docs/BENCHMARKS.md`: DeepSeek 21.1 / 382 and MiniMax 7.7 / 191 on 4 x T4, Qwen3.8 UD-Q4_K_XL 25.6 / 721 on
   2 x T4 and 20.6 / 725 on one T4. No machine name from the commit message is used (no mangonel notes);
   the figures are ours, as the plan requires.

## Skipped merges (test-only / card-test-only / internal tooling)

- **t4b** (`b1c13472d`) - `tools/card_tests/park_beside*` fixes: card-test tooling, no shipped file.
- **t5** (`50582ac95`) - `tools/test_docs_new_engines.py`: test-only.
- **mp3** (`eb73fc5e3`) - the macOS CI job building the QFN Metal engine: `.github/workflows/macos.yml` only,
  internal tooling; a user notices nothing.
- **g13** (`a3ac6bf39`) - the Mac context menu *stays* at 262144 (a test holds it there + METAL.md says why):
  no user-facing behaviour change, the plan's own highlight list does not name it. See open questions.

## The plan's "DO include" guards (already in the section - verified, nothing added)

- **P40 sm_61 switches, off by default** - the Pascal bullet ("The bit-exact speed switches have Pascal twins,
  all off by default", from c2's p40a) is present, untouched.
- **Upstream Maya v1.1.79-84 intake, one line + headline items** - the "Upstream (Project Maya v1.1.79 -
  v1.1.84) / Taken in" bullet and the "Based on Project Maya v1.1.84" base line are present, untouched.
- **saguaro top** - present under its current name: c2 wrote the terminal-Monitor bullets as `./saguaro.sh top`
  and merge s6 (`fab4eee60`, before c3) renamed the command to `./saguaro.sh monitor` (alias `stats`); the
  section carries the monitor bullets (plus s3's Context-row and s12's dashboard bullets). c3's plan had said
  "make sure no `saguaro top` is left" - that holds, and nothing since c3 touches it. No new line was due.

## Files

`CHANGELOG.md` only (the 1.2.5 draft at lines 22-305; the 1.2.4 section at 307 and everything below are
untouched).
No code, no generated file, no `serve/qfn_engine.py`, no docs. Interim material (merge stats/messages, the
branch reports, the c2/c3 diffs) under `scratch/`, uncommitted.

## Tests run

None. The plan names no test modules and the change is CHANGELOG prose only (as in c2/c3).

## Verification done

- `git diff --stat`: `CHANGELOG.md | 39 +`, one file, insertions only.
- `git diff -U0` hunk headers all land inside the 1.2.5 draft (new lines 41, 114, 157, 174, 185, 262, 281;
  1.2.4 is untouched at old 268 / new 307).
- Every number and switch name traced to its merge message / branch report: 181K, 512-entry ring, SIGUSR1
  (p125z2); 32 GB / half the free RAM / 14.5 -> 7.5 s / 100033 (s7); 160 / 619 / 1097, 118 / 210 / 200,
  14-31, `--ssd-cache auto`, 69 / 118, 45 / 45, 5.5, ~4.1, 16K, 64K (a2); `/v1/models` (w1); one-at-a-time +
  Metal-config `--parallel` (mp2); 17.3 / 445, Maya-S IQ2_S, choice-not-recommendation (d1); -25.9 % (b1);
  21.1 / 382, 7.7 / 191, 25.6 / 721, 20.6 / 725 (6118d904e).
- grep over the new text for `mangonel` / `mortar`: none; every speed quoted is ours.

## Open questions

- **Known issues untouched.** p125z2 gated the conversation-snapshot restore site, so it plausibly closes the
  still-open draft item "Restoring a parked conversation can intermittently bring back the wrong pooled indexer
  rows (a restore-side race in the elastic K/V pools, pre-existing)" - but the merge message never says so and
  the plan says "Do not touch other sections", so the item stays. A card confirmation would let a follow-up
  delete it.
- **g13 skipped**: if the release notes should tell Mac users *why* the context menu stops at 262144 (no YaRN
  in the Metal engine), one line in the Apple Silicon subsection can be added; as merged it changes no
  behaviour, only what the test pins and what METAL.md explains.
- The docs commit's message mentions the Inkling 2x T4 re-check (72.6 / 1453) but the tables kept 72.3 / 1456
  (the C3 review's Medium 1 on that cell is still open) - my Docs line quotes only the figures that landed.
- The Upstream bullet's "about 9%" is c2's wording the C3 review already flagged (vs the documented +7.9 %);
  not a merge since c3, left as c3 left it.
