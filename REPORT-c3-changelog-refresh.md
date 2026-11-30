# REPORT - C3: bring the draft 1.2.5 CHANGELOG section up to date with dev's merges since the c2 refresh

Plan: `PLAN-c3-changelog-refresh.md`. CHANGELOG.md only. The c2 refresh is merge
`cb401fcf0edcb8f4626b89845587fea7eb22d795`; the merges since it are `ref/merges-since-c2.txt` (15). For each I read
the merge commit (`git show --stat`) and, where it was in git history, the branch's REPORT, then added one
user-facing line to the right subsection of the 1.2.5 draft in the existing style. No other section touched.

## What changed (CHANGELOG.md, 1.2.5 draft only - 23 insertions, 0 deletions)

Four new bullets, all inside the 1.2.5 draft:

1. **New `**GLM-5.3-Flash**` subsection** (between Pascal and Hy4-Flash) - one bullet for **g6**
   (`b0d0c6981`, REPORT-g6-glm-elastic-default.md): the 1M context costs nothing until used - elastic on by default
   (`SAGUARO_GLM_ELASTIC` unset = on), the pinned latent cache starts empty and grows, the prompt chunk no longer
   shrinks with the ceiling; numbers from the merge message (20K read at 1M = 0.99x the 32K time, 0 MiB pinned at
   load, menu reaches 1048576); `SAGUARO_GLM_ELASTIC=0` is the old carve, CUDA-only (the AMD configs write the off
   word). This is consistent with the still-open known issue "On AMD (HIP), GLM-5.3's latent cache is still pinned
   whole at load".
2. **Two Hy4-Flash bullets** - **g11** (`6a0170155`, REPORT-g11-hy4-hip.md): offered on AMD now, the engine opens the
   picked GPU (the RX 9070 XT, not the boot card), the VRAM plan reserves what HIP allocates after placement, with
   our own measured speeds (445 tok/s reading / 17.3 writing on a 78K-token read). **g12** (`624274f03`,
   REPORT-g12-hy4-hip-elastic.md): the elastic K/V works on AMD and on a single GPU too - the host pin opens on a
   registration proof where the driver refuses the attribute, the rows and pooled keys reserve through ROCm's own
   VMM, and a 1M start that used to pin 8 GB of host RAM now differs from a 131K one by 73 MiB.
3. **One Inkling 2 Mini bullet** - **p125u** (`dd31fd072`): the cache grows past its 32K start step in whole VMM
   units, the expert tier gives way first (coldest experts demoted to host RAM, VRAM back to the cache), a trim
   returns whole chunks; numbers from the merge message (60K growth read answered, 299 experts demoted, 1 GiB
   returned). It follows the existing "until the cache can grow into the ceiling" sentence, which it now realizes.
4. **One Server/Monitor bullet** - **the Monitor redesign chain** (`998bbb4d5`, REPORT-m1..m5 + REPORT-f1): the web
   Monitor rebuilt - Throughput card with width-stable numbers, a Now card with one layout for 0/1/N chats, fixed
   Conversations/Requests tables with priority + flags columns, GPUs as one table over a six-tile System strip,
   Context/Experts cards with legends and the explanations folded away, and a per-conversation priority set from the
   page. Placed before the terminal-Monitor bullet, which mirrors it.

## Merges already covered by the c2 refresh or by their own branch (no new line)

- **s6** (`fab4eee60`) terminal Monitor `./saguaro.sh monitor` (alias stats) - already a bullet; the plan's "make
  sure no `saguaro top` is left" holds: the 1.2.5 section has no `saguaro top` / `.sh top` / `` `top` `` anywhere
  (verified by grep over the section).
- **s9** (`5e5ca2ada`) per-API-key priority - already a bullet.
- **s10** (`dd0986913`) console screens in Saguaro's desert colours + `monitor` opens the dashboard - already a bullet.
- **s11** (`0e25e33bf`) QFN `SAGUARO_*` CMake options + sm_60/61/70 with no experimental gate (the P40 sm_61
  switches) - already a bullet in the Pascal subsection.
- **s12** (`97c1727eb`) console dashboard info box names the model + priority column words - already two bullets.
- **u84c** (`fba6d7e02`) upstream Maya v1.1.79-84 ik2 part - the intake is the "Upstream (Project Maya v1.1.79 -
  v1.1.84)" bullet (one line + headline items) and its user-facing ik2 item ("minimal" effort = 0.1) is the Inkling
  bullet; both already present.
- **README redesign** (`ed3d1fa61`) - already the Docs bullet (added by c2).
- **g9** (`8793e2a8d`) Inkling 2 Mini takes PAUSE - already in the Request-priority bullet ("Inkling 2 Mini low
  reads now pause mid-read and resume without re-reading where the engine keeps", from c1).

## Merges skipped as internal tooling / card-test tooling

- **t2** (`4674b6a86`) the P40 sweep's clock/power/throttle state recording - a benchmarking tool
  (`tools/card_tests/p40_sweep*`), not user-facing.
- **t1** (`34cffe05c`) park.sh conversation sizing - a card-test helper (`park_build.py` / `test_park_build`), not
  user-facing.

No mangonel-hardware notes were added; the only speeds quoted (445 / 17.3 tok/s, 0.99x, 73 MiB, 299 experts, 1 GiB)
are our own card measurements named in the merge messages.

## Files

`CHANGELOG.md` only (the 1.2.5 draft). No code, no generated file, no `serve/qfn_engine.py`, no docs.

## Tests run

None. The plan names no test modules and the change is CHANGELOG prose only; per the plan I ran no test modules.

## Verification done

- `git diff --stat`: `CHANGELOG.md | 23 +`, one file, insertions only.
- `git diff -U0` hunk headers all land inside the 1.2.5 draft (new lines 122, 142, 174, 204; the 1.2.4 section is
  untouched).
- grep over the 1.2.5 section for `saguaro top` / `.sh top` / `` `top` ``: none.
- Switch names and numbers in the new bullets traced to the merge messages / REPORTs
  (`SAGUARO_GLM_ELASTIC`, `HY4_KV_*`, `SAGUARO_IK2_KV_START`, 445/17.3, 0.99x, 0 MiB, 1048576, 73 MiB, 299, 1 GiB).

## Open questions

- The Upstream intake bullet's "Hy4-Flash decodes about 9% faster on NVIDIA" was flagged by the C2 review
  (`00f6a80ce`, Medium 1) as not matching the documented #1292 figure (+7.9% on a V100). It is c2's wording, not a
  merge since c2, so I left it; the manager may want it corrected to the measured number.
- The web Monitor rebuild bullet is one line for a six-commit chain (m1-m5, f1); if the release notes want each
  change itemised, that bullet can be split, but the plan asked for one line per merge.
- p125u's growth is card-measured on the mortar rig (299 experts demoted, 1 GiB returned); the draft does not state
  the card model, matching the "no mangonel-hardware notes" rule and the existing Inkling bullets' style.
