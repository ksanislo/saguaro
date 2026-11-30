# REPORT - C2: bring the draft 1.2.5 CHANGELOG section up to date with dev's merges since the c1 draft

Plan: `PLAN-c2-changelog-refresh.md`. Scope: CHANGELOG.md only, the 1.2.5 draft section only.

## What changed

The draft 1.2.5 section (c1, merged 774a279c) got one user-facing line for each of the fourteen merges in
`ref/merges-since-c1.txt`, read off each merge commit (`git show --stat`) and the branch's REPORT in git history.
No merge on the list was test-only, card-test-only or internal-tooling, so none was skipped; the p40a line names the
engine switches and leaves `tools/card_tests/p40_sweep.sh` out (internal tooling). No mangonel notes.

| Merge | Line added, where |
|---|---|
| p125v-admit-reuse (8b8080f43) | new **Faster follow-ups** subsection: a follow-up beside a decoding conversation copies an idle slot's cached start - `210 prompt tokens (191 reused) read in 3 ms ... reused from idle slot 0` vs all 210 in 138 ms |
| ds4-elastic (27173e866) | new **DeepSeek-V4.1-Flash** subsection: ckv + index keys elastic by default (granules from a 256 MiB pool a card), memory at the load no longer depends on `--max-context`, the pool grows between answer rounds in a single-conversation run |
| g8-ds4-defaults (994102d52) | DeepSeek subsection: `SAGUARO_DS4_SLOT_KEEP` on by default, the setup names `<model>/var/slots` |
| g7-mm3-elastic (9bfd862ad) | new **MiniMax-M3.1-Flash** subsection: elastic index keys default on (32768-position start where it fits), streamed host K/V pinned in steps, `--max-context 1048576` costs a short chat nothing |
| g5-hy4-pause (2242e4741) | **Request priority**: Hy4-Flash answers pause mid-answer (READY `stop pause keepread`), state kept |
| pr-take-1 (793cd4b8f) | **Reliability (every engine)**: #1335 (GLM cancelled-prompt leak, slot-folder caveat), #1371 hy4_tp half (`--tp` first-use hang), #1256 (link path timed at load, upstream decode 5-8%) |
| saguaro top chain (6e935ba63) | **Server, Monitor and tools**: `./saguaro.sh top` - the terminal Monitor, colour/graph ladders, VT100, keys, `--once` / `--plain` |
| s3 (37de21a4a) | Server, Monitor and tools: top's Context row shows a fixed-width `0 parked` instead of `- parked ×-` |
| g3-hy4-elastic (7ccb87ff7) | new **Hy4-Flash** subsection: K/V grows with what a conversation writes (host pin steps, VRAM doubling reservation, 0 MiB pinned at the load) |
| g4-hy4-1m (549edd0ea) | Hy4-Flash subsection: the native 1M context is offered, the fit charges one 32K elastic step, past-131072 picks marked "not tested yet" |
| g10 (d7a133c64) | Request priority: a stopped QFN batch read keeps what it read (`slot_keepread=1`, `BRA <slot> 0 cancel kept=<n>`), a card run reused 6638 of 6659 tokens |
| u84a (c581e882b) | new **Upstream (Project Maya v1.1.79 - v1.1.84)** subsection: one line + headline items (GEMVs ~9% on NVIDIA, Ling files arrive, GLM `--prefill auto` retry, `--tp` pairing), pointing at the intake section below (which the merge itself already added); the draft's base line moved v1.1.78 -> v1.1.84 |
| p40a (7feb95cf6) | new **Pascal (Qwen3.8-Flash-Next)** subsection: `SAGUARO_ATTN_V3` / `SAGUARO_ARGMAX_ROWS_SM61` / `SAGUARO_SM61_Q8ROWS1` twins and the empty sm_61 defaults table, all off by default |
| s4 (74e9466f1) | Hy4-Flash subsection: the INFO line gained `kv_bytes_token`, so serve sizes Hy4 conversation caches instead of showing nothing |

New subsections sit where the draft's platform/engine grouping puts their kind: Pascal after Apple Silicon,
Hy4-Flash / DeepSeek-V4.1-Flash / MiniMax-M3.1-Flash before Inkling 2 Mini, Faster follow-ups after Request
priority (as 1.2.4 had one), Upstream before Docs. Other sections (1.2.4 and below, the upstream intake sections)
untouched; Known issues untouched.

## Files

- `CHANGELOG.md` - the only file changed (71 insertions, 1 deletion: the fourteen lines, four new subsection
  headings, and the base line v1.1.78 -> v1.1.84).

## Tests

The plan names no test modules (docs-only task), so none were run, per the plan's "run ONLY the test modules the
plan names". Checked instead: every new line is <= 119 columns (the draft's wrap), the switch names were read off
the merged `docs/SETTINGS.md` (`SAGUARO_SM61_DEFAULTS`, `SAGUARO_ATTN_V3`, `SAGUARO_ARGMAX_ROWS_SM61`,
`SAGUARO_SM61_Q8ROWS1`) and the branch reports, and the numbers used (6638/6659, 210/191/3 ms/138 ms, 9%, 5-8%,
32768, 256 MiB, 1048576) all come from the merge messages or the branch REPORTs quoted above.

## Open questions

- The 1.2.4 known issue "Under `--batch`, a follow-up that arrives while another conversation is answering can be
  read again in full" is now partly answered by p125v + g10, but the P125v report keeps the parked-cache and
  session-dir rungs out and says gain-scaled deep cases still go the old way - so it stayed under "Still open from
  1.2.4"; the manager may want it moved to "fixed in this draft" with a qualifier.
- The draft's caveat "Nothing here changes what a model answers, except the one item marked as such" - pr-take-1's
  #1335 changes behaviour where the leak hit (a conversation could start from another conversation's cancelled
  prompt). Not marked as an answer-changer (the fix restores the right context); flag if the manager wants it
  marked like the first Reliability item.
- The Hy4 1M line says past-131072 picks are marked "not tested yet" - `CONTEXT_TESTED["hy4"]` is still 131072
  (the G4 report leaves raising it to the card runs).
- The s3 line describes a fix to a tool new in this same draft; kept as its own line per the plan's one-line-per-
  merge rule, but it could be folded into the `top` line at release time.
