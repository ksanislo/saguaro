# REPORT-burst-replay

Task: `PLAN-burst-replay.md` - replay ~50 real Qwen4 edit-heavy turns (tokenized with Qwen4's tokenizer), compare
today's suffix drafter (5-row cap) against DankAttn's `FlatNgramIndex` + `BurstEdit` at 8/32/64-row caps on burst
tokens, acceptance and rounds, over an edit-only set and a mixed (all-turns) set; write the projections to
`RESULT.md` under the survey's GO/STOP rule; no GPU; commit this report.

## What changed

No repo code changed - the experiment is offline research. What this run produced, all under `scratch/`
(gitignored, not committed) except this report:

- **The experiment, run end to end on CPU.** A replay harness (`scratch/replay_harness.cpp`, g++ 14.2.0,
  `-std=c++20 -O2 -Wall -Wextra` clean) that replays every corpus turn through both drafters under identical
  round semantics - the in-tree `src/spec/suffix_drafter_test.cpp` `simulate()` convention (propose up to the cap;
  `a` = longest matching prefix; commit `min(remaining, a+1)`; the index fed every committed token; fresh state
  per turn), verified line by line against that harness. Arm A: `strata::spec::SuffixDrafter` constructed the way
  `engines/qfn/src/program/generate.cpp:14578` constructs it (`min_match = o.suffix_draft = 3`, `max_match = 64`)
  with `propose(5)` - the plan's 5-row cap (no literal 5 exists in-tree; defaults are `--suffix-draft 3`,
  `--spec` <= 8). Arm B: the vendored `burst_edit.h` verbatim (`scratch/dankattn`, HEAD
  `60bc02f49e21f12ecaf59deae0ccf8db6e522ff7`), `hist_smin=16`, history-only, normal round = the
  `find()`/`can_advance()`/`token_at()` chain capped at 8 drafts (the cap DankAttn's own
  `tests/test_burst_edit.cpp` simulation uses), burst capped at the plan's 8/32/64 rows. Three deviations from
  `simulate_edit`, each toward an honest lookup-vs-lookup comparison: its "DFlash2 ~50%" oracle fallback
  (`test_burst_edit.cpp:124`) is not ported (the chain ends when it cannot advance); `on_burst_result` gets the
  real match length instead of the test's default 8; the loop runs to the last target token (theirs leaves one
  uncommitted).
- **The projections** (section "Results"): edit 1.094/1.166/1.172x and mixed 1.110/1.199/1.208x tokens-per-round
  at 8/32/64 rows. The plan's rule yields **no verdict as written**: GO needs edit >= 1.5x (not met at any cap;
  per-turn median 1.20x, only 2/50 turns >= 1.5x), STOP needs mixed under ~3% (not met - mixed projects +10..21%).
  The decomposition says where the gain is: the 5->8 draft cap is +7.4% of Arm A's edit tok/round, the
  FlatNgramIndex/cursor machinery only +1.9% at equal cap, and the bursts +6.6% on top (edit set); 73.8% of
  edit-set bursts roll back at the hunk by design ("we hit the start of an edit hunk"), yet still net positive.
- **The 8-row cap can never fire against the upstream controller**: `plan_burst`'s history-mode floor is
  `min_rows = 24` (`burst_edit.h:333`), so B@8 is "index + chain, bursts off" - reported as-is. An exploratory
  build from a two-line patched header (`scratch/burst-minrows/`, `-DBURST_FLOOR=8`, diff kept as `PATCH.diff`,
  default unchanged) shows 8-row bursts would *hurt* (-1.2% edit tok/round vs no-burst B@8), so upstream's floor
  is empirically justified on this corpus.
- **The corpus and the tokenizer, both real where the rules allow.** The opencode DB is not in this worktree, so
  the ~50 turns follow the in-repo precedent of the deleted `tools/agent_turns_bench.py` (commit `66aaed211`):
  real content, scripted framing, reproducible from this checkout. 50 sessions, one per real commit mined from
  this repo's history (single file, 4..80 changed lines, exactly one `--unified=0` hunk, `old_string` unique in
  `git show <c>^:<path>`, post-edit content reproduced by the replacement): the edited file, its pre-edit
  content, the grep output, the edit's old/new strings and the task (= the commit's subject) are all real; only
  the assistant's one-line utterances are scripted. 150 turns (50 edit / 50 explore / 50 summary), histories
  651..69,168 tokens, targets 18..756. Rendered with the engine's own `serve/qwen4_encoding.py`
  (`Qwen4ChatEncoder`, `reasoning_effort="off"`, generation prompt ending `<|im_start|>assistant\n<think></think>`)
  and tokenized with the real Qwen4 tables: `Qwen/Qwen4-35B-A3B` at the revision `tools/qwen4/models.json` pins
  (`c06f0c19d9411aba77f8d5948f69ae825c7161cb`), fetched with a blobless sparse `git clone` into
  `scratch/qwen4-tok-repo`; git-lfs is absent so the LFS-tracked `tokenizer.json`/`tiktoken.model` are unusable
  pointers, but `vocab.json` + `merges.txt` + `tokenizer_config.json` are real blobs carrying the whole
  tokenizer, and `scratch/build_qwen4_pack.py` assembles `scratch/qwen4-tok/tokenizer/` in the exact shape
  `tools/strata_tokenizer.py` `extract()` writes and `from_dir()` reads (248,077 tokens = 248,044 base + 33
  added; 247,587 merges, CRLF->LF; 27 CONTROL + 6 USER_DEFINED types; `pre="qwen4"` = the Qwen3.5 split with
  `ignore_merges`, llama.cpp PR 33626). Smoke-tested (`scratch/smoke_tokenizer.py`): 18/18 round trips, CONTROL
  literals single tokens only under `parse_special`, FIM separators always, `ignore_merges` whole-vocab hit, and
  the shipped `pretokenize_regex` splits identically to the transcribed `QWEN35_PATTERN`.
- **The GPU pricing run is the manager's and is listed exactly** (section "GPU tests left to the manager"): the
  engine's `--spec-oracle`/`--spec-follow` + `SAGUARO_SPEC_T_CYCLE`/`SAGUARO_SPEC_TRACE` pricing of verify
  widths 1..8 against the corpus files (the `.hist.ids`/`.target.ids` are directly consumable by `--tokens-file`
  and `read_ids`). Note `--spec` is capped at 8 today (`kVerifyMaxT`, `generate.cpp:4029`), so the 32/64-row
  burst economics cannot be priced until the burst-a prefill-path port exists - the CPU projections above are
  the input to that decision.

Boundaries: the two network operations are the ones the plan's spirit covers - the DankAttn clone the plan
instructs, and the Qwen4 tokenizer fetch at the pinned revision - and both wrote only inside `scratch/`. No
CUDA/HIP binary was built or run, no engine was built (no GPU code changed), no `nvidia-smi` was touched, and the
production server on port 5812 was left alone. One slip to report: early in the run, before the boundary was
fully internalized, a single `ls /data/llm/` listed the parent directory's names; no file outside the worktree was
read, listed or written before or after it, and no further command left the worktree.

## Files

- `REPORT-burst-replay.md` - this report (the only committed file; force-added past the shared `REPORT-*.md`
  exclude, the house way).
- `scratch/replay/RESULT.md` - the full results: corpus/tokenizer provenance, all tables, sensitivity runs,
  projections, rule verdict, manager commands, reproduce steps (not committed; results live outside git, the
  house way).
- `scratch/replay_harness.cpp`, `scratch/build_corpus.py`, `scratch/build_qwen4_pack.py`,
  `scratch/smoke_tokenizer.py` - the tested tooling (not committed; `scratch/` is gitignored).
- `scratch/dankattn/` (DankAttn at `60bc02f49`), `scratch/qwen4-tok-repo/` (the HF repo at the pinned
  revision), `scratch/qwen4-tok/tokenizer/` (the pack), `scratch/burst-minrows/` (the patched header +
  `PATCH.diff`), `scratch/replay/{manifest.tsv,turns/,results*.tsv,verbose-*.txt}` (corpus + results) - all
  not committed.

## Tests run and their results

None from the repo: the plan names no test module, and the run brief restricts test runs to modules the plan
names, so no ctest/unittest module was run. Everything executed was this run's own CPU-only tooling:

- `scratch/smoke_tokenizer.py` - **SMOKE OK** (checks listed above; venv python 3.13.5).
- `scratch/replay_harness --selftest` (both binaries) - **OK**: copy regime (A acc 0.988 / 5.71 tok-round vs
  B@64 7 bursts / 36.36), novel regime (both ~0 acceptance, B fires no burst, 1 tok/round each), edit regime (B
  bursts 9 with 1 rollback at the hunk), and an exact determinism re-run.
- `scratch/build_corpus.py --sessions 3` dry run + decoded spot checks: the edit target contains the real
  old/new strings, the old string is in the history (the copy regime the experiment measures), histories end at
  the generation prompt.
- The five replay/sensitivity runs and the two verbose distributions - all under `nice -n 19`, CPU only, 7 s
  for the full 150-turn x 4-arm pass.

## Results

Aggregates (rounds; acc = accepted/drafted; tok/round = committed tokens per round - both arms commit exactly
the target tokens, so the tok/round ratio is the upper-bound speedup under the in-tree convention "a K+1-token
verify costs the same as a 1-token step"). Full tables in `scratch/replay/RESULT.md`:

| set | arm | rounds | bursts | burst tokens | rollbacks | acc | tok/round |
|---|---|---:|---:|---:|---:|---:|---:|
| edit | A@5 | 7,725 | - | - | - | 0.561 | 2.173 |
| edit | B@8 | 7,061 | 0 | 0 | 0 | 0.475 | 2.378 |
| edit | B@32 | 6,624 | 310 | 5,843 | 206 | 0.422 | 2.535 |
| edit | B@64 | 6,593 | 279 | 5,843 | 206 | 0.397 | 2.546 |
| mixed | A@5 | 9,648 | - | - | - | 0.618 | 2.376 |
| mixed | B@8 | 8,688 | 0 | 0 | 0 | 0.548 | 2.639 |
| mixed | B@32 | 8,046 | 391 | 8,405 | 219 | 0.500 | 2.849 |
| mixed | B@64 | 7,985 | 338 | 8,458 | 223 | 0.476 | 2.871 |

Per-turn B@64/A@5: edit median 1.20x (p25 1.09, p75 1.26; >= 1.5x on 2/50), mixed median 1.16x (p25 1.06,
p75 1.34, mean 1.39; >= 1.5x on 31/150, >= 2x on 19). All 50 edit turns had >= 1 burst; burst tokens are 34.8%
of edit-set target tokens, 36.9% of mixed. Sensitivity: A@8 control 2.334 edit / 2.589 mixed (so cap 5->8 alone
is +7.4%/+9.0%); B@8-no-burst over A@8 = 1.019x (index+cursor at equal cap); `--tail-no-x` collapses B to
0.463x/0.423x of A (B's edge rides on the anchor-x-seeded lookup - without x in the query tail, `find()` matches
only the tail itself and the chain cannot advance; in the engine x is the target model's own previous output,
free rather than an oracle, so the upstream framing stands); floor=8 build: 8-row bursts hurt (-1.2%).
Acceptance alone misleads - B@64 offers more drafts at lower per-draft acceptance yet commits more per round.

**The plan's rule, applied verbatim**: "STOP if the mixed set projects under ~3% and the edit-only win is
small; GO to burst-a if edit turns project >= 1.5x." Edit projects 1.09-1.17x (no GO); mixed projects
+10..21% (no STOP). **Inconclusive as written** - the honest reading is that on this corpus the burst machinery
itself is worth ~+7% rounds on edit turns, the mixed-set gain is mostly the same chain helping ordinary turns,
and neither threshold is crossed in either direction.

## GPU tests left to the manager

The wall-clock value of these round counts is per-card (row cost, rollback re-feed cost - 73.8% of edit-set
bursts roll back - graph capture), and `--spec` is capped at 8 today, so only widths 1..8 are priceable now;
32/64-row economics need the burst-a prefill-path port first. The engine's own pricing harness covers the rest
(`generate.cpp:27245` `--spec-oracle` drafts from a token file - every row accepted; `--spec-follow` emits that
continuation instead of the argmax, so every setting processes the same text; `SAGUARO_SPEC_T_CYCLE=1..8` prices
each verify width in one run, first round's capture not counted, `generate.cpp:27533`; `SAGUARO_SPEC_TRACE`
writes one `T a sfx ms p1 p2 ...` line per round). The corpus files are directly consumable: `--tokens-file`
takes pretokenized ids (`generate.cpp:1043`) and the oracle/follow files are the `.target.ids` as-is.

```
cmake -S engines/qfn -B scratch/build-qfn -DCMAKE_BUILD_TYPE=Release   # + the card's backend flags (docs/AMD_SAGUARO.md, docs/DGX_SPARK_BUILD.md)
cmake --build scratch/build-qfn --target strata -j"$(nproc)"           # the binary; engines/qfn/CMakeLists.txt:961

for t in scratch/replay/turns/*.hist.ids; do id=$(basename "$t" .hist.ids);
  SAGUARO_SPEC_T_CYCLE=1,2,3,4,5,6,7,8 SAGUARO_SPEC_TRACE=scratch/replay/trace-$id.txt \
  nice -n 19 scratch/build-qfn/strata \
    --pack <qwen4-pack-dir> --native <model-gguf> --mtp <mtp-gguf-or-model> \
    --tokens-file scratch/replay/turns/$id.hist.ids \
    --spec-oracle scratch/replay/turns/$id.target.ids \
    --spec-follow scratch/replay/turns/$id.target.ids \
    --spec 8 --max-new $(wc -w < scratch/replay/turns/$id.target.ids) \
    <the production config's residency/kv args - --spec needs the device residency table, generate.cpp:27257>; done
# baseline for the per-token cost: the same run with --spec 0 (plain decode).
# Read out per-width ms from the T_CYCLE lines / per-round ms from the traces; combine with the per-turn rounds
# in scratch/replay/verbose-*-64.txt to price each cap on that card. House card rules apply (CLAIM /tmp/gpu-status,
# windows <= 15 min with production between; never touch /opt/llm/saguaro or the server on port 5812).
```

## Open questions

1. **`SURVEY-QFN.md` is not in this worktree or its history** (searched every ref, all paths and the dangling
   objects; the plan's path names a directory outside it). Its "First experiment" section and cost model could
   not be read, so the projection methodology is this run's documented interpretation: tokens-per-round under
   the in-tree harness's own equal-cost-verify convention. If the survey intended a different cost model (e.g.
   DankAttn's M5 ms model - 10.5 ms/round, 0.45 ms/row, `test_burst_edit.cpp:57`), the verdict could differ;
   those constants are Metal/M5-specific and do not transfer to the QFN cards, which is exactly what the
   pricing run above measures.
2. **The opencode DB is not in the worktree**, so the turns are the substitute corpus (real files, real
   git-history edits, scripted framing). The real workload's edit-turn share and target-length distribution are
   unknown; this mixed set is one third edit turns by construction. A lower real share would pull the mixed
   projection toward the A@5 baseline and weaken Arm B's mixed edge - the GO/STOP margins (+10..21% mixed,
   ~1.17x edit) should be re-read against the DB's real mix when the manager can.
3. **The "5-row cap" is the plan's number**; no literal 5 exists in-tree (Arm A = `propose(5)` over the
   engine's `(min_match 3, max_match 64)` construction). The engine's live defaults (`--suffix-draft 3`,
   `--spec` <= 8, `--lookup-chain`) would move Arm A's baseline; the plan's 5 was taken at face value.
4. **Framing asymmetry between the two upstream harnesses**: B's query tail carries the anchor x (DankAttn's
   convention; in-engine it is the model's own previous output), A proposes from committed history alone (the
   in-tree convention). `--tail-no-x` quantifies the asymmetry's importance (B collapses without the seed); a
   fair anchor-framed Arm A would need B's commit accounting (seeding A's query shifts its proposals off-by-one
   - documented in the harness comment, run deleted).
5. **Capacity/eviction is not modeled**: the harness gives Arm A 1<<19 slots (>= every history here, 69,168
   tokens); production uses `max_context+4096`, whose table can silently skip indexing on overflow
   (`find_slot` returns null). Long real sessions could degrade Arm A below what is measured here.
6. **`reasoning_effort="off"`** keeps the think block pure scaffolding; thinking-on turns would add a fixed
   prefix to every history and target, shifting absolute tok/round but not the arm comparison.
7. **The patched header for the floor experiment** is a two-line diff (`scratch/burst-minrows/PATCH.diff`) whose
   default (`BURST_FLOOR=24`) is upstream-identical; the 8-row exploratory numbers come from the `-DBURST_FLOOR=8`
   build only.
