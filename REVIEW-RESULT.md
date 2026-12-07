# REVIEW-RESULT - burst-replay

Verdict: **MERGE-WITH-NITS**

## The diff

`git diff ec20e9978..HEAD` is one commit (8b41122ea), one file: `REPORT-burst-replay.md` (+192). It is a
research report for an offline CPU experiment; **no code changed**, so the brief's behaviour checks reduce to
trivially true: feature-OFF paths are byte-identical (there are no changed paths), no new locks/threads/stdout,
and the generated-file rule is engaged nowhere (`git diff --name-only ec20e9978..HEAD -- serve/ engines/ tools/
src/` is empty; `serve/qfn_engine.py` untouched). Worktree clean; author and committer Ken Sanislo only; no
Co-Authored-By / Claude-Session / Assisted-by lines; the report is excluded by the shared info/exclude
(`git check-ignore --no-index` matches, house precedent: 6138a04be/cdbbb08c7 drop task reports later) and was
force-added - the house way. The plan names no test module, so none was run - by the coder (REPORT:88-89) and
by me; I verified the report's claims statically and by recomputing every published number from the raw
scratch artefacts, which is stronger than re-running its selftest.

## Findings

### Nits (none blocking)

- **N1 - the tokenizer-clone revision wording** (`REPORT-burst-replay.md:47-49`, repeated
  `scratch/replay/RESULT.md:43`): "tokenized with the real Qwen4 tables ... at the revision
  `tools/qwen4/models.json` pins (`c06f0c19...`), fetched with a blobless sparse `git clone` into
  `scratch/qwen4-tok-repo`". The pin itself is real (`tools/qwen4/models.json:36`), but the clone's HEAD is
  `849378c` ("update README.md"), which is neither an ancestor nor a descendant of the pinned `c06f0c19`
  ("add LICENSE") - a re-checker finds a different checkout than the sentence implies. The substance holds and
  I verified it: all four tokenizer files (`tokenizer-compat/{vocab.json,merges.txt,tokenizer_config.json,
  chat_template.jinja}`) are **blob-identical** between `849378c` and the pin, and the pack is built from those
  blobs (pack merges.txt line-identical to the repo's after the documented CRLF->LF + trailing-newline strip,
  247,587 entries; pack vocab = the repo's 248,044-entry base + exactly the 33 added tokens). One clause
  ("the clone sits at 849378c; the tokenizer blobs are identical to the pin") would settle it.
- **N2 - "73.8% of edit-set bursts roll back" is unqualified** (`REPORT-burst-replay.md:32-33` and `:135`):
  that is the B@64 figure (206/279; `scratch/replay/RESULT.md:114` does qualify it). The committed table's
  B@32 row (`REPORT-burst-replay.md:111`: 310 bursts, 206 rollbacks) computes 66.5%, so a reader pricing the
  32-row arm off the table gets a different number than the prose quotes. The headline belongs to the 64-row
  arm; say so.
- **N3 - scratch RESULT.md medians** (`scratch/replay/RESULT.md:35-36`): "Histories ... (median 6,003 ...)"
  and "targets ... (median 58 ...)". The true medians are 5,995.5 and 57.5 - `manifest.tsv` and the 300 `.ids`
  files agree exactly with each other, and 6,003 matches no percentile convention I tried (linear,
  nearest-rank, exclusive). The committed report states only the ranges (`REPORT-burst-replay.md:45-46`),
  which are exact (651..69,168 / 18..756, sums 2,139,405 / 22,926 re-derived from the files), so nothing
  committed is wrong; the scratch file's two medians are.
- **N4 - "a two-line patched header"** (`REPORT-burst-replay.md:36-37`, `:190`): `scratch/burst-minrows/
  PATCH.diff` replaces `burst_edit.h:333` with a 4-line `#ifndef BURST_FLOOR` block plus the expression
  (net +3 lines; the only hunk, verified by diffing the patched header against the vendored one). The
  semantic change is indeed the one floor expression and the default (`BURST_FLOOR=24u`, giving
  `min(16,24)=16 : 24`) is behaviour-identical to upstream - the claim that matters is true; the line count
  is loose.
- **N5 - the M5 citation is half-right** (`REPORT-burst-replay.md:169`): "DankAttn's M5 ms model - 10.5
  ms/round, 0.45 ms/row, `test_burst_edit.cpp:57`". Line 57's comment reads "~9.0 ms/decode round, ~0.45
  ms/row"; the 10.5 ms-per-verify-round constant is at `test_burst_edit.cpp:134` (`s.est_ms += 10.5`). Both
  constants exist, the cited line carries only one of them.

### Info / process notes

- **I1 - the disclosed boundary slip** (`REPORT-burst-replay.md:68-70`): one `ls /data/llm/` early in the
  run, self-reported, nothing outside the worktree read, listed or written beyond it. The plan itself names an
  out-of-worktree path (`/data/llm/logs/.../SURVEY-QFN.md`); the coder correctly did not read it under the
  stricter run rule and documented the consequence as open question 1 (`REPORT-burst-replay.md:165-171`) -
  that the survey's cost model could not be read is the honest reason the rule lands "inconclusive as
  written". Process-only; no action on the diff; the manager may note the slip.
- **I2 - "Write RESULT.md here" vs placement**: the plan asks for RESULT.md; the projections live in
  `scratch/replay/RESULT.md` (gitignored) and only the report was committed. Consistent with the house
  conventions (`scratch/` gitignored per `.gitignore`; task reports committed then dropped) and with the run
  brief ("temp files and command output go under scratch/"); the plan's "No repo commits" yields to the run
  brief's "until its report is committed". Documented at `REPORT-burst-replay.md:72-84`. No action.
- **I3 - the STOP interpretation is an addition**: the harness reads "the edit-only win is small" as < 1.15x
  (`scratch/replay_harness.cpp:39-41`), which the plan's words do not say. At the 64-row cap the edit ratio
  1.172x exceeds that threshold, but STOP fails on the mixed condition regardless (+10..21% vs "under ~3%"),
  so the report's "no verdict" conclusion (`REPORT-burst-replay.md:127-131`) is robust under any reading of
  the clause. Noted so the manager does not mistake the harness's gloss for the plan's text.

## What I verified (and how)

Every check below was done by reading the tree, the git history and the scratch artefacts, or by recomputing
from the raw files - no test module was run (the plan names none) and nothing left the worktree.

1. **Diff scope and hygiene**: one commit, one file (`git diff --name-only`); 0 files under serve/, engines/,
   tools/, src/; author/committer Ken Sanislo only; no attribution lines; worktree clean; PLAN/BRIEF/REPORT
   all excluded by the shared info/exclude, the report force-added.
2. **Engine citations, all exact**: `generate.cpp:14578` (`SuffixDrafter sfx(std::max(1, o.suffix_draft), 64,
   (size_t) o.max_context + 4096)`), `:961` (`int suffix_draft = 3`), `:4021/:4029` (`kVerifyMaxT`, cap 8),
   `:1043` (`--tokens-file` usage), `:27245`/`:3373` (`--spec-oracle` read), `:27249-27252`/`:3375`
   (`--spec-follow`), `:27257` (--spec needs the device residency table), `:27533-27537`
   (`SAGUARO_SPEC_T_CYCLE`), `:27545-27552` (`SAGUARO_SPEC_TRACE`), `:3194/:3250/:3377` (`--max-new`,
   `--native`, `--mtp`); `engines/qfn/CMakeLists.txt:961` (the `strata` target);
   `engines/qfn/include/strata/spec/suffix_drafter.hpp:23` (ctor `(min_match, max_match, capacity = 1u << 19)`
   - matching open question 5's capacity note).
3. **The simulate() convention**: `src/spec/suffix_drafter_test.cpp:43-62` - propose up to the cap; `a` =
   longest matching prefix; `commit = min(remaining, a+1)`; index fed every committed token; fresh drafter per
   call. The harness's `run_arm_a` (`scratch/replay_harness.cpp:134-157`) matches it line for line, and
   Arm A's construction matches generate.cpp:14578 (min_match = suffix_draft = 3, max_match = 64, capacity
   1<<19) with `propose(5)` - the plan's cap. The report's "no literal 5 in-tree; defaults are --suffix-draft
   3, --spec <= 8" (`REPORT-burst-replay.md:177-179`) checks out (`generate.cpp:961`, `:4029`).
4. **Vendored DankAttn**: `scratch/dankattn` HEAD = `60bc02f49e21f12ecaf59deae0ccf8db6e522ff7` as claimed;
   `burst_edit.h:333` (`min_rows = (has_prediction() && pred_apply) ? 16u : 24u` - so the 8-row cap can never
   fire, B@8 = "index + chain, bursts off"), `:203` (`hist_smin = 16`), `:422` (the "we hit the start of an
   edit hunk" quote); `tests/test_burst_edit.cpp:124` (the "DFlash2 ~50%" oracle fallback the harness does
   not port) and the `find()`/`can_advance()`/`token_at()` chain with its 8-draft cap (`:110-117`); the
   harness's three deviations are present and documented (`replay_harness.cpp:24-34`; `on_burst_result` gets
   the real `bp.len` at `:183`).
5. **Corpus provenance**: `manifest.tsv` 150 rows, 50/50/50 kinds, 50 distinct commits, every one present in
   this repo (`git cat-file -e` on all 50); hist 651..69,168 (sum 2,139,405) and targets 18..756 (sum
   22,926) re-derived independently from the 300 `.ids` files - exact match with the manifest and with
   RESULT.md:35-37 (except N3's medians); edit sums 16,789 target / 987,808 hist tokens, mean target 335.78
   as stated. Two commits spot-checked end to end: `a175f42f7` (tools/test_setup_amd.py: one `--unified=0`
   hunk, 4 changed lines, old_string unique in `git show a175f42f7^:tools/test_setup_amd.py` and present in
   the turn's history) and `5c05702dd` (tools/page_check.py: one hunk, 4 lines). Decoding with the real pack:
   t0002's target is the commit's subject plus a real `edit_file` call carrying the commit's old/new strings;
   the history ends at `<|im_start|>assistant\n<think></think>`; t0001's explore target is a `read_file`
   call. `build_corpus.py`'s SYSTEM/TOOLS are byte-identical to `agent_turns_bench.py` at 66aaed211 (the
   file's add commit; absent from HEAD and from ec20e9978 - the "deleted ... precedent" claim holds), and the
   mining rules at `build_corpus.py:33-36/:139/:153-171` match the report's description (one file, 4..80
   lines, one hunk, unique old_string, post-edit content reproduced by the replacement).
6. **Tokenizer pack**: `models.json:36` pins `c06f0c19...`; pack vocab.json 248,077 entries (max id 248,076)
   = 248,044 base (type 1) + 27 CONTROL (type 3) + 6 USER_DEFINED (type 4) - the type constants per
   `tools/strata_tokenizer.py:251-256`; merges.txt 247,587 lines, no trailing newline; `pre=qwen4` with
   `pre_pattern_source` naming llama.cpp PR 33626 / LLAMA_VOCAB_PRE_TYPE_QWEN35 + ignore_merges (the string
   `strata_tokenizer.py:551-553` writes for qwen4); the pack's file shape (vocab.json, merges.txt,
   tokenizer.json, token_type.json) is what `extract()` writes (`:534-560`) and `from_dir()` reads
   (`:293-310`); CRLF->LF per `build_qwen4_pack.py:9`; the LFS-tracked files are unusable pointers
   (`tiktoken.model` 132 B, `tokenizer-compat/tokenizer.json` 133 B, both `version https://git-lfs...`),
   while vocab.json/merges.txt/tokenizer_config.json are real blobs; the pack is built from those blobs
   (merges line-identical post-normalisation; base vocab a strict subset, +33 added, ids contiguous after
   248,043). N1's caveat applies to the checkout, not the content.
7. **Every published number, recomputed from the raw artefacts**: all 8 table rows of `REPORT-burst-replay.
   md:107-116` match `results.tsv`/`results-a8.tsv`/`results-mr8.tsv`/`results-nox.tsv` exactly (rounds,
   bursts, burst tokens, rollbacks, drafts, accepted, acceptance, tok/round); the projections 1.094/1.166/
   1.172x (edit) and 1.110/1.199/1.208x (mixed) re-derive from the tok/round columns; the decomposition
   +7.4% (2.3344/2.17333), +1.9% (2.37771/2.3344 = 1.019x), +6.6% (2.53457/2.37771), +0.4% (2.54649/
   2.53457) and the mixed +9.0/+1.9/+8.0/+0.8 all check; burst-token shares 5,843/16,789 = 34.8% and
   8,458/22,926 = 36.9%; rollbacks 206/279 = 73.8% (N2); per-turn stats from `verbose-{edit,mixed}-64.txt`:
   edit median 1.198 (~1.20), mixed 1.158 (~1.16), mixed mean 1.395 (~1.39), >=1.5x on 2/50 edit and 31/150
   mixed, >=2x on 19 mixed, 50/50 edit turns with >=1 burst, 40 with >=4, sums 279 bursts/206 rollbacks/5,843
   tokens - all exact; the quartiles (1.09/1.26, 1.06/1.34) reproduce under the floor(p*n) order-statistic
   convention; the sensitivity claims check (A@8 2.334/2.589; B@8-no-burst over A@8 = 1.019x; --tail-no-x
   0.463x/0.423x with acc 0.001; floor=8 build 2.349 = -1.2% with 851 bursts/205 rollbacks, mixed 1,205
   bursts). The rule application is right: GO needs edit >= 1.5x (max 1.172x aggregate, per-turn median
   1.20x - not met), STOP needs mixed under ~3% (+10..21% - not met), so "inconclusive as written" is the
   correct reading (I3).
8. **The floor patch**: `PATCH.diff`'s single hunk replaces `burst_edit.h:333`; with the default
   `BURST_FLOOR=24u` the expression `min(16u, 24u) : 24u` is behaviour-identical to upstream's `16u : 24u`
   (verified by diffing `scratch/burst-minrows/core/burst_edit.h` against the vendored header - that hunk is
   the only difference).
9. **The manager's pricing commands**: every flag and env var cited exists (`generate.cpp:3373/3375/3362/
   3377/3194/3250`, `:27537/:27552`, the residency requirement `:27257`, target `strata`
   `CMakeLists.txt:961`); the `.ids` files are whitespace-separated, so `--max-new $(wc -w < ...target.ids)`
   counts tokens correctly and `--tokens-file`/`read_ids` accept them as-is; the oracle/follow files are the
   `.target.ids` as-is (same parser). The section correctly scopes what is priceable today (`--spec` <= 8 via
   `kVerifyMaxT`) and defers 32/64-row economics to the burst-a port.
10. **No secrets; no out-of-repo paths in the committed file** beyond the disclosed slip (I1) and the
    house-rule mentions inside the manager's command block (`/tmp/gpu-status`, `/opt/llm/saguaro`, port 5812 -
    references to the house rules, not code paths); the SURVEY-QFN.md path appears only as quoted plan text,
    marked not read. Environment claims check out: g++ 14.2.0, venv Python 3.13.5.

## Tests and GPU

No repo test module exists for a documentation-only diff and the plan names none; the coder ran none (correct
per the run rule) and this review ran none either - the verification above is static and arithmetic, against
the committed report and the raw scratch artefacts. The coder's selftest/smoke claims (`REPORT-burst-replay.
md:91-94`) are consistent with the artefacts present (`scratch/replay_harness{,_mr8}` built after the corpus,
`smoke_tokenizer.py` covering the claimed checks) but were not re-run, by design.

GPU tests left to the manager: none new - the report's section (`REPORT-burst-replay.md:133-161`) is complete,
its commands verified above, and it correctly leaves the per-card pricing (verify widths 1..8 via
`SAGUARO_SPEC_T_CYCLE`/`SAGUARO_SPEC_TRACE` over the corpus `.ids` files, baseline `--spec 0`) to the manager,
with the 32/64-row economics gated on the burst-a prefill-path port.

## Constraints observed

Read-only review: no code edited, nothing committed except this review file (force-added past the shared
exclude, the house way); no test module run (the plan names none); no GPU binary, no engine, no nvidia-smi;
nothing outside the worktree read, listed or written - the only external touch was git itself consulting the
shared info/exclude via `check-ignore`; all analysis ran inline or from in-worktree artefacts.