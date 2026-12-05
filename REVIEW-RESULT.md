# Review result - A4 checklist audit (diff 179000b4d..HEAD)

Verdict: **MERGE-WITH-NITS**

The diff (`git diff --stat 179000b4d..HEAD`) is one file: `REPORT-a4-checklist-audit.md`, +430 lines, no code, no
generated file, no build config, no tests. The plan (`PLAN-a4-checklist-audit.md`) asked for a read-only audit of
five engines against `docs/NEW-MODEL-CHECKLIST.md` sections 2-4 with file:line citations, a report table, ranked
gaps and card tests - and the commit delivers exactly that shape. No test module is named by the plan (the plan is
"No code changes, no GPU runs"), so none was run here either; the report's "Tests run: none" is correct and matches
the plan. No GPU work was done in review.

## Brief checks, item by item

- **Correctness bugs (in code):** none possible - no code changed. I re-verified the report's load-bearing
  citations against the working tree (identical to the base commit for all code): every one checked out.
  - `src/core/glm_prefill.cu:2985` - the per-layer `cudaStreamSynchronize` "glm prompt route/count sync": exact
    (GLM S2.3 = no, gap #3).
  - `src/mm3/mm3_model.cu:4355-4357` - `cudaMemcpyAsync(d.top_h, ...)` + `cudaStreamSynchronize(d.s)` per MoE
    layer per chunk: exact (MM3 S2.3 = no).
  - `src/mm3/mm3_main.cpp:440-441` - "Conversations with pictures are not saved": exact.
  - `src/mm3/mm3_main.cpp:1628-1647`, `:1854-1868` - `admit` reads inline on the serve loop; the outer loop only
    takes the next line after the current `admit` returns: exact (gap #1's MM3 shape).
  - `src/mm3/mm3_main.cpp:559-577` - the park pool budget `min(kv_host_bytes/4, ram_avail()/2)` clamped to
    [512 MiB, 32 GiB]: exact.
  - `engines/qfn/src/program/generate.cpp:19123-19174` - the restore-on-a-thread `jp->setup = std::thread(...)`:
    exact (QFN S3.1 = yes, the only one).
  - `engines/qfn/src/program/generate.cpp:864` (`conversation_cache_mib = -1`, sized from free RAM) and
    `:11153-11155` (`default_free_floor`), `:18678-18700` (`SAGUARO_BATCH_READS` up to `batch_reads_max`, gated on
    `SAGUARO_SLOT_ADMIT_MULTI`): exact.
  - `engines/qfn/src/core/conversation_memory.cpp:372` - `available_host_bytes()`: exact line.
  - `engines/qfn/src/qwen35/q36_engine.cu:8834-8889` - the auto chunk 4096/2048/1024 from free VRAM, 2048 when the
    experts will not fit: exact; `:143-146` `SAGUARO_Q36_VRAM_LEDGER`, `:1259-1262` `SAGUARO_Q36_MMQ_PAD`: exact.
  - `src/ds4/ds4_main.cpp:2278-2289` - the deque reads, "a prompt whole in one piece goes ahead of the longer
    reads", `Model::set_yield`: exact (DS4 S2.4/S2.6 = yes). `src/ds4/ds4_model.cu:4558`, `:4590`, `:4706` -
    `keep_b` in the room math: exact.
  - `src/ik2/ik2_main.cu:14330-14335` - `slot_ident` = model file name + size + dtype + dims + window + "|v1"
    (no fingerprint, no engine version): exact - the report's "weakest identity" gap #7 is real.
    `:14284-14323` - `SAGUARO_IK2_KEEP` = 4 on, `SAGUARO_IK2_KEEP_GB` = 8.0 fixed env: exact (S3.2 = partial).
    `:11358` `--parallel` accepted, `:11441` `--tp` refuses `--parallel > 1`: exact.
  - `saguaro.py:2523` `PARALLEL_FAMILIES` omits ik2/inkling while `:2529` `check_parallel` refuses `--parallel`
    for families not in it, and `src/ik2/ik2_main.cu:11358` takes `--parallel`: the report's flagged inconsistency
    is real, and correctly flagged as a question rather than fixed (read-only task).
  - `saguaro.py:4554-4557` writes `--prefill auto`; `:4651` `set_arg(cfg["args"], "--parallel", a.parallel)`:
    exact.
  - `serve/qfn_engine.py:2062` ("its solo turn reads beside"), `:1132`/`:1436` RHB beats: exact.
  - `serve/server.py:4820`/`:4923`/`:5059` (`_prefill_tok_s`, `_own_read_rate`): exact.
  - `docs/NEW-MODEL-CHECKLIST.md:26-58` really is sections 2-4; the table's 16 items map to the checklist's
    bullets one-for-one.
- **Behaviour with the feature OFF unchanged:** trivially satisfied - nothing but a markdown file changed; no
  runtime path is touched.
- **Locks / threads / stdout interleaving:** nothing introduced. (The report's own claims about other engines'
  threads - DS4's reader, QFN's restore thread, MM3's park worker - are descriptions of existing code, all cited
  accurately where checked.)
- **Generated file:** `serve/qfn_engine.py` is NOT in the diff; no generator ran. Nothing to check.
- **Tests that exercise the change:** the plan names no test module (read-only audit); the report says so
  explicitly (REPORT-a4-checklist-audit.md:422-423) and lists nine card tests for the manager instead. Consistent.
- **No paths outside the repo, no secrets:** the report cites only in-repo paths; no absolute paths, no keys, no
  tokens, no hostnames. Clean.

## Findings by severity

### Major

None.

### Minor

1. **QFN citations use paths that do not exist at the repo root** - `REPORT-a4-checklist-audit.md:147`
   (`src/core/session_dir.cpp:127`), `:164` (`src/core/conversation_memory.cpp:372`), and the bare
   `generate.cpp:19123-19172` at `:145-146`, `:96-98`, `:230-232`. The real files are
   `engines/qfn/src/core/session_dir.cpp`, `engines/qfn/src/core/conversation_memory.cpp` and
   `engines/qfn/src/program/generate.cpp` (verified: the cited line numbers are correct in all three). The
   preamble says QFN lives in `engines/qfn`, so a careful reader can resolve them, but a literal `src/core/...`
   read lands in the root `src/core/`, which exists and holds GLM's files - a plausible wrong-file trap. One
   sentence ("QFN citations are relative to engines/qfn/") or full paths would fix it. Does not affect any
   verdict in the table.

### Nits

2. `REPORT-a4-checklist-audit.md:30` marks MM3's S4.2 "n/a (excluded)" while the checklist item
   (`docs/NEW-MODEL-CHECKLIST.md:53-55`) says "pad every row table, every engine"; the report's justification
   (the a3 audit excluded MM3, `REPORT-a3-mmq-overread-audit.md`) is given at `:263` - fine, but the table cell
   alone reads as an unexplained skip. Cosmetic.
3. The report's own footer (`:420-421`) notes it was force-added past the ambient `.git/info/exclude`
   `REPORT-*.md` rule "as the earlier reports were" - consistent with repo convention (the same exclude file
   carries this review's `REVIEW-RESULT.md`). No action.

## Verification method

Read-only. `git diff --stat`, `git status` (tree clean, HEAD = 2ac594512, base 179000b4d), and ~25 file:line
spot-checks across all five engines plus `saguaro.py`, `serve/server.py`, `serve/qfn_engine.py` and the checklist
document, every one confirmed at the cited lines. No builds, no GPU, no tests (none named by the plan).

## GPU tests left for the manager

The report already lists nine (REPORT-a4-checklist-audit.md:372-400): the read-queue waits (MM3/GLM vs
DS4/QFN with BYIELD), per-layer sync profiling (GLM `glm_prefill.cu:2985`, MM3 `mm3_model.cu:4355`), the
>= 50 %-of-solo decode-during-read check, the restore-stall measurement, uneven splits and mixed cards, the
strata head-split bottleneck, IK2 multi-GPU, the saves_check-style suites on cards, and picture-conversation
save-restore across restarts. None was run here; none should be run without cards.